"""PhaseIt Whole-Song Local-Global Architecture.

Processes an entire 4-8+ minute song in a single O(T) forward pass on Apple MPS,
CUDA, ONNX, and CoreML:
  1. Multi-resolution 2D Conv Stem (50 FPS, collapses 128 mel bins -> d_local)
  2. Local Rhythmic Encoder: Bidirectional Dilated ConvNeXt-1D stack (50 FPS)
  3. Whole-Song Macro Transformer: Stride-16 downsampling (3.125 FPS; ~1500 tokens
     for 8 min) + 6-layer RoPE + SwiGLU Transformer attending across the full track
  4. Cross-Scale U-Net + FiLM Decoder back to exact 50 FPS
  5. Multi-task Coupled Oscillator + DJ-Grid Heads (or controlled BCE ablation heads)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from phaseit.constants import NUM_METER_CLASSES


@dataclass
class PhaseItConfig:
    head_mode: str = "phaseit"  # "phaseit" | "bce_ablation"
    in_channels: int = 2
    n_mels: int = 128
    d_local: int = 192
    d_global: int = 256
    local_layers: int = 6
    global_layers: int = 6
    global_heads: int = 8
    dropout: float = 0.15
    use_meter_head: bool = False  # True for v3.5+ native non-4/4 meter modeling
    num_meter_classes: int = NUM_METER_CLASSES


class Conv2DStem(nn.Module):
    """Fast frequency-strided 2D CNN preserving exact 50 FPS temporal resolution."""

    def __init__(self, in_channels: int, n_mels: int, d_local: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 24, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1), bias=False),
            nn.GroupNorm(6, 24),
            nn.GELU(),  # 128 -> 64
            nn.Conv2d(24, 48, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1), bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),  # 64 -> 32
            nn.Conv2d(48, 72, kernel_size=(3, 5), stride=(2, 1), padding=(1, 2), bias=False),
            nn.GroupNorm(8, 72),
            nn.GELU(),  # 32 -> 16
            nn.Conv2d(72, 96, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1), bias=False),
            nn.GroupNorm(8, 96),
            nn.GELU(),  # 16 -> 8
        )
        reduced_f = n_mels // 16
        self.proj = nn.Conv1d(96 * reduced_f, d_local, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, F, T)
        h = self.net(x)
        b, c, f, t = h.shape
        return self.proj(h.reshape(b, c * f, t))


class DilatedConvNeXt1D(nn.Module):
    """O(T) bidirectional dilated ConvNeXt block for crisp local rhythmic structure."""

    def __init__(self, dim: int, dilation: int, kernel_size: int = 7, dropout: float = 0.1) -> None:
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad, dilation=dilation, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * 2)
        self.pw2 = nn.Linear(dim * 2, dim)
        self.drop = nn.Dropout(dropout)
        self.gamma = nn.Parameter(torch.full((dim,), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D, T)
        res = x
        h = self.dw(x).transpose(1, 2)  # (B, T, D)
        h = self.norm(h)
        h = self.pw2(self.drop(F.gelu(self.pw1(h))))
        h = (h * self.gamma).transpose(1, 2)
        return res + h


def _build_rope_cache(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (T, half)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class RoPETransformerBlock(nn.Module):
    """Pre-Norm RoPE Self-Attention + SwiGLU MLP block (pure SDPA, ONNX/MPS clean)."""

    def __init__(self, dim: int, n_heads: int, dropout: float = 0.15) -> None:
        super().__init__()
        if dim % n_heads != 0 or (dim // n_heads) % 2 != 0:
            raise ValueError(f"dim={dim} must be divisible by n_heads={n_heads} with even head_dim")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.attn_drop = dropout
        self.resid_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(dim)
        hidden = int((dim * 8) / 3)
        hidden = ((hidden + 31) // 32) * 32
        self.w_gate_up = nn.Linear(dim, hidden * 2, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: (B, T, D)
        b, t, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_rope(q.transpose(1, 2), cos, sin)
        k = _apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(b, t, d)
        x = x + self.resid_drop(self.out_proj(out))

        # SwiGLU feed-forward
        h2 = self.norm2(x)
        gate, up = self.w_gate_up(h2).chunk(2, dim=-1)
        x = x + self.resid_drop(self.w_down(F.silu(gate) * up))
        return x


class PhaseItModel(nn.Module):
    """Whole-song Local-Global Continuous Phase-Field & DJ-Grid Network."""

    def __init__(self, cfg: PhaseItConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.stem = Conv2DStem(cfg.in_channels, cfg.n_mels, cfg.d_local)

        # Local 50 FPS rhythmic encoder (dilations 1, 2, 4, 8, 16, 32)
        dilations = [2 ** (i % 6) for i in range(cfg.local_layers)]
        self.local_enc = nn.ModuleList(
            [DilatedConvNeXt1D(cfg.d_local, dilation=d, dropout=cfg.dropout) for d in dilations]
        )

        # Downsample 50 FPS -> 12.5 FPS -> 3.125 FPS
        self.down1 = nn.Sequential(
            nn.Conv1d(cfg.d_local, cfg.d_global, kernel_size=7, stride=4, padding=3),
            nn.GroupNorm(8, cfg.d_global),
            nn.GELU(),
        )
        self.down2 = nn.Sequential(
            nn.Conv1d(cfg.d_global, cfg.d_global, kernel_size=7, stride=4, padding=3),
            nn.GroupNorm(8, cfg.d_global),
            nn.GELU(),
        )

        # Full-song RoPE Transformer over the entire track at 3.125 FPS
        self.global_blocks = nn.ModuleList(
            [RoPETransformerBlock(cfg.d_global, cfg.global_heads, dropout=cfg.dropout) for _ in range(cfg.global_layers)]
        )
        self.global_norm = nn.LayerNorm(cfg.d_global)

        # Cross-scale U-Net + FiLM Decoder back to 50 FPS
        self.up1_conv = nn.Sequential(
            nn.Conv1d(cfg.d_global * 2, cfg.d_global, kernel_size=3, padding=1),
            nn.GroupNorm(8, cfg.d_global),
            nn.GELU(),
        )
        self.up2_proj = nn.Conv1d(cfg.d_global, cfg.d_local, kernel_size=3, padding=1)
        self.film = nn.Conv1d(cfg.d_local, cfg.d_local * 2, kernel_size=1)
        self.refine = nn.ModuleList(
            [
                DilatedConvNeXt1D(cfg.d_local, dilation=1, dropout=cfg.dropout),
                DilatedConvNeXt1D(cfg.d_local, dilation=2, dropout=cfg.dropout),
            ]
        )

        d = cfg.d_local
        if cfg.head_mode == "phaseit":
            self.head_phase_beat = self._mlp_head(d, 2)
            self.head_phase_bar = self._mlp_head(d, 2)
            self.head_phase_phrase = self._mlp_head(d, 2)
            self.head_log_tempo = self._mlp_head(d, 1)
            self.head_anchor = self._mlp_head(d, 1)
            self.head_elasticity = self._mlp_head(d, 1)
            self.head_cue = self._mlp_head(d, 1)
            # Auxiliary transient onset heads bootstrap sharp rhythmic representations
            # immediately in epoch 1 while phase heads wrap continuously around them.
            self.head_beat_aux = self._mlp_head(d, 1)
            self.head_downbeat_aux = self._mlp_head(d, 1)
            if cfg.use_meter_head:
                self.head_meter = self._mlp_head(d, cfg.num_meter_classes)
        elif cfg.head_mode == "bce_ablation":
            self.head_beat_logit = self._mlp_head(d, 1)
            self.head_downbeat_logit = self._mlp_head(d, 1)
        else:
            raise ValueError(f"Unknown head_mode: {cfg.head_mode}")

    @staticmethod
    def _mlp_head(in_dim: int, out_dim: int) -> nn.Sequential:
        mid = max(64, in_dim // 2)
        return nn.Sequential(
            nn.Conv1d(in_dim, mid, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(mid, out_dim, kernel_size=1),
        )

    def forward(
        self,
        mel: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass on variable-length tracks.

        Args:
            mel: `(B, 2, 128, T)` 50 FPS multi-res log-mel spectrogram.
            pad_mask: Optional `(B, T)` bool mask (`True` = valid audio frame).
        """
        b, _, _, t_orig = mel.shape
        rem = t_orig % 16
        pad_right = (16 - rem) % 16
        # Always apply F.pad (no Python `if pad_right > 0` branch) so ONNX dynamic-length
        # graphs handle both multiples and non-multiples of 16 identically.
        mel = F.pad(mel, (0, pad_right))
        if pad_mask is not None:
            pad_mask = F.pad(pad_mask, (0, pad_right), value=False)

        h = self.stem(mel)  # (B, d_local, T_pad)
        for blk in self.local_enc:
            h = blk(h)
        h_local = h

        h_mid = self.down1(h_local)  # (B, d_global, T_pad/4)
        h_glob = self.down2(h_mid)   # (B, d_global, T_pad/16)

        g = h_glob.transpose(1, 2)  # (B, T_g, d_global)
        t_g = g.shape[1]
        cos, sin = _build_rope_cache(t_g, self.cfg.d_global // self.cfg.global_heads, g.device, g.dtype)

        attn_bias: torch.Tensor | None = None
        if pad_mask is not None:
            # Downsample valid mask: macro token is valid if any of its 16 frames is valid
            g_valid = pad_mask.view(b, t_g, 16).any(dim=-1)  # (B, T_g)
            # Ensure at least token 0 is unmasked to avoid NaN softmax on empty inputs
            g_valid[:, 0] = True
            attn_bias = torch.zeros((b, 1, 1, t_g), device=g.device, dtype=g.dtype)
            attn_bias = attn_bias.masked_fill(~g_valid[:, None, None, :], -1e4)

        for blk in self.global_blocks:
            g = blk(g, cos, sin, attn_bias=attn_bias)
        g = self.global_norm(g).transpose(1, 2)  # (B, d_global, T_g)

        # U-Net upsample + FiLM modulation back to 50 FPS
        u1 = F.interpolate(g, size=h_mid.shape[2], mode="linear", align_corners=False)
        u1 = self.up1_conv(torch.cat([u1, h_mid], dim=1))
        u2 = F.interpolate(u1, size=h_local.shape[2], mode="linear", align_corners=False)
        g_local = self.up2_proj(u2)

        gamma, beta = self.film(g_local).chunk(2, dim=1)
        fused = h_local * (1.0 + 0.5 * torch.tanh(gamma)) + beta + g_local
        for blk in self.refine:
            fused = blk(fused)

        fused = fused[:, :, :t_orig]

        if self.cfg.head_mode == "phaseit":
            # Project phase heads directly onto the unit circle S^1 so origin collapse
            # (0, 0) is mathematically impossible.
            p1 = F.normalize(self.head_phase_beat(fused), p=2, dim=1, eps=1e-4)
            p4 = F.normalize(self.head_phase_bar(fused), p=2, dim=1, eps=1e-4)
            p16 = F.normalize(self.head_phase_phrase(fused), p=2, dim=1, eps=1e-4)
            out = {
                "phase_beat": p1,                                         # (B, 2, T) unit S^1
                "phase_bar": p4,                                          # (B, 2, T) unit S^1
                "phase_phrase": p16,                                      # (B, 2, T) unit S^1
                "log_tempo": self.head_log_tempo(fused).squeeze(1),       # (B, T)
                "anchor_logit": self.head_anchor(fused).squeeze(1),       # (B, T)
                "elasticity_logit": self.head_elasticity(fused).squeeze(1),  # (B, T)
                "cue_logit": self.head_cue(fused).squeeze(1),             # (B, T)
                "beat_logit": self.head_beat_aux(fused).squeeze(1),       # (B, T) aux onset
                "downbeat_logit": self.head_downbeat_aux(fused).squeeze(1),  # (B, T) aux db
            }
            if self.cfg.use_meter_head:
                out["meter_logit"] = self.head_meter(fused)               # (B, C, T)
            return out
        return {
            "beat_logit": self.head_beat_logit(fused).squeeze(1),         # (B, T)
            "downbeat_logit": self.head_downbeat_logit(fused).squeeze(1), # (B, T)
        }
