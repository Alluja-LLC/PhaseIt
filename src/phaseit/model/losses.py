"""Coupled Oscillator Losses for PhaseIt (v3.5 Meter-Generalized + Adaptive Phase) + BCE Ablation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from phaseit.constants import FRAME_DT, METER_CLASSES


def _complex_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Multiply complex vectors `(B, 2, T)` represented as `(cos, sin)`."""
    ax, ay = a[:, 0], a[:, 1]
    bx, by = b[:, 0], b[:, 1]
    return torch.stack([ax * bx - ay * by, ax * by + ay * bx], dim=1)


def _complex_pow4(z: torch.Tensor) -> torch.Tensor:
    """Compute z^4 for complex vectors represented as `(B, 2, T)` = (cos, sin)."""
    z2 = _complex_mul(z, z)
    return _complex_mul(z2, z2)


def _complex_powers_2_to_7(z: torch.Tensor) -> torch.Tensor:
    """Return stack `[z^2, z^3, z^4, z^5, z^6, z^7]` of shape `(B, 6, 2, T)`."""
    z2 = _complex_mul(z, z)
    z3 = _complex_mul(z2, z)
    z4 = _complex_mul(z2, z2)
    z5 = _complex_mul(z4, z)
    z6 = _complex_mul(z3, z3)
    z7 = _complex_mul(z6, z)
    return torch.stack([z2, z3, z4, z5, z6, z7], dim=1)


def _rotate_phasor(z: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotate `(B, 2, T)` phasor by per-frame angle `(B, T)` in radians."""
    c = torch.cos(angle)
    s = torch.sin(angle)
    x = z[:, 0] * c - z[:, 1] * s
    y = z[:, 0] * s + z[:, 1] * c
    return torch.stack([x, y], dim=1)


def _unit_normalize(z: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    norm = torch.sqrt(z[:, 0:1] ** 2 + z[:, 1:2] ** 2 + eps * eps)
    return z / norm


def _masked_mean(val: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.sum().clamp(min=1.0)
    return (val * mask).sum() / denom


@dataclass
class PhaseItLossWeights:
    w_phase_beat: float = 1.0
    w_phase_bar: float = 1.0
    w_phase_phrase: float = 0.5
    # Because d/dtheta(z^M) introduces an M-fold torque factor, generalized harmonic
    # coupling scales each meter's torque by 4/M so M * w_eff = 4 * w_harmonic < w_phase_bar.
    w_harmonic: float = 0.12
    w_kinematic: float = 0.4
    w_tempo: float = 0.5
    w_anchor: float = 0.4
    w_elasticity: float = 0.25
    w_cue: float = 0.15
    w_aux_bce: float = 0.5
    w_meter: float = 0.35
    # v3.5 Adaptive Circular Phase Alignment (0.0 disables; e.g. 12.0 ms for noisy/unaudited tracks)
    adaptive_phase_max_ms: float = 0.0


class PhaseItLoss(nn.Module):
    """Multi-scale S^1 phase + meter-generalized harmonic coupling + adaptive phase + aux BCE."""

    def __init__(self, weights: PhaseItLossWeights | None = None, dt: float = FRAME_DT) -> None:
        super().__init__()
        self.w = weights or PhaseItLossWeights()
        self.dt = dt
        self.physics_scale: float = 1.0
        self.aux_bce = ShiftTolerantBCELoss(tolerance_frames=2, pos_weight_beat=12.0, pos_weight_downbeat=36.0)
        # Precomputed torque-normalizing factors (4.0 / M) for M in (2, 3, 4, 5, 6, 7)
        self.register_buffer(
            "_meter_values",
            torch.tensor([float(m) for m in METER_CLASSES], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_meter_torque_scale",
            torch.tensor([4.0 / float(m) for m in METER_CLASSES], dtype=torch.float32),
            persistent=False,
        )
        # Gentle rare-meter upweighting for M in (2, 3, 4, 5, 6, 7, other) so 3/4, 5/4, 6/8, 7/8
        # get crisp gradient signal without causing false flips on 4/4 DJ tracks.
        self.register_buffer(
            "_meter_class_weights",
            torch.tensor([6.0, 3.0, 1.0, 6.0, 6.0, 6.0, 1.0], dtype=torch.float32),
            persistent=False,
        )

    def set_physics_scale(self, scale: float) -> None:
        """Ramp harmonic, kinematic & adaptive-alignment smoothly after warmup epochs."""
        self.physics_scale = float(max(0.0, min(1.0, scale)))

    def _estimate_adaptive_time_shift(
        self,
        p1: torch.Tensor,
        t1: torch.Tensor,
        log_tempo_target: torch.Tensor,
        valid: torch.Tensor,
        phase_tol_sec: torch.Tensor,
    ) -> torch.Tensor:
        """Closed-form bounded per-track time offset `dt_hat` (B,) inside no_grad.

        Aligns noisy/unaudited contributor grids within +/- `phase_tol_sec` so small
        placement jitter doesn't blur sharp transient gradients, while verified clean
        tracks (`phase_tol_sec == 0`) keep the global reference anchored at 0 ms.
        """
        with torch.no_grad():
            u1 = _unit_normalize(p1)
            # Complex correlation C = sum_t valid * (u1 * conj(t1))
            re = ((u1[:, 0] * t1[:, 0] + u1[:, 1] * t1[:, 1]) * valid).sum(dim=1)
            im = ((u1[:, 1] * t1[:, 0] - u1[:, 0] * t1[:, 1]) * valid).sum(dim=1)
            dtheta = torch.atan2(im, re)  # (B,) radians
            # Mean beat frequency per track
            omega_t = torch.exp(log_tempo_target.clamp(min=math.log(0.5), max=math.log(5.0)))
            omega_mean = ((omega_t * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)).clamp(min=0.5)
            dt_hat = dtheta / (2.0 * math.pi * omega_mean)
            tol = phase_tol_sec.clamp(min=0.0, max=self.w.adaptive_phase_max_ms / 1000.0)
            return torch.clamp(dt_hat, min=-tol, max=tol)

    def forward(
        self,
        preds: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        valid = batch["valid_mask"]  # (B, T)
        kin_mask = batch["kinematic_mask"]  # (B, T)
        has_phrase = batch["has_phrase_label"][:, None]  # (B, 1)
        has_cue = batch["has_cue_label"][:, None]        # (B, 1)
        device = valid.device

        p1 = preds["phase_beat"]
        p4 = preds["phase_bar"]
        p16 = preds["phase_phrase"]

        t1 = batch["phase_beat"]
        t4 = batch["phase_bar"]
        t16 = batch["phase_phrase"]

        # Optional per-frame meter class (0..5 for M=2..7, 6 for other)
        has_meter_target = "meter_target" in batch
        if has_meter_target:
            meter_cls = batch["meter_target"].long()  # (B, T)
            meter_mask = batch.get("meter_mask", valid)
            m_clamped = meter_cls.clamp(0, len(METER_CLASSES) - 1)
            m_vals_frame = self._meter_values.to(device)[m_clamped]  # (B, T)
        else:
            meter_cls = None
            meter_mask = valid
            m_vals_frame = torch.full_like(valid, 4.0)

        # Optional v3.5 bounded adaptive circular phase alignment (active after warmup)
        mean_adapt_ms = 0.0
        if (
            self.training
            and self.w.adaptive_phase_max_ms > 0.0
            and self.physics_scale >= 0.5
            and "phase_tol_sec" in batch
        ):
            tol_sec = batch["phase_tol_sec"].to(device)
            if float(tol_sec.max()) > 0.0:
                dt_hat = self._estimate_adaptive_time_shift(p1, t1, batch["log_tempo"], valid, tol_sec)
                omega_tgt = torch.exp(batch["log_tempo"].clamp(min=math.log(0.5), max=math.log(5.0)))
                dphi1 = 2.0 * math.pi * omega_tgt * dt_hat[:, None]
                dphi_bar = dphi1 / m_vals_frame.clamp(min=1.0)
                t1 = _rotate_phasor(t1, dphi1)
                t4 = _rotate_phasor(t4, dphi_bar)
                t16 = _rotate_phasor(t16, dphi_bar * 0.25)
                mean_adapt_ms = float(dt_hat.abs().mean().detach()) * 1000.0

        # 1. Multi-scale circular phase MSE
        l_p1 = _masked_mean(((p1 - t1) ** 2).sum(dim=1), valid)
        l_p4 = _masked_mean(((p4 - t4) ** 2).sum(dim=1), valid)
        phrase_mask = valid * has_phrase
        l_p16 = _masked_mean(((p16 - t16) ** 2).sum(dim=1), phrase_mask)

        # 2. Meter-generalized complex harmonic coupling: z_1 == (z_bar)^M(t) and z_bar == (z_phrase)^4
        u1 = _unit_normalize(p1)
        u4 = _unit_normalize(p4)
        u16 = _unit_normalize(p16)

        if has_meter_target and meter_cls is not None:
            # Compute [u4^2, u4^3, u4^4, u4^5, u4^6, u4^7] -> (B, 6, 2, T)
            u4_pows = _complex_powers_2_to_7(u4)
            # Squared distance to u1 for each meter class: (B, 6, T)
            sq_err = ((u1.unsqueeze(1) - u4_pows) ** 2).sum(dim=2)
            m_clamped = meter_cls.clamp(0, len(METER_CLASSES) - 1)
            # Gather exact target meter's harmonic error and normalize torque by (4 / M)
            chosen_err = sq_err.gather(1, m_clamped.unsqueeze(1)).squeeze(1)  # (B, T)
            torque_w = self._meter_torque_scale.to(device)[m_clamped]         # (B, T)
            harm_mask = valid * meter_mask * (meter_cls < len(METER_CLASSES)).float()
            l_harm_14 = _masked_mean(chosen_err * torque_w, harm_mask)
        else:
            l_harm_14 = _masked_mean(((u1 - _complex_pow4(u4)) ** 2).sum(dim=1), valid)

        l_harm_416 = _masked_mean(((u4 - _complex_pow4(u16)) ** 2).sum(dim=1), phrase_mask)
        l_harm = l_harm_14 + 0.5 * l_harm_416

        # 3. Kinematic phase-velocity consistency: u1(t+1) == u1(t) * exp(i * 2pi * omega(t) * dt)
        log_omega = preds["log_tempo"].clamp(min=math.log(0.5), max=math.log(5.0))
        dtheta = 2.0 * math.pi * torch.exp(log_omega[:, :-1]) * self.dt
        c_step = torch.cos(dtheta)
        s_step = torch.sin(dtheta)
        rot_x = u1[:, 0, :-1] * c_step - u1[:, 1, :-1] * s_step
        rot_y = u1[:, 0, :-1] * s_step + u1[:, 1, :-1] * c_step
        u1_next_pred = torch.stack([rot_x, rot_y], dim=1)
        l_kin = _masked_mean(((u1[:, :, 1:] - u1_next_pred) ** 2).sum(dim=1), kin_mask[:, :-1])

        # 4. Instantaneous log-tempo regression
        l_tempo = _masked_mean(F.smooth_l1_loss(log_omega, batch["log_tempo"], reduction="none", beta=0.05), valid)

        # 5. Anchor / changepoint detection
        anc_t = batch["anchor_target"]
        anc_w = 1.0 + 19.0 * anc_t
        l_anchor = _masked_mean(
            F.binary_cross_entropy_with_logits(preds["anchor_logit"], anc_t, reduction="none") * anc_w,
            valid,
        )

        # 6. Grid elasticity score
        l_elast = _masked_mean(
            F.binary_cross_entropy_with_logits(preds["elasticity_logit"], batch["elasticity_target"], reduction="none"),
            valid,
        )

        # 7. Auxiliary DJ cue salience
        cue_t = batch["cue_target"]
        cue_w = 1.0 + 9.0 * cue_t
        l_cue = _masked_mean(
            F.binary_cross_entropy_with_logits(preds["cue_logit"], cue_t, reduction="none") * cue_w,
            valid * has_cue,
        )

        # 8. Auxiliary shift-tolerant onset BCE
        if "beat_logit" in preds and "beat_binary" in batch:
            l_aux, _ = self.aux_bce(preds, batch)
        else:
            l_aux = torch.tensor(0.0, device=device)

        # 9. Per-frame discrete Meter classification (when head_meter is enabled)
        if "meter_logit" in preds and has_meter_target and meter_cls is not None:
            ce = F.cross_entropy(
                preds["meter_logit"],
                meter_cls,
                weight=self._meter_class_weights.to(device),
                reduction="none",
            )
            l_meter = _masked_mean(ce, valid * meter_mask)
        else:
            l_meter = torch.tensor(0.0, device=device)

        total = (
            self.w.w_phase_beat * l_p1
            + self.w.w_phase_bar * l_p4
            + self.w.w_phase_phrase * l_p16
            + (self.w.w_harmonic * self.physics_scale) * l_harm
            + (self.w.w_kinematic * self.physics_scale) * l_kin
            + self.w.w_tempo * l_tempo
            + self.w.w_anchor * l_anchor
            + self.w.w_elasticity * l_elast
            + self.w.w_cue * l_cue
            + self.w.w_aux_bce * l_aux
            + self.w.w_meter * l_meter
        )

        metrics = {
            "loss": float(total.detach()),
            "l_p1": float(l_p1.detach()),
            "l_p4": float(l_p4.detach()),
            "l_p16": float(l_p16.detach()),
            "l_harm": float(l_harm.detach()),
            "l_kin": float(l_kin.detach()),
            "l_tempo": float(l_tempo.detach()),
            "l_anchor": float(l_anchor.detach()),
            "l_elast": float(l_elast.detach()),
            "l_cue": float(l_cue.detach()),
            "l_aux": float(l_aux.detach()),
            "l_meter": float(l_meter.detach()),
            "adapt_ms": mean_adapt_ms,
        }
        return total, metrics


class ShiftTolerantBCELoss(nn.Module):
    """Beat This!-style shift-tolerant weighted BCE loss for our controlled ablation."""

    def __init__(
        self,
        tolerance_frames: int = 2,
        pos_weight_beat: float = 12.0,
        pos_weight_downbeat: float = 36.0,
        w_downbeat: float = 1.0,
    ) -> None:
        super().__init__()
        self.tol = tolerance_frames
        self.pos_weight_beat = pos_weight_beat
        self.pos_weight_downbeat = pos_weight_downbeat
        self.w_downbeat = w_downbeat

    def _single_head(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid: torch.Tensor,
        pos_weight: float,
    ) -> torch.Tensor:
        k = 2 * self.tol + 1
        pooled_logits = F.max_pool1d(logits.unsqueeze(1), kernel_size=k, stride=1, padding=self.tol).squeeze(1)
        near_pos = F.max_pool1d(targets.unsqueeze(1), kernel_size=k, stride=1, padding=self.tol).squeeze(1)

        pos_mask = (targets > 0.5).float() * valid
        neg_mask = (1.0 - (near_pos > 0.5).float()) * valid

        pos_loss = F.binary_cross_entropy_with_logits(pooled_logits, torch.ones_like(pooled_logits), reduction="none")
        neg_loss = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits), reduction="none")

        weighted = pos_weight * pos_loss * pos_mask + neg_loss * neg_mask
        denom = (pos_weight * pos_mask + neg_mask).sum().clamp(min=1.0)
        return weighted.sum() / denom

    def forward(
        self,
        preds: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        valid = batch["valid_mask"]
        l_b = self._single_head(preds["beat_logit"], batch["beat_binary"], valid, self.pos_weight_beat)
        l_db = self._single_head(preds["downbeat_logit"], batch["downbeat_binary"], valid, self.pos_weight_downbeat)
        total = l_b + self.w_downbeat * l_db
        return total, {
            "loss": float(total.detach()),
            "l_beat_bce": float(l_b.detach()),
            "l_db_bce": float(l_db.detach()),
        }
