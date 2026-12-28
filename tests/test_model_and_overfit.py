"""Model shape, whole-song MPS memory, BCE ablation parity, and micro-overfit convergence tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from phaseit.constants import FPS
from phaseit.data.targets import build_frame_targets
from phaseit.decode.pll_grid import decode_phaseit_grid
from phaseit.eval.metrics import evaluate_track
from phaseit.model.losses import PhaseItLoss, ShiftTolerantBCELoss
from phaseit.model.phaseit import PhaseItConfig, PhaseItModel
from phaseit.train import select_device


@pytest.mark.parametrize("head_mode", ["phaseit", "bce_ablation"])
def test_whole_song_variable_length_forward_and_backward(head_mode: str) -> None:
    device = select_device()
    cfg = PhaseItConfig(
        head_mode=head_mode,
        d_local=64,
        d_global=96,
        local_layers=3,
        global_layers=2,
        global_heads=4,
    )
    model = PhaseItModel(cfg).to(device)

    # Test non-multiple-of-16 lengths including a full 6-minute track (18,000 frames)
    for t_len in (1507, 18000):
        mel = torch.randn((1, 2, 128, t_len), device=device)
        pad_mask = torch.ones((1, t_len), dtype=torch.bool, device=device)
        out = model(mel, pad_mask=pad_mask)
        if head_mode == "phaseit":
            assert out["phase_beat"].shape == (1, 2, t_len)
            assert out["phase_bar"].shape == (1, 2, t_len)
            assert out["log_tempo"].shape == (1, t_len)
            assert out["anchor_logit"].shape == (1, t_len)
            assert out["elasticity_logit"].shape == (1, t_len)
            loss = out["phase_beat"].pow(2).mean() + out["log_tempo"].pow(2).mean()
        else:
            assert out["beat_logit"].shape == (1, t_len)
            assert out["downbeat_logit"].shape == (1, t_len)
            loss = out["beat_logit"].pow(2).mean() + out["downbeat_logit"].pow(2).mean()

        if t_len == 1507:
            loss.backward()
            grad_norm = sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
            assert grad_norm > 0.0


def test_micro_overfit_converges_on_synthetic_rhythmic_spectrogram() -> None:
    """Verify end-to-end gradient flow & decoded F1@25ms convergence on Apple MPS / CPU."""
    torch.manual_seed(0)
    device = select_device()

    # Build a synthetic 20-second rhythmic spectrogram with distinct kicks on 1 and hats on 2,3,4
    bpm = 120.0
    ibi = 60.0 / bpm
    n_frames = 20 * FPS
    beats = np.arange(0.25, 19.6, ibi)
    nums = np.array([(i % 4) + 1 for i in range(len(beats))], dtype=np.int32)
    mel = np.zeros((2, 128, n_frames), dtype=np.float32)
    for t, bn in zip(beats, nums):
        f = int(round(t * FPS))
        if 0 <= f < n_frames:
            mel[:, 4:24, f] = 4.0  # Kick pulse on every beat
            if bn == 1:
                mel[:, 40:80, f : min(n_frames, f + 3)] = 5.0  # Chord hit on bar 1

    targets = build_frame_targets(n_frames, beats, nums, fps=FPS)
    batch = {
        "mel": torch.from_numpy(mel).unsqueeze(0).to(device),
        "pad_mask": torch.ones((1, n_frames), dtype=torch.bool, device=device),
        "phase_beat": torch.from_numpy(targets.phase_beat).unsqueeze(0).to(device),
        "phase_bar": torch.from_numpy(targets.phase_bar).unsqueeze(0).to(device),
        "phase_phrase": torch.from_numpy(targets.phase_phrase).unsqueeze(0).to(device),
        "log_tempo": torch.from_numpy(targets.log_tempo).unsqueeze(0).to(device),
        "anchor_target": torch.from_numpy(targets.anchor_target).unsqueeze(0).to(device),
        "elasticity_target": torch.from_numpy(targets.elasticity_target).unsqueeze(0).to(device),
        "cue_target": torch.from_numpy(targets.cue_target).unsqueeze(0).to(device),
        "valid_mask": torch.from_numpy(targets.valid_mask).unsqueeze(0).to(device),
        "kinematic_mask": torch.from_numpy(targets.kinematic_mask).unsqueeze(0).to(device),
        "beat_binary": torch.from_numpy(targets.beat_binary).unsqueeze(0).to(device),
        "downbeat_binary": torch.from_numpy(targets.downbeat_binary).unsqueeze(0).to(device),
        "has_phrase_label": torch.tensor([0.0], device=device),
        "has_cue_label": torch.tensor([0.0], device=device),
    }

    cfg = PhaseItConfig(
        head_mode="phaseit",
        d_local=64,
        d_global=64,
        local_layers=3,
        global_layers=2,
        global_heads=4,
        dropout=0.0,
    )
    model = PhaseItModel(cfg).to(device)
    crit = PhaseItLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    init_loss = None
    final_loss = None
    for step in range(80):
        opt.zero_grad(set_to_none=True)
        preds = model(batch["mel"], pad_mask=batch["pad_mask"])
        loss, _ = crit(preds, batch)
        if init_loss is None:
            init_loss = float(loss.detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        final_loss = float(loss.detach())

    assert init_loss is not None and final_loss is not None
    assert final_loss < init_loss * 0.15

    model.eval()
    with torch.no_grad():
        preds = model(batch["mel"], pad_mask=batch["pad_mask"])
    grid = decode_phaseit_grid(
        phase_beat=preds["phase_beat"][0].cpu().numpy(),
        phase_bar=preds["phase_bar"][0].cpu().numpy(),
        phase_phrase=preds["phase_phrase"][0].cpu().numpy(),
        log_tempo=preds["log_tempo"][0].cpu().numpy(),
        anchor_prob=torch.sigmoid(preds["anchor_logit"][0]).cpu().numpy(),
        elasticity=torch.sigmoid(preds["elasticity_logit"][0]).cpu().numpy(),
        fps=FPS,
    )
    est_b = [b.time_sec for b in grid.beats]
    est_db = [b.time_sec for b in grid.beats if b.beat_number == 1]
    m = evaluate_track(beats, beats[nums == 1], est_b, est_db)
    assert m.beat_f1_25ms > 0.90
    assert m.bar1_exact_phase == 1.0


def test_bce_ablation_loss_and_model_compatible() -> None:
    cfg = PhaseItConfig(head_mode="bce_ablation", d_local=32, d_global=32, local_layers=2, global_layers=1, global_heads=2)
    model = PhaseItModel(cfg)
    mel = torch.randn((2, 2, 128, 256))
    out = model(mel)
    batch = {
        "beat_binary": torch.zeros((2, 256)),
        "downbeat_binary": torch.zeros((2, 256)),
        "valid_mask": torch.ones((2, 256)),
    }
    batch["beat_binary"][:, ::25] = 1.0
    batch["downbeat_binary"][:, ::100] = 1.0
    loss, metrics = ShiftTolerantBCELoss()(out, batch)
    assert float(loss.detach()) > 0.0 and "l_beat_bce" in metrics
