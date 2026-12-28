"""Tests for PhaseIt v3.5: native non-4/4 meters, generalized harmonic coupling,
bounded adaptive circular phase alignment, multi-meter Viterbi, and octave disambiguation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from phaseit.constants import FPS, METER_CLASSES, NUM_METER_CLASSES, meter_to_class
from phaseit.data.targets import build_frame_targets
from phaseit.decode.pll_grid import decode_phaseit_grid
from phaseit.eval.metrics import evaluate_track
from phaseit.model.losses import PhaseItLoss, PhaseItLossWeights
from phaseit.model.phaseit import PhaseItConfig, PhaseItModel
from phaseit.predict import load_checkpoint


@pytest.mark.parametrize("meter", [2, 3, 4, 5, 6, 7])
def test_generalized_harmonic_identity_for_all_meters(meter: int) -> None:
    bpm = 120.0
    ibi = 60.0 / bpm
    n_frames = 40 * FPS
    beats = np.arange(0.3, 39.2, ibi)
    nums = np.array([(i % meter) + 1 for i in range(len(beats))], dtype=np.int32)

    targets = build_frame_targets(n_frames, beats, nums, fps=FPS)
    z1 = targets.phase_beat[0] + 1j * targets.phase_beat[1]
    z_bar = targets.phase_bar[0] + 1j * targets.phase_bar[1]

    # Exact identity z_1 == (z_bar)^M everywhere inside valid span
    valid = targets.valid_mask > 0.5
    assert np.max(np.abs(z1[valid] - (z_bar[valid] ** meter))) < 1e-5

    # No spurious anchors on a clean steady non-4/4 track!
    assert float(np.max(targets.anchor_target)) < 0.01
    # Meter class matches exact meter across all valid frames
    expected_cls = meter_to_class(meter)
    assert np.all(targets.meter_target[valid] == expected_cls)

    # Perfect predictions must yield ~0 PhaseItLoss including generalized harmonic & meter CE
    batch = {
        "phase_beat": torch.from_numpy(targets.phase_beat).unsqueeze(0),
        "phase_bar": torch.from_numpy(targets.phase_bar).unsqueeze(0),
        "phase_phrase": torch.from_numpy(targets.phase_phrase).unsqueeze(0),
        "log_tempo": torch.from_numpy(targets.log_tempo).unsqueeze(0),
        "anchor_target": torch.from_numpy(targets.anchor_target).unsqueeze(0),
        "elasticity_target": torch.from_numpy(targets.elasticity_target).unsqueeze(0),
        "cue_target": torch.from_numpy(targets.cue_target).unsqueeze(0),
        "meter_target": torch.from_numpy(targets.meter_target).unsqueeze(0),
        "meter_mask": torch.from_numpy(targets.meter_mask).unsqueeze(0),
        "valid_mask": torch.from_numpy(targets.valid_mask).unsqueeze(0),
        "kinematic_mask": torch.from_numpy(targets.kinematic_mask).unsqueeze(0),
        "has_phrase_label": torch.tensor([0.0]),
        "has_cue_label": torch.tensor([0.0]),
    }
    meter_logits = torch.full((1, NUM_METER_CLASSES, n_frames), -10.0)
    meter_logits[0, expected_cls, :] = 10.0
    perfect_preds = {
        "phase_beat": batch["phase_beat"],
        "phase_bar": batch["phase_bar"],
        "phase_phrase": batch["phase_phrase"],
        "log_tempo": batch["log_tempo"],
        "anchor_logit": torch.full_like(batch["anchor_target"], -10.0),
        "elasticity_logit": torch.full_like(batch["elasticity_target"], -10.0),
        "cue_logit": torch.full_like(batch["cue_target"], -10.0),
        "meter_logit": meter_logits,
    }
    loss, m = PhaseItLoss()(perfect_preds, batch)
    assert m["l_harm"] < 1e-6
    assert m["l_meter"] < 1e-4
    assert float(loss) < 0.02


def test_mid_song_meter_switch_targets_and_viterbi_decoding() -> None:
    """Track switches 4/4 -> 3/4 -> 2-beat pickup -> 4/4 at constant 126 BPM."""
    bpm = 126.0
    ibi = 60.0 / bpm
    bar_plan = [4] * 10 + [3] * 10 + [2] + [4] * 10
    nums_list: list[int] = []
    for m in bar_plan:
        nums_list.extend(range(1, m + 1))
    n_beats = len(nums_list)
    beats = 0.25 + np.arange(n_beats, dtype=np.float64) * ibi
    nums = np.asarray(nums_list, dtype=np.int32)
    n_frames = int((beats[-1] + 1.0) * FPS)

    targets = build_frame_targets(n_frames, beats, nums, fps=FPS)
    # Verify instantaneous tempo never spiked (unlike legacy mod-4 k_vals!)
    bpms_t = 60.0 * np.exp(targets.log_tempo)
    assert float(np.max(np.abs(bpms_t - bpm))) < 0.05

    # Build sharp meter probabilities from ground-truth meter_target
    meter_prob = np.full((NUM_METER_CLASSES, n_frames), 0.01, dtype=np.float32)
    meter_prob[targets.meter_target, np.arange(n_frames)] = 0.94
    meter_prob /= meter_prob.sum(axis=0, keepdims=True)

    # Decode with zero anchor_prob so multi-meter Viterbi must handle switches on its own
    grid = decode_phaseit_grid(
        phase_beat=targets.phase_beat,
        phase_bar=targets.phase_bar,
        phase_phrase=targets.phase_phrase,
        log_tempo=targets.log_tempo,
        anchor_prob=np.zeros(n_frames, dtype=np.float32),
        elasticity=np.full(n_frames, 0.05, dtype=np.float32),
        meter_prob=meter_prob,
        fps=FPS,
        mode="auto",
    )
    est_b = [b.time_sec for b in grid.beats]
    est_db = [b.time_sec for b in grid.beats if b.beat_number == 1]
    m = evaluate_track(beats, beats[nums == 1], est_b, est_db)
    assert m.beat_f1_15ms > 0.98
    assert m.downbeat_f1_70ms > 0.96


@pytest.mark.parametrize("meter", [3, 5, 6])
def test_steady_odd_meter_decoding(meter: int) -> None:
    bpm = 132.0
    ibi = 60.0 / bpm
    n_frames = int(46.0 * FPS)
    beats = np.arange(0.3, 45.9, ibi)
    nums = np.array([(i % meter) + 1 for i in range(len(beats))], dtype=np.int32)
    targets = build_frame_targets(n_frames, beats, nums, fps=FPS)

    meter_prob = np.full((NUM_METER_CLASSES, n_frames), 0.01, dtype=np.float32)
    meter_prob[meter_to_class(meter), :] = 0.94
    meter_prob /= meter_prob.sum(axis=0, keepdims=True)

    grid = decode_phaseit_grid(
        phase_beat=targets.phase_beat,
        phase_bar=targets.phase_bar,
        phase_phrase=targets.phase_phrase,
        log_tempo=targets.log_tempo,
        anchor_prob=np.zeros(n_frames, dtype=np.float32),
        elasticity=np.full(n_frames, 0.05, dtype=np.float32),
        meter_prob=meter_prob,
        fps=FPS,
        mode="auto",
    )
    assert grid.regime == "constant"
    assert grid.dominant_meter == meter
    est_b = [b.time_sec for b in grid.beats]
    est_db = [b.time_sec for b in grid.beats if b.beat_number == 1]
    m = evaluate_track(beats, beats[nums == 1], est_b, est_db)
    assert m.beat_f1_15ms > 0.98
    assert m.downbeat_f1_70ms > 0.98


def test_adaptive_phase_alignment_absorbs_noisy_offset_but_anchors_clean_tracks() -> None:
    bpm = 128.0
    ibi = 60.0 / bpm
    n_frames = 30 * FPS
    beats_clean = np.arange(0.3, 29.0, ibi)
    beats_shifted = beats_clean + 0.010  # +10 ms contributor grid offset
    nums = np.array([(i % 4) + 1 for i in range(len(beats_clean))], dtype=np.int32)

    t_pred = build_frame_targets(n_frames, beats_clean, nums, fps=FPS)
    t_shifted = build_frame_targets(n_frames, beats_shifted, nums, fps=FPS)

    def _make_batch(tol_sec: float) -> dict[str, torch.Tensor]:
        return {
            "phase_beat": torch.from_numpy(t_shifted.phase_beat).unsqueeze(0),
            "phase_bar": torch.from_numpy(t_shifted.phase_bar).unsqueeze(0),
            "phase_phrase": torch.from_numpy(t_shifted.phase_phrase).unsqueeze(0),
            "log_tempo": torch.from_numpy(t_shifted.log_tempo).unsqueeze(0),
            "anchor_target": torch.from_numpy(t_shifted.anchor_target).unsqueeze(0),
            "elasticity_target": torch.from_numpy(t_shifted.elasticity_target).unsqueeze(0),
            "cue_target": torch.from_numpy(t_shifted.cue_target).unsqueeze(0),
            "meter_target": torch.from_numpy(t_shifted.meter_target).unsqueeze(0),
            "meter_mask": torch.from_numpy(t_shifted.meter_mask).unsqueeze(0),
            "valid_mask": torch.from_numpy(t_shifted.valid_mask).unsqueeze(0),
            "kinematic_mask": torch.from_numpy(t_shifted.kinematic_mask).unsqueeze(0),
            "has_phrase_label": torch.tensor([0.0]),
            "has_cue_label": torch.tensor([0.0]),
            "phase_tol_sec": torch.tensor([tol_sec], dtype=torch.float32),
        }

    preds = {
        "phase_beat": torch.from_numpy(t_pred.phase_beat).unsqueeze(0),
        "phase_bar": torch.from_numpy(t_pred.phase_bar).unsqueeze(0),
        "phase_phrase": torch.from_numpy(t_pred.phase_phrase).unsqueeze(0),
        "log_tempo": torch.from_numpy(t_pred.log_tempo).unsqueeze(0),
        "anchor_logit": torch.full((1, n_frames), -10.0),
        "elasticity_logit": torch.full((1, n_frames), -10.0),
        "cue_logit": torch.full((1, n_frames), -10.0),
    }

    crit = PhaseItLoss(PhaseItLossWeights(adaptive_phase_max_ms=12.0))
    crit.train()
    crit.set_physics_scale(1.0)

    # Clean-anchored track (tol=0.0): +10ms shift IS penalized!
    _, m_anchored = crit(preds, _make_batch(0.0))
    assert m_anchored["l_p1"] > 0.01
    assert m_anchored["adapt_ms"] == 0.0

    # Noisy contributor track (tol=0.012): +10ms offset is cleanly absorbed!
    _, m_adapt = crit(preds, _make_batch(0.012))
    assert m_adapt["l_p1"] < 1e-4
    assert 9.0 <= m_adapt["adapt_ms"] <= 11.0


def test_octave_disambiguation_fixes_double_and_half_time() -> None:
    n_frames = 40 * FPS
    true_bpm = 124.0
    true_ibi = 60.0 / true_bpm
    true_beats = np.arange(0.3, 39.0, true_ibi)

    # Build sharp beat_prob at TRUE 124 BPM
    beat_prob = np.zeros(n_frames, dtype=np.float32)
    for b in true_beats:
        f = int(round(b * FPS))
        if 0 <= f < n_frames:
            beat_prob[f] = 0.92

    # Case 1: Model phase oscillates at 2x (248 BPM -> capped at 240, try 100 -> 200 BPM)
    true_bpm_1 = 100.0
    tb1 = np.arange(0.3, 39.0, 60.0 / true_bpm_1)
    bp1 = np.zeros(n_frames, dtype=np.float32)
    for b in tb1:
        f = int(round(b * FPS))
        if 0 <= f < n_frames:
            bp1[f] = 0.92
    dbl_beats = np.arange(0.3, 39.0, 60.0 / (2.0 * true_bpm_1))
    dbl_nums = np.array([(i % 4) + 1 for i in range(len(dbl_beats))], dtype=np.int32)
    t_dbl = build_frame_targets(n_frames, dbl_beats, dbl_nums, fps=FPS)
    g_fixed_half = decode_phaseit_grid(
        t_dbl.phase_beat,
        t_dbl.phase_bar,
        t_dbl.phase_phrase,
        t_dbl.log_tempo,
        np.zeros(n_frames, dtype=np.float32),
        np.full(n_frames, 0.05, dtype=np.float32),
        beat_prob=bp1,
        fps=FPS,
        mode="auto",
    )
    assert abs(g_fixed_half.median_bpm - true_bpm_1) < 0.2

    # Case 2: Model phase oscillates at 0.5x (62 BPM while true beat_prob is 124 BPM)
    half_beats = true_beats[::2]
    half_nums = np.array([(i % 4) + 1 for i in range(len(half_beats))], dtype=np.int32)
    t_half = build_frame_targets(n_frames, half_beats, half_nums, fps=FPS)
    g_fixed_dbl = decode_phaseit_grid(
        t_half.phase_beat,
        t_half.phase_bar,
        t_half.phase_phrase,
        t_half.log_tempo,
        np.zeros(n_frames, dtype=np.float32),
        np.full(n_frames, 0.05, dtype=np.float32),
        beat_prob=beat_prob,
        fps=FPS,
        mode="auto",
    )
    assert abs(g_fixed_dbl.median_bpm - true_bpm) < 0.2


def test_v35_meter_head_forward_and_v3_checkpoint_compat() -> None:
    cfg = PhaseItConfig(
        head_mode="phaseit",
        d_local=32,
        d_global=32,
        local_layers=2,
        global_layers=1,
        global_heads=2,
        use_meter_head=True,
    )
    model = PhaseItModel(cfg)
    mel = torch.randn((1, 2, 128, 300))
    out = model(mel)
    assert out["meter_logit"].shape == (1, NUM_METER_CLASSES, 300)

    # Backwards compatibility: v3 checkpoint (without head_meter) must load cleanly!
    v3_ckpt = Path("runs/phaseit_v3/best.pt")
    if v3_ckpt.exists():
        m_v3 = load_checkpoint(v3_ckpt, torch.device("cpu"))
        assert not m_v3.cfg.use_meter_head
        assert len(METER_CLASSES) == 6
