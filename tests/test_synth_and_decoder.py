"""Tests for synthetic DJ-failure generators and elasticity-gated PLL grid decoding."""

from __future__ import annotations

import numpy as np

from phaseit.constants import FPS
from phaseit.data.synth_dj import (
    apply_drumless_breakdown,
    warp_bootleg_splice,
    warp_rubato_drift,
    warp_tempo_ramp,
)
from phaseit.data.targets import build_frame_targets
from phaseit.decode.pll_grid import decode_phaseit_grid
from phaseit.eval.metrics import evaluate_track


def _make_clean_track(bpm: float = 128.0, dur_sec: float = 90.0):
    ibi = 60.0 / bpm
    beats = np.arange(0.3, dur_sec - 0.5, ibi)
    nums = np.array([(i % 4) + 1 for i in range(len(beats))], dtype=np.int32)
    cues = np.array([beats[0], beats[16], beats[32]], dtype=np.float64)
    n_frames = int(dur_sec * FPS)
    # Place crisp spectral impulses at exact beat frames to verify alignment
    mel = np.zeros((2, 128, n_frames), dtype=np.float32)
    for b in beats:
        f = int(round(b * FPS))
        if 0 <= f < n_frames:
            mel[:, :, f] = 5.0
    return mel, beats, nums, cues


def test_synth_dj_generators_preserve_beat_to_spectrogram_alignment() -> None:
    mel, beats, nums, cues = _make_clean_track(bpm=125.0, dur_sec=80.0)
    rng = np.random.default_rng(123)

    # 1. Tempo ramp: warped beat times must still hit the warped spectrogram impulses!
    ramp = warp_tempo_ramp(mel, beats, nums, cues, rng)
    assert len(ramp.explicit_anchors_sec) >= 1
    assert np.std(np.diff(ramp.beats_sec)) > 0.01  # Actually ramped!
    hits = [
        float(np.max(ramp.mel[1, 0, max(0, int(round(t * FPS)) - 1) : int(round(t * FPS)) + 2]))
        for t in ramp.beats_sec[4:-4]
    ]
    assert float(np.mean(hits)) > 2.0

    # 2. Bootleg splice: emits anchor and maintains impulse alignment on both sides
    splice = warp_bootleg_splice(mel, beats, nums, cues, rng)
    assert len(splice.explicit_anchors_sec) == 1
    hits_sp = [
        float(np.max(splice.mel[1, 0, max(0, int(round(t * FPS)) - 1) : int(round(t * FPS)) + 2]))
        for t in splice.beats_sec[4:-4]
    ]
    assert float(np.mean(hits_sp)) > 2.0

    # 3. Rubato drift: organic tempo variation + elasticity=1.0
    rub = warp_rubato_drift(mel, beats, nums, cues, rng)
    assert rub.explicit_elasticity == 1.0
    assert np.std(60.0 / np.diff(rub.beats_sec)) > 0.5

    # 4. Drumless breakdown: percussive channel drops while beats stay untouched
    bd = apply_drumless_breakdown(mel, beats, nums, cues, rng)
    assert np.array_equal(bd.beats_sec, beats)
    assert float(np.mean(bd.mel[1])) < float(np.mean(mel[1]))


def test_pll_decoder_recovers_quantized_track_with_16bar_breakdown() -> None:
    rng = np.random.default_rng(7)
    bpm = 128.0
    ibi = 60.0 / bpm
    dur = 90.0
    n_frames = int(dur * FPS)
    beats = np.arange(0.32, dur - 0.3, ibi)
    nums = np.array([(i % 4) + 1 for i in range(len(beats))], dtype=np.int32)
    targets = build_frame_targets(n_frames, beats, nums, fps=FPS)

    # Inject realistic neural noise + completely zero out a 30-second (16-bar) drumless breakdown!
    p1 = targets.phase_beat + rng.normal(0.0, 0.08, size=targets.phase_beat.shape).astype(np.float32)
    p4 = targets.phase_bar + rng.normal(0.0, 0.12, size=targets.phase_bar.shape).astype(np.float32)
    p16 = targets.phase_phrase.copy()
    p1[:, 30 * FPS : 60 * FPS] *= 0.05  # Silent breakdown confidence drop
    log_tempo = targets.log_tempo + rng.normal(0.0, 0.015, size=n_frames).astype(np.float32)
    anchor_prob = np.zeros(n_frames, dtype=np.float32)
    elasticity = np.full(n_frames, 0.05, dtype=np.float32)

    grid = decode_phaseit_grid(p1, p4, p16, log_tempo, anchor_prob, elasticity, fps=FPS, mode="auto")
    assert grid.regime == "constant"
    assert abs(grid.median_bpm - bpm) < 0.02

    est_beats = [b.time_sec for b in grid.beats]
    est_dbs = [b.time_sec for b in grid.beats if b.beat_number == 1]
    est_bpms = [b.tempo_x100 / 100.0 for b in grid.beats]
    m = evaluate_track(beats, beats[nums == 1], est_beats, est_dbs, est_bpms)
    assert m.beat_f1_15ms > 0.98
    assert m.bar1_exact_phase == 1.0
    assert m.bpm_jitter < 1e-4  # Zero BPM flicker!


def test_pll_decoder_tracks_bootleg_splice_and_live_drummer_drift() -> None:
    rng = np.random.default_rng(99)

    # Case A: Two-segment tempo shift + phase splice (124 BPM -> 132 BPM at t=40s)
    b1 = np.arange(0.2, 39.8, 60.0 / 124.0)
    b2 = np.arange(40.15, 80.0, 60.0 / 132.0)
    beats = np.concatenate([b1, b2])
    nums = np.array([(i % 4) + 1 for i in range(len(b1))] + [(i % 4) + 1 for i in range(len(b2))], dtype=np.int32)
    n_frames = int(81.0 * FPS)
    targets = build_frame_targets(n_frames, beats, nums, explicit_anchors_sec=[40.0], fps=FPS)

    grid_sp = decode_phaseit_grid(
        targets.phase_beat,
        targets.phase_bar,
        targets.phase_phrase,
        targets.log_tempo,
        targets.anchor_target,
        np.full(n_frames, 0.05, dtype=np.float32),
        fps=FPS,
        mode="auto",
    )
    assert grid_sp.regime == "piecewise"
    assert len(grid_sp.anchors_sec) == 1
    est_b = [b.time_sec for b in grid_sp.beats]
    est_db = [b.time_sec for b in grid_sp.beats if b.beat_number == 1]
    m_sp = evaluate_track(beats, beats[nums == 1], est_b, est_db)
    assert m_sp.beat_f1_25ms > 0.95

    # Case B: Live drummer with smooth sinusoidal BPM drift (114 <-> 122 BPM)
    t_grid = np.arange(0, 60 * FPS, dtype=np.float64) / FPS
    bpm_curve = 118.0 + 4.0 * np.sin(2.0 * np.pi * t_grid / 25.0)
    phi_true = np.cumsum(bpm_curve / 60.0) / FPS
    ks = np.arange(1, int(np.floor(phi_true[-1])) + 1, dtype=np.float64)
    live_beats = np.interp(ks, phi_true, t_grid)
    live_nums = np.array([(i % 4) + 1 for i in range(len(live_beats))], dtype=np.int32)
    live_t = build_frame_targets(len(t_grid), live_beats, live_nums, explicit_elasticity=1.0, fps=FPS)

    p1_noisy = live_t.phase_beat + rng.normal(0.0, 0.06, size=live_t.phase_beat.shape).astype(np.float32)
    grid_live = decode_phaseit_grid(
        p1_noisy,
        live_t.phase_bar,
        live_t.phase_phrase,
        live_t.log_tempo,
        np.zeros(len(t_grid), dtype=np.float32),
        live_t.elasticity_target,
        fps=FPS,
        mode="auto",
    )
    assert grid_live.regime == "elastic"
    est_lb = [b.time_sec for b in grid_live.beats]
    est_ldb = [b.time_sec for b in grid_live.beats if b.beat_number == 1]
    m_live = evaluate_track(live_beats, live_beats[live_nums == 1], est_lb, est_ldb)
    assert m_live.beat_f1_25ms > 0.95
    assert m_live.median_abs_err_ms < 8.0


def test_viterbi_bar_aligner_recovers_downbeats_after_anchorless_bootleg_splice() -> None:
    """Even when anchor_prob is zero, Viterbi bar-phase tracking must re-lock bar 1 after a 1.5-beat drop."""
    bpm = 128.0
    ibi = 60.0 / bpm
    b1 = np.arange(0.2, 30.0, ibi)
    n1 = np.array([(i % 4) + 1 for i in range(len(b1))], dtype=np.int32)
    # Splice: drop 1.5 beats and restart bar 1 cleanly
    b2 = np.arange(b1[-1] + 0.5 * ibi, 60.0, ibi)
    n2 = np.array([(i % 4) + 1 for i in range(len(b2))], dtype=np.int32)
    beats = np.concatenate([b1, b2])
    nums = np.concatenate([n1, n2])
    n_frames = int(61.0 * FPS)
    targets = build_frame_targets(n_frames, beats, nums, fps=FPS)

    # Pass ZERO anchor_prob and elastic mode so a single segment spans the splice!
    grid = decode_phaseit_grid(
        targets.phase_beat,
        targets.phase_bar,
        targets.phase_phrase,
        targets.log_tempo,
        np.zeros(n_frames, dtype=np.float32),
        np.ones(n_frames, dtype=np.float32),
        fps=FPS,
        mode="elastic",
    )
    est_b = [b.time_sec for b in grid.beats]
    est_db = [b.time_sec for b in grid.beats if b.beat_number == 1]
    m = evaluate_track(beats, beats[nums == 1], est_b, est_db)
    assert m.beat_f1_25ms > 0.94
    assert m.downbeat_f1_70ms > 0.90
    assert m.bar1_exact_phase == 1.0
