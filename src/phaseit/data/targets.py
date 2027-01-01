"""Dense 50 FPS continuous metrical phase-field & DJ-grid target construction.

Supports arbitrary and time-varying meters (2/4, 3/4, 4/4, 5/4, 6/8, 7/8, etc.)
by defining a continuous bar clock `phi_bar(t)` that advances by +1.0 from every
downbeat to the next, mathematically guaranteeing the generalized harmonic identity
`z_1(t) == z_bar(t)^M(t)` at every continuous frame outside splice discontinuities.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from phaseit.constants import (
    DEFAULT_METER_CLASS,
    FPS,
    FRAME_DT,
    MAX_BPM,
    METER_CLASSES,
    MIN_BPM,
    meter_to_class,
)


@dataclass
class FrameTargets:
    """All dense 50 FPS supervision tensors for one full track."""

    phi: np.ndarray                # (T,) float64 unwrapped continuous beat count
    phi_bar: np.ndarray            # (T,) float64 unwrapped continuous bar count
    phase_beat: np.ndarray         # (2, T) float32 (cos 2pi phi, sin 2pi phi)
    phase_bar: np.ndarray          # (2, T) float32 (cos 2pi phi_bar, sin 2pi phi_bar)
    phase_phrase: np.ndarray       # (2, T) float32 (cos 2pi (phi_bar - bar_off)/4, sin ...)
    log_tempo: np.ndarray          # (T,) float32 log(beats_per_sec)
    anchor_target: np.ndarray      # (T,) float32 changepoint / tempo-shift / splice prob
    elasticity_target: np.ndarray  # (T,) float32 0=DAW quantized, 1=elastic live drummer
    cue_target: np.ndarray         # (T,) float32 soft Gaussian cue salience
    meter_target: np.ndarray       # (T,) int64 bar meter class index (0..6)
    meter_mask: np.ndarray         # (T,) float32 1 on valid non-spliced standard-meter frames
    valid_mask: np.ndarray         # (T,) float32 1 inside valid rhythmic span
    kinematic_mask: np.ndarray     # (T,) float32 0 across splice discontinuities
    beat_binary: np.ndarray        # (T,) float32 binary impulses for BCE ablation
    downbeat_binary: np.ndarray    # (T,) float32 binary downbeat impulses for BCE ablation
    has_phrase_label: float
    has_cue_label: float


def _build_bar_clock_and_meters(
    nums: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int], list[int]]:
    """Construct exact continuous bar clock `k_bar[i]` and per-beat meter `beat_meters[i]`.

    Returns:
        k_bar: (N,) float64 bar clock (integer on every downbeat `nums == 1`)
        beat_meters: (N,) int32 beats-per-bar M for each beat interval
        beat_meter_valid: (N,) float32 1.0 when bar is cleanly sequential and M in METER_CLASSES
        splice_indices: beat indices where a non-sequential splice occurred
        meter_change_indices: downbeat indices where the bar meter genuinely changed
    """
    n_beats = len(nums)
    db_idx = np.where(nums == 1)[0]

    k_bar = np.zeros(n_beats, dtype=np.float64)
    beat_meters = np.full(n_beats, 4, dtype=np.int32)
    beat_meter_valid = np.ones(n_beats, dtype=np.float32)
    splice_indices: list[int] = []
    meter_change_indices: list[int] = []

    if len(db_idx) < 2:
        # Degenerate case (<2 downbeats): assume 4/4 from first beat_number
        start_pos = float((int(nums[0]) - 1) % 4)
        k_bar = (start_pos + np.arange(n_beats, dtype=np.float64)) / 4.0
        beat_meter_valid[:] = 0.0
        return k_bar, beat_meters, beat_meter_valid, splice_indices, meter_change_indices

    # Identify clean interior bars and the track's prevailing meter
    interior_lengths: list[int] = []
    interior_clean: list[bool] = []
    for j in range(len(db_idx) - 1):
        i0 = int(db_idx[j])
        i1 = int(db_idx[j + 1])
        m = i1 - i0
        seg_nums = nums[i0:i1]
        expected = np.arange(1, m + 1, dtype=np.int32)
        is_seq = bool(np.array_equal(seg_nums, expected))
        interior_lengths.append(m)
        interior_clean.append(is_seq)

    clean_ms = [m for m, ok in zip(interior_lengths, interior_clean) if ok and m in METER_CLASSES]
    if clean_ms:
        vals, counts = np.unique(clean_ms, return_counts=True)
        prevailing_m = int(vals[int(np.argmax(counts))])
    else:
        prevailing_m = 4

    # Fill interior bars
    last_clean_m: int | None = None
    for j in range(len(db_idx) - 1):
        i0 = int(db_idx[j])
        i1 = int(db_idx[j + 1])
        m = interior_lengths[j]
        is_seq = interior_clean[j]

        if is_seq and m >= 1:
            for r in range(m):
                k_bar[i0 + r] = float(j) + float(r) / float(m)
            beat_meters[i0:i1] = m
            beat_meter_valid[i0:i1] = 1.0 if m in METER_CLASSES else 0.0
            if last_clean_m is not None and m != last_clean_m:
                meter_change_indices.append(i0)
            last_clean_m = m
        else:
            # Non-sequential bar -> bootleg splice cut inside the bar!
            # Detect exact splice positions and keep phase locked to prevailing meter.
            ref_m = last_clean_m if last_clean_m is not None else prevailing_m
            beat_meters[i0:i1] = ref_m
            beat_meter_valid[i0:i1] = 0.0
            k_bar[i0] = float(j)
            for idx in range(i0 + 1, i1):
                if nums[idx] == nums[idx - 1] + 1:
                    k_bar[idx] = k_bar[idx - 1] + 1.0 / float(ref_m)
                else:
                    splice_indices.append(idx)
                    # Snap bar phase cleanly to the post-splice beat_number modulo ref_m
                    k_bar[idx] = float(j) + float((int(nums[idx]) - 1) % ref_m) / float(ref_m)

    # Set final downbeat exactly at bar index `len(db_idx) - 1`
    last_db = int(db_idx[-1])
    k_bar[last_db] = float(len(db_idx) - 1)

    # Leading partial bar (before first downbeat): inherit first clean bar's meter
    first_db = int(db_idx[0])
    m_first = interior_lengths[0] if (interior_clean[0] and interior_lengths[0] in METER_CLASSES) else prevailing_m
    if first_db > 0:
        for i in range(first_db):
            k_bar[i] = -float(first_db - i) / float(m_first)
        beat_meters[:first_db] = m_first
        # Check if leading beats count cleanly up to first downbeat
        lead_expected = np.arange(m_first - first_db + 1, m_first + 1, dtype=np.int32)
        lead_ok = first_db <= m_first and np.array_equal(nums[:first_db], lead_expected)
        beat_meter_valid[:first_db] = 1.0 if (lead_ok and m_first in METER_CLASSES) else 0.0

    # Trailing partial bar (from last downbeat onward): inherit last clean bar's meter
    m_last = interior_lengths[-1] if (interior_clean[-1] and interior_lengths[-1] in METER_CLASSES) else prevailing_m
    if last_db < n_beats:
        for i in range(last_db, n_beats):
            k_bar[i] = float(len(db_idx) - 1) + float(i - last_db) / float(m_last)
        beat_meters[last_db:] = m_last
        trail_len = n_beats - last_db
        trail_expected = np.arange(1, trail_len + 1, dtype=np.int32)
        trail_ok = trail_len <= m_last and np.array_equal(nums[last_db:], trail_expected)
        beat_meter_valid[last_db:] = 1.0 if (trail_ok and m_last in METER_CLASSES) else 0.0

    return k_bar, beat_meters, beat_meter_valid, splice_indices, meter_change_indices


def build_frame_targets(
    n_frames: int,
    beats_sec: np.ndarray | list[float],
    beat_numbers: np.ndarray | list[int],
    cues_sec: np.ndarray | list[float] | None = None,
    phrase_phase_offset: int | None = None,
    explicit_anchors_sec: list[float] | None = None,
    explicit_elasticity: np.ndarray | float | None = None,
    fps: int = FPS,
) -> FrameTargets:
    """Construct exact continuous phase, meter, tempo, anchor, elasticity, and BCE targets.

    Mathematically guarantees `z_1(t) == (z_bar(t))^M(t)` at every continuous frame
    outside splice discontinuities for arbitrary meters `M(t) in {2, 3, 4, 5, 6, 7, ...}`.
    """
    beats = np.asarray(beats_sec, dtype=np.float64)
    nums = np.asarray(beat_numbers, dtype=np.int32)
    if len(beats) < 2:
        raise ValueError("Need at least 2 beats to construct continuous phase targets")

    times = np.arange(n_frames, dtype=np.float64) / float(fps)
    n_beats = len(beats)

    # Continuous beat clock: strictly +1.0 per beat (never spikes omega on odd meters or pickups!)
    k_beat = np.arange(n_beats, dtype=np.float64)
    ibis = np.diff(beats)
    seg_omega = np.clip(1.0 / np.maximum(ibis, 1e-4), MIN_BPM / 60.0, MAX_BPM / 60.0)

    phi = np.interp(times, beats, k_beat)
    left_mask = times < beats[0]
    right_mask = times > beats[-1]
    phi[left_mask] = k_beat[0] + (times[left_mask] - beats[0]) * seg_omega[0]
    phi[right_mask] = k_beat[-1] + (times[right_mask] - beats[-1]) * seg_omega[-1]

    # Generalized continuous bar clock & per-beat meter
    k_bar, beat_meters, beat_meter_valid, splice_indices, meter_change_indices = _build_bar_clock_and_meters(nums)

    # Piecewise-linear interpolation of bar clock with boundary extrapolation using edge meter
    # Handle splice jumps cleanly by interpolating per beat interval so there is no
    # backward wrap inside a spliced interval.
    seg_idx = np.clip(np.searchsorted(beats, times, side="right") - 1, 0, n_beats - 2)
    # Fractional progress within each beat interval [beats[i], beats[i+1]]
    seg_dt = np.maximum(ibis[seg_idx], 1e-4)
    seg_frac = np.clip((times - beats[seg_idx]) / seg_dt, 0.0, 1.0)

    # Bar phase increment on interval i is 1 / beat_meters[i] for normal intervals;
    # on a splice interval, advance cleanly at 1 / beat_meters[i] up to the seam.
    phi_bar = k_bar[seg_idx] + seg_frac / np.maximum(beat_meters[seg_idx].astype(np.float64), 1.0)
    m_edge_left = float(max(int(beat_meters[0]), 1))
    m_edge_right = float(max(int(beat_meters[-1]), 1))
    phi_bar[left_mask] = k_bar[0] + (times[left_mask] - beats[0]) * (seg_omega[0] / m_edge_left)
    phi_bar[right_mask] = k_bar[-1] + (times[right_mask] - beats[-1]) * (seg_omega[-1] / m_edge_right)

    # Instantaneous tempo omega(t) = dPhi/dt
    omega = seg_omega[seg_idx]
    log_tempo = np.log(omega).astype(np.float32)

    # Valid mask: covers [first_beat - 2*ibi, last_beat + 2*ibi]
    valid_start = max(0.0, beats[0] - 2.0 * ibis[0])
    valid_end = min(times[-1] + FRAME_DT, beats[-1] + 2.0 * ibis[-1])
    valid_mask = ((times >= valid_start) & (times <= valid_end)).astype(np.float32)

    # Per-frame discrete meter class & validity mask
    frame_meters = beat_meters[seg_idx]
    meter_target = np.array([meter_to_class(int(m)) for m in frame_meters], dtype=np.int64)
    # Use DEFAULT_METER_CLASS on invalid frames just for clean indexing
    meter_mask = (beat_meter_valid[seg_idx] * valid_mask).astype(np.float32)
    meter_target = np.where(valid_mask > 0.5, meter_target, DEFAULT_METER_CLASS).astype(np.int64)

    # Multi-scale circular phase vectors
    ang1 = 2.0 * np.pi * phi
    ang_bar = 2.0 * np.pi * phi_bar
    phase_beat = np.stack([np.cos(ang1), np.sin(ang1)], axis=0).astype(np.float32)
    phase_bar = np.stack([np.cos(ang_bar), np.sin(ang_bar)], axis=0).astype(np.float32)

    # 4-bar phrase phase: `phi_bar / 4` matches `phi / 16` identically on 4/4 tracks
    # and generalizes naturally to 4-bar phrases in 3/4, 6/8, etc.
    has_phrase = phrase_phase_offset is not None
    # Note: `phrase_phase_offset` from manifest is in beats (0, 4, 8, 12 for 4/4) -> divide by 4 for bars
    bar_off = float(phrase_phase_offset or 0) / 4.0
    ang_phrase = (2.0 * np.pi / 4.0) * (phi_bar - bar_off)
    phase_phrase = np.stack([np.cos(ang_phrase), np.sin(ang_phrase)], axis=0).astype(np.float32)

    # Detect grid anchors (tempo jumps > 1.5%, non-sequential splices, or mid-song meter switches)
    anchor_times: list[float] = [] if explicit_anchors_sec is None else list(explicit_anchors_sec)
    for idx in splice_indices:
        anchor_times.append(float(beats[idx]))
    for idx in meter_change_indices:
        anchor_times.append(float(beats[idx]))
    if len(seg_omega) >= 2:
        rel_jump = np.abs(np.diff(seg_omega)) / np.maximum(seg_omega[:-1], 1e-4)
        for j in np.where(rel_jump > 0.015)[0]:
            anchor_times.append(float(beats[j + 1]))

    anchor_target = np.zeros(n_frames, dtype=np.float32)
    kinematic_mask = valid_mask.copy()
    for at in anchor_times:
        dist = np.abs(times - at)
        anchor_target = np.maximum(anchor_target, np.exp(-0.5 * (dist / 0.06) ** 2).astype(np.float32))
        # Mask kinematic smoothness right across hard discontinuities
        kinematic_mask[dist < 0.04] = 0.0
    if n_frames > 0:
        kinematic_mask[-1] = 0.0

    # Grid elasticity target: 0 for quantized DAW tracks, smoothly toward 1 for organic drift
    if explicit_elasticity is not None:
        if np.ndim(explicit_elasticity) == 0:
            elasticity_target = np.full(n_frames, float(explicit_elasticity), dtype=np.float32)
        else:
            elasticity_target = np.asarray(explicit_elasticity, dtype=np.float32)
    else:
        local_bpm = 60.0 * seg_omega
        if len(local_bpm) >= 8:
            diffs_bpm = np.abs(np.diff(local_bpm))
            organic_diffs = np.where(diffs_bpm < 2.0, diffs_bpm, 0.0)
            win = 8
            kernel = np.ones(win, dtype=np.float64) / win
            padded = np.pad(organic_diffs, (win // 2, win - 1 - win // 2), mode="edge")
            local_jitter = np.convolve(padded, kernel, mode="valid")
            beat_elast = np.clip((local_jitter - 0.05) / 0.45, 0.0, 1.0)
            beat_elast = np.append(beat_elast, beat_elast[-1])
            elasticity_target = beat_elast[seg_idx].astype(np.float32)
        else:
            elasticity_target = np.zeros(n_frames, dtype=np.float32)

    # Soft cue-salience target from djmdCue
    cue_target = np.zeros(n_frames, dtype=np.float32)
    cues = [] if cues_sec is None else list(cues_sec)
    for c in cues:
        dist = np.abs(times - float(c))
        cue_target = np.maximum(cue_target, np.exp(-0.5 * (dist / 0.12) ** 2).astype(np.float32))

    # Binary frame impulses for controlled BCE ablation & auxiliary onset supervision
    beat_binary = np.zeros(n_frames, dtype=np.float32)
    downbeat_binary = np.zeros(n_frames, dtype=np.float32)
    beat_frames = np.rint(beats * fps).astype(np.int64)
    in_bounds = (beat_frames >= 0) & (beat_frames < n_frames)
    beat_binary[beat_frames[in_bounds]] = 1.0
    db_mask = in_bounds & (nums == 1)
    downbeat_binary[beat_frames[db_mask]] = 1.0

    return FrameTargets(
        phi=phi,
        phi_bar=phi_bar,
        phase_beat=phase_beat,
        phase_bar=phase_bar,
        phase_phrase=phase_phrase,
        log_tempo=log_tempo,
        anchor_target=anchor_target,
        elasticity_target=elasticity_target,
        cue_target=cue_target,
        meter_target=meter_target,
        meter_mask=meter_mask,
        valid_mask=valid_mask,
        kinematic_mask=kinematic_mask,
        beat_binary=beat_binary,
        downbeat_binary=downbeat_binary,
        has_phrase_label=1.0 if has_phrase else 0.0,
        has_cue_label=1.0 if len(cues) > 0 else 0.0,
    )
