"""Synthetic DJ-failure data factory (both fast spectrogram-space and real-audio WAV).

Transforms clean locked constant-BPM tracks into exact-ground-truth hard cases:
1. Smooth tempo-ramp transitions (e.g. 124 -> 132 BPM over 4-16 bars)
2. Bootleg splices / phase jumps (cuts inserting or dropping fractional/integer beats)
3. Organic live-drummer rubato drift (smooth band-limited tempo wander)
4. Drumless breakdowns (attenuating percussive transient channel over 8-16 bars)
5. Global tempo stretching (+/-15%)
"""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d

from phaseit.constants import FPS, SAMPLE_RATE


@dataclass
class SynthResult:
    mel: np.ndarray                 # (2, F, T_new) float32
    beats_sec: np.ndarray           # (N_new,) float64
    beat_numbers: np.ndarray        # (N_new,) int32
    cues_sec: np.ndarray            # (C_new,) float64
    explicit_anchors_sec: list[float]
    explicit_elasticity: np.ndarray | float | None
    kind: str


def _resample_mel_time(mel: np.ndarray, src_frames: np.ndarray) -> np.ndarray:
    """Linearly interpolate a `(C, F, T_src)` spectrogram at continuous frame indices `src_frames`."""
    c, f, t_src = mel.shape
    src_clamped = np.clip(src_frames, 0.0, t_src - 1.0001)
    idx0 = np.floor(src_clamped).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, t_src - 1)
    w = (src_clamped - idx0).astype(np.float32)[None, None, :]
    return (1.0 - w) * mel[:, :, idx0] + w * mel[:, :, idx1]


def _invert_monotone_map(out_times: np.ndarray, src_times: np.ndarray, events_src: np.ndarray) -> np.ndarray:
    """Map source timestamps through the inverse of `t_out -> src_times(t_out)`."""
    if events_src.size == 0:
        return np.empty(0, dtype=np.float64)
    in_range = (events_src >= src_times[0]) & (events_src <= src_times[-1])
    valid = events_src[in_range]
    if valid.size == 0:
        return np.empty(0, dtype=np.float64)
    return np.interp(valid, src_times, out_times)


def warp_global_speed(
    mel: np.ndarray,
    beats_sec: np.ndarray,
    beat_numbers: np.ndarray,
    cues_sec: np.ndarray,
    rate: float,
    fps: int = FPS,
) -> SynthResult:
    """Uniform speed scale (`rate > 1` speeds up the track)."""
    t_src = mel.shape[2]
    t_out = max(16, int(round(t_src / rate)))
    src_frames = np.arange(t_out, dtype=np.float64) * rate
    new_mel = _resample_mel_time(mel, src_frames)
    new_beats = beats_sec / rate
    dur = t_out / float(fps)
    keep = (new_beats >= 0.0) & (new_beats < dur)
    new_cues = cues_sec / rate
    new_cues = new_cues[(new_cues >= 0.0) & (new_cues < dur)]
    return SynthResult(
        mel=new_mel,
        beats_sec=new_beats[keep],
        beat_numbers=beat_numbers[keep],
        cues_sec=new_cues,
        explicit_anchors_sec=[],
        explicit_elasticity=None,
        kind=f"speed_{rate:.2f}",
    )


def warp_tempo_ramp(
    mel: np.ndarray,
    beats_sec: np.ndarray,
    beat_numbers: np.ndarray,
    cues_sec: np.ndarray,
    rng: np.random.Generator,
    fps: int = FPS,
) -> SynthResult:
    """Create a DJ transition-edit smooth tempo ramp (constant -> ramp -> constant)."""
    t_src = mel.shape[2]
    dur_src = t_src / float(fps)
    if dur_src < 45.0 or len(beats_sec) < 32:
        return warp_global_speed(mel, beats_sec, beat_numbers, cues_sec, 1.0, fps=fps)

    r1 = float(rng.uniform(0.92, 1.04))
    delta_r = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.06, 0.14))
    r2 = float(np.clip(r1 + delta_r, 0.84, 1.18))

    # Pick ramp start and duration in output-time coordinates
    ramp_start_frac = float(rng.uniform(0.28, 0.55))
    ramp_dur = float(rng.uniform(8.0, min(24.0, dur_src * 0.25)))

    # Build source-time lookup by integrating rate r(t_out) until we consume dur_src
    max_out = int(round(dur_src / min(r1, r2) * fps)) + 1
    out_times = np.arange(max_out, dtype=np.float64) / float(fps)
    t_start = ramp_start_frac * dur_src / r1
    t_end = t_start + ramp_dur

    rate_curve = np.where(
        out_times <= t_start,
        r1,
        np.where(
            out_times >= t_end,
            r2,
            r1 + (r2 - r1) * 0.5 * (1.0 - np.cos(np.pi * (out_times - t_start) / ramp_dur)),
        ),
    )
    src_times = np.cumsum(rate_curve) / float(fps)
    src_times = np.concatenate([[0.0], src_times[:-1]])
    valid_len = int(np.searchsorted(src_times, dur_src - 1.0 / fps))
    valid_len = max(32, min(valid_len, max_out))
    out_times = out_times[:valid_len]
    src_times = src_times[:valid_len]

    new_mel = _resample_mel_time(mel, src_times * fps)
    in_range = (beats_sec >= src_times[0]) & (beats_sec <= src_times[-1])
    new_beats = np.interp(beats_sec[in_range], src_times, out_times)
    new_nums = beat_numbers[in_range]
    new_cues = _invert_monotone_map(out_times, src_times, cues_sec)

    # Elasticity is 0 on constant wings, 1 during the active ramp
    elast = np.where((out_times >= t_start) & (out_times <= t_end), 1.0, 0.0).astype(np.float32)
    anchors = [t for t in (t_start, t_end) if 0.5 < t < out_times[-1] - 0.5]

    return SynthResult(
        mel=new_mel,
        beats_sec=new_beats,
        beat_numbers=new_nums,
        cues_sec=new_cues,
        explicit_anchors_sec=anchors,
        explicit_elasticity=elast,
        kind="tempo_ramp",
    )


def warp_bootleg_splice(
    mel: np.ndarray,
    beats_sec: np.ndarray,
    beat_numbers: np.ndarray,
    cues_sec: np.ndarray,
    rng: np.random.Generator,
    fps: int = FPS,
) -> SynthResult:
    """Create a bootleg edit splice with an exact phase/beat jump and anchor label."""
    t_src = mel.shape[2]
    if len(beats_sec) < 48 or t_src < 40 * fps:
        return warp_global_speed(mel, beats_sec, beat_numbers, cues_sec, 1.0, fps=fps)

    # Choose a splice beat in the middle half of the track
    lo = len(beats_sec) // 4
    hi = (3 * len(beats_sec)) // 4
    splice_b = int(rng.integers(lo, hi))
    splice_t = float(beats_sec[splice_b])

    # Drop between 0.35 and 2.75 beats (guaranteed non-4-bar cut -> real phase/meter splice!)
    ibi = float(np.median(np.diff(beats_sec)))
    drop_beats = float(rng.choice([0.5, 1.0, 1.5, 2.0, 2.5, float(rng.uniform(0.3, 0.7))]))
    drop_sec = drop_beats * ibi
    f_cut = int(round(splice_t * fps))
    f_drop = max(2, int(round(drop_sec * fps)))
    if f_cut + f_drop + 16 >= t_src:
        return warp_global_speed(mel, beats_sec, beat_numbers, cues_sec, 1.0, fps=fps)

    actual_drop_sec = f_drop / float(fps)
    left = mel[:, :, :f_cut]
    right = mel[:, :, f_cut + f_drop :]
    # 2-frame smooth crossfade right at the splice seam
    xf = min(2, left.shape[2], right.shape[2])
    if xf > 0:
        alpha = np.linspace(0.0, 1.0, xf, dtype=np.float32)[None, None, :]
        seam = (1.0 - alpha) * left[:, :, -xf:] + alpha * right[:, :, :xf]
        new_mel = np.concatenate([left[:, :, :-xf], seam, right[:, :, xf:]], axis=2)
        actual_drop_sec = (f_drop + xf) / float(fps)
    else:
        new_mel = np.concatenate([left, right], axis=2)

    keep_left = beats_sec < splice_t - 1e-4
    keep_right = beats_sec > splice_t + actual_drop_sec + 1e-4
    new_beats = np.concatenate([beats_sec[keep_left], beats_sec[keep_right] - actual_drop_sec])
    new_nums = np.concatenate([beat_numbers[keep_left], beat_numbers[keep_right]])

    c_left = cues_sec[cues_sec < splice_t]
    c_right = cues_sec[cues_sec > splice_t + actual_drop_sec] - actual_drop_sec
    new_cues = np.concatenate([c_left, c_right])

    return SynthResult(
        mel=new_mel,
        beats_sec=new_beats,
        beat_numbers=new_nums,
        cues_sec=new_cues,
        explicit_anchors_sec=[splice_t],
        explicit_elasticity=0.0,
        kind="bootleg_splice",
    )


def warp_rubato_drift(
    mel: np.ndarray,
    beats_sec: np.ndarray,
    beat_numbers: np.ndarray,
    cues_sec: np.ndarray,
    rng: np.random.Generator,
    fps: int = FPS,
) -> SynthResult:
    """Apply smooth low-frequency live-drummer tempo drift (+/-2.5-6% organic wander)."""
    t_src = mel.shape[2]
    dur_src = t_src / float(fps)
    if dur_src < 25.0 or len(beats_sec) < 24:
        return warp_global_speed(mel, beats_sec, beat_numbers, cues_sec, 1.0, fps=fps)

    # Sum of 3 smooth low-frequency sinusoids (periods 12s..50s)
    max_out = int(round(dur_src * 1.15 * fps))
    out_times = np.arange(max_out, dtype=np.float64) / float(fps)
    drift = np.zeros_like(out_times)
    for _ in range(3):
        amp = float(rng.uniform(0.012, 0.025))
        period = float(rng.uniform(12.0, 48.0))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        drift += amp * np.sin(2.0 * np.pi * out_times / period + phase)

    base_rate = float(rng.uniform(0.95, 1.05))
    rate_curve = np.clip(base_rate * (1.0 + drift), 0.85, 1.18)
    src_times = np.cumsum(rate_curve) / float(fps)
    src_times = np.concatenate([[0.0], src_times[:-1]])
    valid_len = int(np.searchsorted(src_times, dur_src - 1.0 / fps))
    valid_len = max(32, min(valid_len, max_out))
    out_times = out_times[:valid_len]
    src_times = src_times[:valid_len]

    new_mel = _resample_mel_time(mel, src_times * fps)
    in_range = (beats_sec >= src_times[0]) & (beats_sec <= src_times[-1])
    new_beats = np.interp(beats_sec[in_range], src_times, out_times)
    new_nums = beat_numbers[in_range]
    new_cues = _invert_monotone_map(out_times, src_times, cues_sec)

    return SynthResult(
        mel=new_mel,
        beats_sec=new_beats,
        beat_numbers=new_nums,
        cues_sec=new_cues,
        explicit_anchors_sec=[],
        explicit_elasticity=1.0,
        kind="rubato_drift",
    )


def apply_drumless_breakdown(
    mel: np.ndarray,
    beats_sec: np.ndarray,
    beat_numbers: np.ndarray,
    cues_sec: np.ndarray,
    rng: np.random.Generator,
    fps: int = FPS,
) -> SynthResult:
    """Suppress percussive transients over 1-2 random 8-16 bar windows while keeping exact beats.

    Directly teaches the whole-song macro Transformer to hold phase steady across
    long drumless pads/vocals without drifting.
    """
    out = mel.copy()
    t_len = out.shape[2]
    if t_len < 30 * fps:
        return SynthResult(out, beats_sec, beat_numbers, cues_sec, [], None, "breakdown_noop")

    ibi = float(np.median(np.diff(beats_sec))) if len(beats_sec) >= 2 else 0.5
    n_spans = int(rng.integers(1, 3))
    for _ in range(n_spans):
        bars = int(rng.choice([4, 8, 12, 16]))
        span_frames = int(round(bars * 4 * ibi * fps))
        if span_frames >= t_len // 2:
            span_frames = max(4 * fps, t_len // 4)
        start = int(rng.integers(2 * fps, max(2 * fps + 1, t_len - span_frames - 2 * fps)))
        end = min(t_len, start + span_frames)

        # Smooth temporal low-pass on both channels + strong attenuation of transient Ch1
        # (preserves sustained harmonic chords/pads while removing sharp kick/snare impulses)
        fade = min(int(0.5 * fps), (end - start) // 4)
        env = np.ones(end - start, dtype=np.float32)
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            env[:fade] = ramp
            env[-fade:] = ramp[::-1]

        harm_smoothed = uniform_filter1d(out[0, :, start:end], size=15, axis=1)
        # Attenuate sub-bass kick band (lowest 18 mel bins) and transient channel Ch1
        harm_smoothed[:18, :] *= 0.25
        perc_muted = uniform_filter1d(out[1, :, start:end], size=21, axis=1) * 0.15

        w = env[None, :]
        out[0, :, start:end] = (1.0 - w) * out[0, :, start:end] + w * harm_smoothed
        out[1, :, start:end] = (1.0 - w) * out[1, :, start:end] + w * perc_muted

    return SynthResult(
        mel=out,
        beats_sec=beats_sec,
        beat_numbers=beat_numbers,
        cues_sec=cues_sec,
        explicit_anchors_sec=[],
        explicit_elasticity=None,
        kind="drumless_breakdown",
    )


def apply_random_synth_dj(
    mel: np.ndarray,
    beats_sec: np.ndarray,
    beat_numbers: np.ndarray,
    cues_sec: np.ndarray,
    rng: np.random.Generator,
    prob: float = 0.45,
    fps: int = FPS,
) -> SynthResult:
    """Stochastically apply one of the synthetic DJ failure modes during training."""
    if rng.random() > prob:
        # Mild uniform tempo jitter 50% of the remaining time for broad BPM coverage
        if rng.random() < 0.5:
            rate = float(rng.uniform(0.88, 1.12))
            return warp_global_speed(mel, beats_sec, beat_numbers, cues_sec, rate, fps=fps)
        return SynthResult(mel, beats_sec, beat_numbers, cues_sec, [], None, "clean")

    mode = str(rng.choice(["tempo_ramp", "bootleg_splice", "rubato_drift", "breakdown"], p=[0.25, 0.20, 0.25, 0.30]))
    if mode == "tempo_ramp":
        return warp_tempo_ramp(mel, beats_sec, beat_numbers, cues_sec, rng, fps=fps)
    if mode == "bootleg_splice":
        return warp_bootleg_splice(mel, beats_sec, beat_numbers, cues_sec, rng, fps=fps)
    if mode == "rubato_drift":
        return warp_rubato_drift(mel, beats_sec, beat_numbers, cues_sec, rng, fps=fps)
    return apply_drumless_breakdown(mel, beats_sec, beat_numbers, cues_sec, rng, fps=fps)


# ---------------------------------------------------------------------------
# Waveform-level synthetic DJ stress-test generators (for real-audio benchmarks)
# ---------------------------------------------------------------------------

def synth_wav_breakdown(
    y: np.ndarray,
    beats_sec: np.ndarray,
    start_beat: int,
    duration_beats: int = 32,
    sr: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove drums via HPSS over a real waveform span while keeping ground-truth beats intact."""
    if start_beat + duration_beats >= len(beats_sec):
        return y.copy(), beats_sec.copy()
    s0 = int(round(beats_sec[start_beat] * sr))
    s1 = int(round(beats_sec[start_beat + duration_beats] * sr))
    s0 = max(0, min(s0, y.size))
    s1 = max(s0, min(s1, y.size))
    if s1 - s0 < sr * 2:
        return y.copy(), beats_sec.copy()

    seg = y[s0:s1]
    harm, _ = librosa.effects.hpss(seg)
    xf = min(int(0.25 * sr), (s1 - s0) // 4)
    env = np.ones(s1 - s0, dtype=np.float32)
    if xf > 0:
        r = np.linspace(0.0, 1.0, xf, dtype=np.float32)
        env[:xf] = r
        env[-xf:] = r[::-1]
    out = y.copy()
    out[s0:s1] = (1.0 - env) * seg + env * harm.astype(np.float32)
    return out, beats_sec.copy()


def synth_wav_bootleg_splice(
    y: np.ndarray,
    beats_sec: np.ndarray,
    beat_numbers: np.ndarray,
    splice_beat: int,
    drop_beats: float = 1.5,
    sr: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Splice a real waveform with a fractional-beat jump and 10 ms Hann crossfade."""
    ibi = float(np.median(np.diff(beats_sec)))
    splice_t = float(beats_sec[splice_beat])
    drop_sec = drop_beats * ibi
    s_cut = int(round(splice_t * sr))
    s_drop = int(round(drop_sec * sr))
    xf = int(round(0.010 * sr))
    if s_cut + s_drop + xf >= y.size:
        return y.copy(), beats_sec.copy(), beat_numbers.copy(), splice_t

    left = y[:s_cut]
    right = y[s_cut + s_drop :]
    w = np.linspace(0.0, 1.0, xf, dtype=np.float32)
    seam = (1.0 - w) * left[-xf:] + w * right[:xf]
    out = np.concatenate([left[:-xf], seam, right[xf:]])
    actual_drop = (s_drop + xf) / float(sr)

    kl = beats_sec < splice_t - 1e-4
    kr = beats_sec > splice_t + actual_drop + 1e-4
    new_beats = np.concatenate([beats_sec[kl], beats_sec[kr] - actual_drop])
    new_nums = np.concatenate([beat_numbers[kl], beat_numbers[kr]])
    return out.astype(np.float32), new_beats, new_nums, splice_t
