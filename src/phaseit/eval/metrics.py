"""Standard MIR (`mir_eval.beat`) + DJ-strict beat-grid evaluation metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import mir_eval.beat
import numpy as np


@dataclass
class TrackMetrics:
    beat_f1_70ms: float
    beat_f1_25ms: float
    beat_f1_15ms: float
    downbeat_f1_70ms: float
    downbeat_f1_25ms: float
    cmlt: float
    amlt: float
    median_abs_err_ms: float
    p90_abs_err_ms: float
    bpm_err: float
    bpm_jitter: float
    octave_error: float        # 1.0 if predicted BPM is off by ~0.5x or ~2.0x
    bar1_exact_phase: float    # 1.0 if majority bar phase matches ground truth


def _nearest_errors_ms(ref: np.ndarray, est: np.ndarray) -> np.ndarray:
    if ref.size == 0 or est.size == 0:
        return np.array([999.0], dtype=np.float64)
    idx = np.searchsorted(est, ref)
    idx_l = np.clip(idx - 1, 0, est.size - 1)
    idx_r = np.clip(idx, 0, est.size - 1)
    d = np.minimum(np.abs(ref - est[idx_l]), np.abs(ref - est[idx_r]))
    return d * 1000.0


def evaluate_track(
    ref_beats: np.ndarray | list[float],
    ref_downbeats: np.ndarray | list[float],
    est_beats: np.ndarray | list[float],
    est_downbeats: np.ndarray | list[float],
    est_bpms: np.ndarray | list[float] | None = None,
) -> TrackMetrics:
    """Compute standard MIR and strict DJ-grade metrics for one track."""
    rb = np.asarray(ref_beats, dtype=np.float64)
    rd = np.asarray(ref_downbeats, dtype=np.float64)
    eb = np.asarray(est_beats, dtype=np.float64)
    ed = np.asarray(est_downbeats, dtype=np.float64)

    if rb.size < 2 or eb.size < 2:
        return TrackMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 999.0, 999.0, 999.0, 999.0, 1.0, 0.0)

    f1_70 = float(mir_eval.beat.f_measure(rb, eb, f_measure_threshold=0.070))
    f1_25 = float(mir_eval.beat.f_measure(rb, eb, f_measure_threshold=0.025))
    f1_15 = float(mir_eval.beat.f_measure(rb, eb, f_measure_threshold=0.015))

    if rd.size >= 2 and ed.size >= 2:
        db_70 = float(mir_eval.beat.f_measure(rd, ed, f_measure_threshold=0.070))
        db_25 = float(mir_eval.beat.f_measure(rd, ed, f_measure_threshold=0.025))
    else:
        db_70 = db_25 = 0.0

    _, cmlt, _, amlt = mir_eval.beat.continuity(rb, eb)

    errs_ms = _nearest_errors_ms(rb, eb)
    med_err = float(np.median(errs_ms))
    p90_err = float(np.percentile(errs_ms, 90))

    ref_bpm = float(60.0 / np.median(np.diff(rb)))
    est_bpm_ibis = 60.0 / np.maximum(np.diff(eb), 1e-4)
    est_bpm = float(np.median(est_bpm_ibis))
    bpm_err = abs(est_bpm - ref_bpm)

    if est_bpms is not None and len(est_bpms) >= 2:
        bpm_jitter = float(np.std(np.asarray(est_bpms, dtype=np.float64)))
    else:
        bpm_jitter = float(np.std(est_bpm_ibis))

    ratio = est_bpm / max(ref_bpm, 1e-4)
    octave_err = 1.0 if (abs(ratio - 0.5) < 0.06 or abs(ratio - 2.0) < 0.10) else 0.0

    # Bar-1 exact phase: >=75% of reference downbeats matched within 35ms by an estimated downbeat
    if rd.size >= 2 and ed.size >= 2:
        db_errs = _nearest_errors_ms(rd, ed)
        bar1_exact = 1.0 if float(np.mean(db_errs <= 35.0)) >= 0.75 else 0.0
    else:
        bar1_exact = 0.0

    return TrackMetrics(
        beat_f1_70ms=f1_70,
        beat_f1_25ms=f1_25,
        beat_f1_15ms=f1_15,
        downbeat_f1_70ms=db_70,
        downbeat_f1_25ms=db_25,
        cmlt=float(cmlt),
        amlt=float(amlt),
        median_abs_err_ms=med_err,
        p90_abs_err_ms=p90_err,
        bpm_err=bpm_err,
        bpm_jitter=bpm_jitter,
        octave_error=octave_err,
        bar1_exact_phase=bar1_exact,
    )


def aggregate_metrics(items: list[TrackMetrics]) -> dict[str, float]:
    if not items:
        return {}
    keys = list(asdict(items[0]).keys())
    return {k: float(np.mean([getattr(m, k) for m in items])) for k in keys}
