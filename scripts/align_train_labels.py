#!/usr/bin/env python3
"""Audit per-track acoustic onset lag and optionally snap SoundCloud-AAC-shifted TRAIN labels.

Scientific rule:
- Computes `(onset_lag_ms, snr)` on every track (train/val/test) for transparent reporting.
- ONLY modifies `train` split labels when `--snap-train-aac` is set and a track sits cleanly
  in the SoundCloud AAC priming band (`-55 ms <= lag_ms <= -25 ms`) with strong onset SNR.
- `val` and `test` ground-truth beat timestamps are NEVER modified.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import librosa
import numpy as np
from rich.console import Console
from tqdm import tqdm

from phaseit.constants import SAMPLE_RATE
from phaseit.data.features import decode_audio
from phaseit.data.manifest import TrackRecord, load_manifest, save_manifest


def _measure_from_npy(npy_path: Path, beats_sec: list[float], max_lag_ms: float = 60.0) -> tuple[float | None, float]:
    """Estimate onset-to-PQTZ lag directly from a cached 2-channel 50 FPS `.npy` spectrogram."""
    from scipy.interpolate import interp1d

    mel = np.load(npy_path).astype(np.float32)  # (2, 128, T)
    if mel.ndim != 3 or mel.shape[2] < 500:
        return None, 0.0
    # Positive spectral flux on the percussive transient channel (Ch1)
    flux = np.maximum(0.0, np.diff(mel[1], axis=1, prepend=mel[1, :, :1])).sum(axis=0).astype(np.float64)
    if float(np.max(flux)) < 1e-6:
        return None, 0.0

    # Upsample 50 FPS -> 250 Hz (4 ms resolution) via cubic interpolation for sub-frame lag precision
    t_50 = np.arange(flux.size, dtype=np.float64) / 50.0
    up_fps = 250.0
    t_up = np.arange(0.0, t_50[-1], 1.0 / up_fps)
    oenv = np.maximum(0.0, interp1d(t_50, flux, kind="cubic", fill_value=0.0, bounds_error=False)(t_up))

    imp = np.zeros_like(oenv)
    idx = np.rint(np.asarray(beats_sec, dtype=np.float64) * up_fps).astype(np.int64)
    idx = idx[(idx >= 0) & (idx < imp.size)]
    if idx.size < 16:
        return None, 0.0
    imp[idx] = 1.0

    max_bins = round(max_lag_ms * up_fps / 1000.0)
    lags = np.arange(-max_bins, max_bins + 1)
    scores = np.empty(len(lags), dtype=np.float64)
    n = oenv.size
    for i, lag in enumerate(lags):
        if lag >= 0:
            scores[i] = float(np.dot(oenv[lag:], imp[: n - lag]))
        else:
            s = -lag
            scores[i] = float(np.dot(oenv[: n - s], imp[s:]))

    best_i = int(np.argmax(scores))
    med = max(float(np.median(scores)), 1e-6)
    return float(lags[best_i] * 1000.0 / up_fps), float(scores[best_i] / med)


def _measure_one(rec_json: str, max_lag_ms: float = 60.0) -> tuple[str, float | None, float]:
    rec = TrackRecord.model_validate_json(rec_json)
    if rec.audio_path.endswith(".npy"):
        try:
            lag, snr = _measure_from_npy(Path(rec.audio_path), rec.beats_sec, max_lag_ms=max_lag_ms)
            return rec.track_id, lag, snr
        except Exception:
            return rec.track_id, None, 0.0
    try:
        y = decode_audio(rec.audio_path, sr=SAMPLE_RATE, backend="ffmpeg")
    except Exception:
        return rec.track_id, None, 0.0
    if y.size < SAMPLE_RATE * 10:
        return rec.track_id, None, 0.0

    hop = 22  # ~1 ms
    onset_fps = SAMPLE_RATE / hop
    oenv = librosa.onset.onset_strength(y=y, sr=SAMPLE_RATE, hop_length=hop, n_fft=512)
    if oenv.size == 0 or float(np.max(oenv)) < 1e-6:
        return rec.track_id, None, 0.0

    imp = np.zeros_like(oenv)
    idx = np.rint(np.asarray(rec.beats_sec, dtype=np.float64) * onset_fps).astype(np.int64)
    idx = idx[(idx >= 0) & (idx < imp.size)]
    if idx.size < 16:
        return rec.track_id, None, 0.0
    imp[idx] = 1.0

    max_bins = round(max_lag_ms * onset_fps / 1000.0)
    lags = np.arange(-max_bins, max_bins + 1)
    scores = np.empty(len(lags), dtype=np.float64)
    n = oenv.size
    for i, lag in enumerate(lags):
        if lag >= 0:
            scores[i] = float(np.dot(oenv[lag:], imp[: n - lag]))
        else:
            s = -lag
            scores[i] = float(np.dot(oenv[: n - s], imp[s:]))

    best_i = int(np.argmax(scores))
    med = max(float(np.median(scores)), 1e-6)
    snr = float(scores[best_i] / med)
    lag_ms = float(lags[best_i] * 1000.0 / onset_fps)
    return rec.track_id, lag_ms, snr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--snap-train-aac", action="store_true", help="Snap -55..-25ms AAC-shifted train tracks")
    ap.add_argument(
        "--snap-train-osu",
        action="store_true",
        help="Snap +15..+45ms BASS MP3 priming offset on osu2beat train tracks only",
    )
    ap.add_argument("--min-snr", type=float, default=2.2)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    console = Console()
    records = load_manifest(args.manifest)
    lag_by_id: dict[str, tuple[float | None, float]] = {}

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_measure_one, r.model_dump_json()) for r in records]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Auditing acoustic onset alignment"):
            tid, lag, snr = fut.result()
            lag_by_id[tid] = (lag, snr)

    updated: list[TrackRecord] = []
    snapped_count = 0
    clean_test = total_test = 0

    for r in records:
        lag, snr = lag_by_id.get(r.track_id, (None, 0.0))
        if r.split == "test":
            total_test += 1
            if lag is not None and abs(lag) <= 15.0:
                clean_test += 1

        should_snap_aac = (
            args.snap_train_aac
            and r.split == "train"
            and lag is not None
            and snr >= args.min_snr
            and (-55.0 <= lag <= -25.0)
        )
        should_snap_osu = (
            args.snap_train_osu
            and r.split == "train"
            and r.source.startswith("osu2beat")
            and lag is not None
            and snr >= args.min_snr
            and (15.0 <= lag <= 45.0)
        )
        if should_snap_aac or should_snap_osu:
            shift_sec = lag / 1000.0
            new_beats = [max(0.0, t + shift_sec) for t in r.beats_sec]
            new_dbs = [max(0.0, t + shift_sec) for t in r.downbeats_sec]
            new_cues = [max(0.0, t + shift_sec) for t in r.cues_sec]
            updated.append(
                r.model_copy(
                    update={
                        "beats_sec": new_beats,
                        "downbeats_sec": new_dbs,
                        "cues_sec": new_cues,
                        "onset_lag_ms": round(lag, 2),
                        "label_snapped_ms": round(lag, 2),
                    }
                )
            )
            snapped_count += 1
        else:
            updated.append(
                r.model_copy(
                    update={
                        "onset_lag_ms": round(lag, 2) if lag is not None else None,
                        "label_snapped_ms": 0.0,
                    }
                )
            )

    save_manifest(updated, args.out)
    console.print(
        f"[green]Wrote {len(updated)} tracks[/green] to {args.out} | "
        f"train AAC-shifted snapped: [bold]{snapped_count}[/bold] | "
        f"test cleanly aligned (|lag|<=15ms): [bold]{clean_test}/{total_test}[/bold]"
    )


if __name__ == "__main__":
    main()
