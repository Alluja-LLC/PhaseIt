#!/usr/bin/env python3
"""Measure acoustic onset-to-PQTZ alignment lag by codec (`ffmpeg` vs macOS `coreaudio`).

Run this BEFORE precomputing training spectrograms to verify whether MP3/AAC
files exhibit a systematic decoder priming offset relative to Rekordbox's PQTZ
timestamps.
"""

from __future__ import annotations

import argparse
import json
import platform
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
from rich.console import Console
from rich.table import Table

from phaseit.constants import SAMPLE_RATE
from phaseit.data.features import decode_audio
from phaseit.data.manifest import load_rekordbox_jsonl


def measure_track_lag_ms(
    audio_path: str,
    beats_sec: list[float],
    backend: str = "ffmpeg",
    max_lag_ms: float = 60.0,
) -> float | None:
    """Return signed lag (ms): positive means acoustic transients arrive AFTER PQTZ beats."""
    try:
        y = decode_audio(audio_path, sr=SAMPLE_RATE, backend=backend)
    except Exception:
        return None
    if y.size < SAMPLE_RATE * 10:
        return None

    # Use 1 ms hop (~22 samples) onset strength for fine alignment precision
    hop = 22  # ~0.9977 ms at 22050 Hz
    onset_fps = SAMPLE_RATE / hop
    oenv = librosa.onset.onset_strength(y=y, sr=SAMPLE_RATE, hop_length=hop, n_fft=512)
    if oenv.size == 0 or float(np.max(oenv)) < 1e-6:
        return None

    # Build impulse train at ground-truth PQTZ beat positions
    imp = np.zeros_like(oenv)
    idx = np.rint(np.asarray(beats_sec, dtype=np.float64) * onset_fps).astype(np.int64)
    idx = idx[(idx >= 0) & (idx < imp.size)]
    if idx.size < 16:
        return None
    imp[idx] = 1.0

    # Cross-correlate over [-max_lag, +max_lag]
    max_bins = int(round(max_lag_ms * onset_fps / 1000.0))
    lags = np.arange(-max_bins, max_bins + 1)
    scores = np.empty(len(lags), dtype=np.float64)
    n = oenv.size
    for i, lag in enumerate(lags):
        if lag >= 0:
            scores[i] = float(np.dot(oenv[lag:], imp[: n - lag]))
        else:
            s = -lag
            scores[i] = float(np.dot(oenv[: n - s], imp[s:]))

    best_idx = int(np.argmax(scores))
    return float(lags[best_idx] * 1000.0 / onset_fps)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True, help="Rekordbox export-grids JSONL")
    ap.add_argument("--max-per-codec", type=int, default=30)
    ap.add_argument("--out-json", type=Path, default=None, help="Optional codec offset JSON")
    args = ap.parse_args()

    records = load_rekordbox_jsonl(args.manifest)
    by_codec: dict[str, list] = defaultdict(list)
    for r in records:
        if len(by_codec[r.codec]) < args.max_per_codec:
            by_codec[r.codec].append(r)

    backends = ["ffmpeg"]
    if platform.system() == "Darwin":
        backends.append("coreaudio")

    console = Console()
    table = Table(title="Acoustic Onset vs. Rekordbox PQTZ Alignment (ms)")
    table.add_column("Codec")
    table.add_column("N", justify="right")
    for b in backends:
        table.add_column(f"{b} median (ms)", justify="right")
        table.add_column(f"{b} IQR (ms)", justify="right")

    recommended_offsets: dict[str, dict[str, float]] = {b: {} for b in backends}

    for codec, recs in sorted(by_codec.items()):
        row = [codec, str(len(recs))]
        for b in backends:
            lags = [measure_track_lag_ms(r.audio_path, r.beats_sec, backend=b) for r in recs]
            valid = [x for x in lags if x is not None]
            if not valid:
                row.extend(["-", "-"])
                continue
            med = float(np.median(valid))
            q25, q75 = np.percentile(valid, [25, 75])
            iqr = float(q75 - q25)
            recommended_offsets[b][codec] = round(-med, 2)
            row.extend([f"{med:+.2f}", f"{iqr:.2f}"])
        table.add_row(*row)

    console.print(table)
    console.print(
        "\n[dim]Interpretation: positive lag means audio transients arrive AFTER PQTZ beats; "
        "near 0 ms with low IQR indicates exact decoder alignment with Rekordbox.[/dim]"
    )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(recommended_offsets, indent=2) + "\n", encoding="utf-8")
        console.print(f"Saved recommended per-codec compensation offsets to {args.out_json}")


if __name__ == "__main__":
    main()
