#!/usr/bin/env python3
"""Render an audible click-track overlay to ear-check predicted beat & downbeat grids."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from phaseit.constants import SAMPLE_RATE
from phaseit.data.features import decode_audio, normalize_waveform
from phaseit.predict import predict_audio


def _make_click(freq_hz: float, dur_ms: float = 28.0, sr: int = SAMPLE_RATE, amp: float = 0.75) -> np.ndarray:
    n = int(round(sr * dur_ms / 1000.0))
    t = np.arange(n, dtype=np.float32) / float(sr)
    env = np.exp(-t * 140.0)
    return (amp * env * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def overlay_clicks(
    audio: np.ndarray,
    beats: list[tuple[float, int]],
    sr: int = SAMPLE_RATE,
    phrase_offset: int = 0,
    audio_gain: float = 0.65,
) -> np.ndarray:
    """Mix synthesized woodblock clicks onto mono audio.

    - Phrase-1 downbeat: 1760 Hz (bright accent)
    - Bar-1 downbeat (`beat_number == 1`): 1320 Hz
    - Beats 2, 3, 4: 880 Hz
    """
    out = audio.astype(np.float32) * audio_gain
    c_phrase = _make_click(1760.0, amp=0.85, sr=sr)
    c_db = _make_click(1320.0, amp=0.75, sr=sr)
    c_beat = _make_click(880.0, amp=0.48, sr=sr)

    for idx, (t_sec, bn) in enumerate(beats):
        pos = int(round(t_sec * sr))
        if pos < 0 or pos >= out.size:
            continue
        if bn == 1 and ((idx - phrase_offset) % 16 == 0):
            click = c_phrase
        elif bn == 1:
            click = c_db
        else:
            click = c_beat
        end = min(out.size, pos + click.size)
        out[pos:end] += click[: end - pos]

    return np.clip(out, -0.99, 0.99)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--grid-json", type=Path, default=None, help="Precomputed grid JSON from phaseit-predict")
    ap.add_argument("--mode", choices=["auto", "constant", "elastic"], default="auto")
    ap.add_argument("--out", type=Path, required=True, help="Output WAV file")
    args = ap.parse_args()

    audio = normalize_waveform(decode_audio(args.audio, sr=SAMPLE_RATE))

    if args.grid_json is not None:
        data = json.loads(args.grid_json.read_text(encoding="utf-8"))
        beats = [(b["time_ms"] / 1000.0, int(b["beat_number"])) for b in data["beats"]]
        phrase_off = int(data.get("phrase_offset_beats", 0))
    elif args.checkpoint is not None:
        grid = predict_audio(args.audio, args.checkpoint, mode=args.mode)
        beats = [(b.time_sec, b.beat_number) for b in grid.beats]
        phrase_off = grid.phrase_offset_beats
        print(f"Decoded {len(beats)} beats | regime={grid.regime} | median_bpm={grid.median_bpm:.2f}")
    else:
        raise SystemExit("Pass either --checkpoint or --grid-json")

    rendered = overlay_clicks(audio, beats, sr=SAMPLE_RATE, phrase_offset=phrase_off)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.out), rendered, SAMPLE_RATE)
    print(f"Wrote click-track audition to {args.out}")


if __name__ == "__main__":
    main()
