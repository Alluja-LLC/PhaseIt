#!/usr/bin/env python3
"""Precompute and cache 2-channel 50 FPS float16 log-mel spectrograms for all manifest tracks."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from rich.console import Console
from tqdm import tqdm

from phaseit.data.features import decode_audio, extract_multires_mel
from phaseit.data.manifest import TrackRecord, load_manifest


def cache_key_for_track(track_id: str) -> str:
    return hashlib.sha1(track_id.encode("utf-8")).hexdigest()[:16]


def _process_one(
    rec_json: str,
    cache_dir: str,
    backend: str,
    codec_offsets: dict[str, float],
    overwrite: bool,
) -> tuple[str, bool, str]:
    rec = TrackRecord.model_validate_json(rec_json)
    out_path = Path(cache_dir) / f"{cache_key_for_track(rec.track_id)}.npy"
    if out_path.exists() and not overwrite:
        return rec.track_id, True, "cached"
    try:
        offset_ms = float(codec_offsets.get(rec.codec, 0.0))
        audio = decode_audio(rec.audio_path, backend=backend, offset_ms=offset_ms)
        mel = extract_multires_mel(audio)
        tmp = out_path.with_suffix(".tmp.npy")
        np.save(tmp, mel.astype(np.float16))
        tmp.replace(out_path)
        return rec.track_id, True, f"ok ({mel.shape[2]} frames)"
    except Exception as exc:
        return rec.track_id, False, str(exc)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--backend", choices=["ffmpeg", "coreaudio"], default="ffmpeg")
    ap.add_argument("--offsets-json", type=Path, default=None, help="Output of check_alignment.py")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    records = load_manifest(args.manifest)
    codec_offsets: dict[str, float] = {}
    if args.offsets_json is not None and args.offsets_json.exists():
        raw = json.loads(args.offsets_json.read_text(encoding="utf-8"))
        codec_offsets = raw.get(args.backend, raw) if isinstance(raw, dict) else {}

    console = Console()
    ok = fail = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(
                _process_one,
                r.model_dump_json(),
                str(args.cache_dir),
                args.backend,
                codec_offsets,
                args.overwrite,
            )
            for r in records
        ]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Extracting 50 FPS mels"):
            tid, success, msg = fut.result()
            if success:
                ok += 1
            else:
                fail += 1
                console.print(f"[red]FAIL[/red] {tid}: {msg}")

    console.print(f"[green]Done:[/green] {ok} cached, {fail} failed -> {args.cache_dir}")


if __name__ == "__main__":
    main()
