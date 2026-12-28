#!/usr/bin/env python3
"""Stage neutral-named copies of PhaseIt test audio for clean Rekordbox auto-analysis benchmarking.

Copies test audio into `data/rb_eval_stage/` with fresh paths (`jm_001`, `osu_001`, `br_001`,
and optional `sb_001`/`sp_001` stress WAVs) so Rekordbox treats them as brand-new tracks
without touching your real locked library files or metadata tags.

Writes `stage_map.json` so `scripts/benchmark.py --rb-preds ... --rb-stage-map ...` maps
exported Rekordbox PQTZ predictions directly back to ground-truth tracks.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from rich.console import Console
from tqdm import tqdm

from phaseit.constants import SAMPLE_RATE
from phaseit.data.features import decode_audio
from phaseit.data.manifest import load_manifest
from phaseit.data.synth_dj import synth_wav_bootleg_splice, synth_wav_breakdown


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("data/rb_eval_stage"))
    ap.add_argument("--jack-manifest", type=Path, default=Path("data/manifest_v3.jsonl"))
    ap.add_argument("--osu-manifest", type=Path, default=Path("data/manifest_osu2beat.jsonl"))
    ap.add_argument("--ballroom-manifest", type=Path, default=Path("data/manifest_ballroom_aligned.jsonl"))
    ap.add_argument(
        "--with-stress",
        action="store_true",
        help="Also render 32-beat HPSS breakdown & 1.5-beat bootleg splice WAVs for the reference DJ split",
    )
    ap.add_argument("--stress-limit", type=int, default=0, help="Max constant tracks to render stress WAVs for (0=all)")
    ap.add_argument("--backend", choices=["ffmpeg", "coreaudio"], default="ffmpeg")
    args = ap.parse_args()

    console = Console()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    by_stem: dict[str, dict[str, str]] = {}
    by_key: dict[str, str] = {}
    staged_paths: dict[str, list[str]] = {
        "jack_master": [],
        "osu2beat": [],
        "ballroom": [],
        "stress_breakdown": [],
        "stress_splice": [],
    }

    def _stage_manifest(
        manifest_path: Path,
        split: str,
        dataset: str,
        prefix: str,
        remux_unique: bool = False,
    ) -> list:
        if not manifest_path.exists():
            return []
        recs = load_manifest(manifest_path, split=split)
        sub = out_dir / dataset
        sub.mkdir(parents=True, exist_ok=True)
        for i, rec in enumerate(tqdm(recs, desc=f"Staging {dataset}"), start=1):
            src = Path(rec.audio_path)
            if not src.exists():
                continue
            ext = src.suffix.lower() or ".wav"
            stem = f"{prefix}_{i:03d}"
            dst = sub / f"{stem}{ext}"
            if remux_unique:
                # Remux audio stream bit-identically with a unique tag so rekord-ripper's
                # duplicate-bytes guard treats it as a fresh benchmark copy without touching
                # the original library file or altering audio samples/codec priming.
                cmd = [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(src),
                    "-map",
                    "0:a:0",
                    "-c",
                    "copy",
                    "-metadata",
                    f"comment=phaseit_bench_{stem}",
                    "-metadata",
                    f"title={stem}",
                    str(dst),
                ]
                proc = subprocess.run(cmd, capture_output=True)
                if proc.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
                    dst = sub / f"{stem}.wav"
                    y = decode_audio(src, backend=args.backend)
                    sf.write(str(dst), y, SAMPLE_RATE, subtype="PCM_16")
            elif not dst.exists():
                shutil.copy2(src, dst)
            by_stem[stem] = {
                "dataset": dataset,
                "track_id": rec.track_id,
                "tag": "orig",
                "staged_path": str(dst),
            }
            by_key[f"{rec.track_id}|orig"] = stem
            staged_paths[dataset].append(str(dst))
        return recs

    jm_recs = _stage_manifest(args.jack_manifest, "test", "jack_master", "jm", remux_unique=True)
    _stage_manifest(args.osu_manifest, "test", "osu2beat", "osu")
    _stage_manifest(args.ballroom_manifest, "test", "ballroom", "br")

    if args.with_stress and jm_recs:
        const_recs = [r for r in jm_recs if r.is_constant_bpm and len(r.beats_sec) >= 80]
        if args.stress_limit > 0:
            const_recs = const_recs[: args.stress_limit]
        bd_dir = out_dir / "stress_breakdown"
        sp_dir = out_dir / "stress_splice"
        bd_dir.mkdir(parents=True, exist_ok=True)
        sp_dir.mkdir(parents=True, exist_ok=True)
        for i, rec in enumerate(tqdm(const_recs, desc="Rendering stress WAVs"), start=1):
            rb_arr = np.asarray(rec.beats_sec, dtype=np.float64)
            rn_arr = np.asarray(rec.beat_numbers, dtype=np.int32)
            stem_bd = f"sb_{i:03d}"
            stem_sp = f"sp_{i:03d}"
            dst_bd = bd_dir / f"{stem_bd}.wav"
            dst_sp = sp_dir / f"{stem_sp}.wav"
            if not (dst_bd.exists() and dst_sp.exists()):
                y = decode_audio(rec.audio_path, backend=args.backend)
                if not dst_bd.exists():
                    y_bd, _ = synth_wav_breakdown(y, rb_arr, start_beat=len(rb_arr) // 3, duration_beats=32)
                    sf.write(str(dst_bd), y_bd, SAMPLE_RATE, subtype="PCM_16")
                if not dst_sp.exists():
                    y_sp, _, _, _ = synth_wav_bootleg_splice(
                        y, rb_arr, rn_arr, splice_beat=len(rb_arr) // 2, drop_beats=1.5
                    )
                    sf.write(str(dst_sp), y_sp, SAMPLE_RATE, subtype="PCM_16")
            by_stem[stem_bd] = {
                "dataset": "jack_master",
                "track_id": rec.track_id,
                "tag": "stress_breakdown",
                "staged_path": str(dst_bd),
            }
            by_key[f"{rec.track_id}|stress_breakdown"] = stem_bd
            staged_paths["stress_breakdown"].append(str(dst_bd))

            by_stem[stem_sp] = {
                "dataset": "jack_master",
                "track_id": rec.track_id,
                "tag": "stress_splice",
                "staged_path": str(dst_sp),
            }
            by_key[f"{rec.track_id}|stress_splice"] = stem_sp
            staged_paths["stress_splice"].append(str(dst_sp))

    map_path = out_dir / "stage_map.json"
    map_path.write_text(
        json.dumps({"by_stem": by_stem, "by_key": by_key, "staged_paths": staged_paths}, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = {k: len(v) for k, v in staged_paths.items() if v}
    console.print(f"[green]Staged Rekordbox benchmark audio[/green] -> {out_dir} | counts={summary}")
    console.print(f"Stage map written to {map_path}")


if __name__ == "__main__":
    main()
