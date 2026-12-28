#!/usr/bin/env python3
"""Download and prepare the public Ballroom dataset (698 acoustic tracks, 175 in 3/4 Waltz).

Audio: MTG UPF ISMIR 2004 Tempo Contest (`data1.tar.gz`)
Annotations: CPJKU BallroomAnnotations (`master.zip`)
"""

from __future__ import annotations

import argparse
import tarfile
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from rich.console import Console
from tqdm import tqdm

from phaseit.data.manifest import TrackRecord, save_manifest

AUDIO_URL = "https://mtg.upf.edu/ismir2004/contest/tempoContest/data1.tar.gz"
ANN_URL = "https://github.com/CPJKU/BallroomAnnotations/archive/refs/heads/master.zip"


def _download_with_progress(url: str, dest: Path, desc: str) -> None:
    if dest.exists() and dest.stat().st_size > 1024:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "PhaseIt-MIR-Research/0.2"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        with tmp.open("wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=desc) as pbar:
            while True:
                chunk = resp.read(262144)
                if not chunk:
                    break
                f.write(chunk)
                pbar.update(len(chunk))
    tmp.replace(dest)


def _parse_beats_file(path: Path) -> tuple[list[float], list[int]]:
    beats: list[float] = []
    nums: list[int] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        try:
            t = float(parts[0])
            bn = int(float(parts[1])) if len(parts) >= 2 else 1
        except ValueError:
            continue
        if beats and t <= beats[-1]:
            continue
        beats.append(t)
        nums.append(max(1, bn))
    return beats, nums


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("data/ballroom"))
    ap.add_argument("--out-manifest", type=Path, default=Path("data/manifest_ballroom.jsonl"))
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--test-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    console = Console()
    audio_tar = args.out_dir / "data1.tar.gz"
    ann_zip = args.out_dir / "BallroomAnnotations.zip"
    audio_root = args.out_dir / "audio"
    ann_root = args.out_dir / "annotations"

    _download_with_progress(AUDIO_URL, audio_tar, "Downloading Ballroom audio (1.45 GB)")
    _download_with_progress(ANN_URL, ann_zip, "Downloading CPJKU BallroomAnnotations")

    if not audio_root.exists() or not any(audio_root.rglob("*.wav")):
        console.print("Extracting Ballroom audio...")
        audio_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(audio_tar, "r:gz") as tf:
            tf.extractall(audio_root, filter="data")

    if not ann_root.exists() or not any(ann_root.rglob("*.beats")):
        console.print("Extracting Ballroom annotations...")
        ann_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ann_zip, "r") as zf:
            zf.extractall(ann_root)

    # Index audio WAVs by stem
    wav_by_stem: dict[str, Path] = {}
    for p in sorted(audio_root.rglob("*.wav")):
        wav_by_stem[p.stem] = p

    records: list[TrackRecord] = []
    style_counts: Counter[str] = Counter()
    for ann in sorted(ann_root.rglob("*.beats")):
        wav = wav_by_stem.get(ann.stem)
        if wav is None:
            continue
        beats, nums = _parse_beats_file(ann)
        if len(beats) < 16:
            continue
        try:
            dur = float(sf.info(str(wav)).duration)
        except Exception:
            dur = beats[-1] + 1.0

        diffs = np.diff(np.asarray(beats, dtype=np.float64))
        ibis_bpm = 60.0 / np.maximum(diffs, 1e-4)
        is_const = bool(np.std(ibis_bpm) < 0.45)
        style = wav.parent.name
        style_counts[style] += 1

        records.append(
            TrackRecord(
                track_id=f"ballroom:{ann.stem}",
                source="ballroom",
                split="train",
                title=ann.stem,
                artist="",
                artist_group=f"ballroom:{ann.stem}",
                genre=style,
                audio_path=str(wav.resolve()),
                codec="wav",
                duration_sec=dur,
                is_constant_bpm=is_const,
                median_bpm=float(np.median(ibis_bpm)),
                beats_sec=beats,
                beat_numbers=nums,
                downbeats_sec=[t for t, n in zip(beats, nums) if n == 1],
            )
        )

    # Stratified split by dance style so 3/4 Waltzes distribute evenly across train/val/test
    rng = np.random.default_rng(args.seed)
    by_style: dict[str, list[TrackRecord]] = defaultdict(list)
    for r in records:
        by_style[r.genre].append(r)

    final_records: list[TrackRecord] = []
    for style, recs in sorted(by_style.items()):
        perm = rng.permutation(len(recs))
        n_test = max(1, int(round(len(recs) * args.test_frac)))
        n_val = max(1, int(round(len(recs) * args.val_frac)))
        for idx_pos, i in enumerate(perm):
            if idx_pos < n_test:
                sp = "test"
            elif idx_pos < n_test + n_val:
                sp = "val"
            else:
                sp = "train"
            final_records.append(recs[int(i)].model_copy(update={"split": sp}))

    final_records.sort(key=lambda r: r.track_id)
    save_manifest(final_records, args.out_manifest)
    sp_cnt = Counter(r.split for r in final_records)
    console.print(
        f"[green]Prepared {len(final_records)} Ballroom tracks[/green] -> {args.out_manifest} "
        f"| splits={dict(sp_cnt)} | styles={dict(style_counts)}"
    )


if __name__ == "__main__":
    main()
