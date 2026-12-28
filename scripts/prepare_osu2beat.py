#!/usr/bin/env python3
"""Download MD5-verified audio for osu2beat2025 & build a PhaseIt manifest.

Supports disjoint train/val/test preparation (`--exclude-manifest`) and prioritizing
odd-meter / meter-switching tracks (`--prioritize-odd-meter`) for PhaseIt v3.5+.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from rich.console import Console
from tqdm import tqdm

from phaseit.data.manifest import TrackRecord, load_manifest, save_manifest

MIRRORS = (
    "https://api.nerinyan.moe/d/{set_id}?nv=1",
    "https://osu.direct/api/d/{set_id}?noVideo=1",
)

AUDIO_EXTS = (".mp3", ".ogg", ".wav", ".flac", ".m4a")


def _parse_beats_text(text: str) -> tuple[list[float], list[int]]:
    beats: list[float] = []
    nums: list[int] = []
    for line in text.splitlines():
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


def _has_interior_odd_meter(nums: list[int]) -> bool:
    dbs = [i for i, n in enumerate(nums) if n == 1]
    if len(dbs) < 2:
        return False
    return any((dbs[j + 1] - dbs[j]) != 4 for j in range(len(dbs) - 1))


def _fetch_verified_audio(
    set_id: str,
    expected_md5: str,
    max_bytes: int = 25 * 1024 * 1024,
) -> tuple[bytes, str] | None:
    session = requests.Session()
    session.headers["User-Agent"] = "PhaseIt-MIR-Research/0.2 (osu2beat2025)"
    for tpl in MIRRORS:
        url = tpl.format(set_id=set_id)
        try:
            with session.get(url, timeout=(10, 20), stream=True) as resp:
                if resp.status_code == 429:
                    time.sleep(1.5)
                    continue
                if resp.status_code != 200:
                    continue
                cl = resp.headers.get("Content-Length")
                if cl and int(cl) > max_bytes:
                    continue
                buf = bytearray()
                too_big = False
                t0 = time.monotonic()
                for chunk in resp.iter_content(chunk_size=131072):
                    buf.extend(chunk)
                    if len(buf) > max_bytes or (time.monotonic() - t0) > 25.0:
                        too_big = True
                        break
                if too_big or len(buf) < 4096:
                    continue
            with zipfile.ZipFile(io.BytesIO(buf)) as osz:
                for info in osz.infolist():
                    if info.is_dir():
                        continue
                    ext = Path(info.filename).suffix.lower()
                    if ext not in AUDIO_EXTS:
                        continue
                    data = osz.read(info.filename)
                    if hashlib.md5(data).hexdigest().lower() == expected_md5.lower():
                        return data, ext
        except Exception:
            continue
    return None


def _process_one(
    md5: str,
    set_id: str,
    beats: list[float],
    nums: list[int],
    audio_dir: Path,
    split: str,
    delay: float,
) -> TrackRecord | None:
    existing = list(audio_dir.glob(f"{md5}.*"))
    if existing:
        audio_path = existing[0]
    else:
        fetched = _fetch_verified_audio(set_id, md5)
        if delay > 0:
            time.sleep(delay)
        if fetched is None:
            return None
        blob, ext = fetched
        audio_path = audio_dir / f"{md5}{ext}"
        audio_path.write_bytes(blob)

    try:
        dur = float(sf.info(str(audio_path)).duration)
    except Exception:
        dur = beats[-1] + 1.0

    diffs = np.diff(np.asarray(beats, dtype=np.float64))
    ibis_bpm = 60.0 / np.maximum(diffs, 1e-4)
    is_const = bool(np.std(ibis_bpm) < 0.45)

    return TrackRecord(
        track_id=f"osu2beat2025:{md5}_{set_id}",
        source="osu2beat2025",
        split=split,  # type: ignore[arg-type]
        title=f"osu_{set_id}",
        artist="",
        artist_group=f"osu_{set_id}",
        audio_path=str(audio_path.resolve()),
        codec=audio_path.suffix.lstrip(".").lower(),
        duration_sec=dur,
        is_constant_bpm=is_const,
        median_bpm=float(np.median(ibis_bpm)),
        beats_sec=beats,
        beat_numbers=nums,
        downbeats_sec=[t for t, n in zip(beats, nums) if n == 1],
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", type=Path, default=Path("data/osu2mir/osu2beat2025_metered_beats.zip"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/osu2beat"))
    ap.add_argument("--out-manifest", type=Path, default=Path("data/manifest_osu2beat.jsonl"))
    ap.add_argument(
        "--exclude-manifest",
        type=Path,
        default=None,
        help="Optional manifest whose MD5s must be strictly excluded (e.g. frozen OOD test set)",
    )
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--prioritize-odd-meter", action="store_true", help="Fetch non-4/4 interior-meter tracks first")
    ap.add_argument("--cache-only", action="store_true", help="Only build manifest from already-cached audio files")
    ap.add_argument("--limit", type=int, default=100, help="Number of distinct songs to fetch (0 = all)")
    ap.add_argument("--workers", type=int, default=4, help="Concurrent polite download workers")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--delay", type=float, default=0.25, help="Polite delay (sec) per worker")
    args = ap.parse_args()

    console = Console()
    audio_dir = args.out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    excluded_md5s: set[str] = set()
    if args.exclude_manifest is not None and args.exclude_manifest.exists():
        for rec in load_manifest(args.exclude_manifest):
            if ":" in rec.track_id:
                excluded_md5s.add(rec.track_id.split(":", 1)[1].split("_", 1)[0].lower())
        console.print(f"Excluding [bold]{len(excluded_md5s)}[/bold] MD5s from {args.exclude_manifest}")

    # Deduplicate by expected audio MD5
    entries_by_md5: dict[str, tuple[str, list[float], list[int], bool]] = {}
    with zipfile.ZipFile(args.zip) as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith("_beats_metered.txt"):
                continue
            stem = Path(name).name
            parts = stem.split("_")
            if len(parts) < 3:
                continue
            md5, set_id = parts[0].lower(), parts[1]
            if md5 in excluded_md5s or md5 in entries_by_md5:
                continue
            beats, nums = _parse_beats_text(zf.read(name).decode("utf-8", errors="ignore"))
            if len(beats) < 16:
                continue
            entries_by_md5[md5] = (set_id, beats, nums, _has_interior_odd_meter(nums))

    rng = np.random.default_rng(args.seed)
    all_keys = sorted(entries_by_md5.keys())
    if args.prioritize_odd_meter:
        odd_keys = [k for k in all_keys if entries_by_md5[k][3]]
        four_keys = [k for k in all_keys if not entries_by_md5[k][3]]
        rng.shuffle(odd_keys)
        rng.shuffle(four_keys)
        ordered_keys = odd_keys + four_keys
    else:
        rng.shuffle(all_keys)
        ordered_keys = all_keys

    if args.cache_only:
        ordered_keys = [k for k in ordered_keys if list(audio_dir.glob(f"{k}.*"))]
        console.print(f"Cache-only mode: found [bold]{len(ordered_keys)}[/bold] cached disjoint audio files")

    target_n = args.limit if args.limit > 0 else len(ordered_keys)
    records: list[TrackRecord] = []
    failed = 0

    # Submit in modest chunks so we stop promptly once `target_n` succeeded
    chunk_size = max(args.workers * 4, 16)
    pbar = tqdm(total=target_n, desc=f"Preparing osu2beat2025 ({args.split})")
    idx = 0
    while idx < len(ordered_keys) and len(records) < target_n:
        batch_keys = ordered_keys[idx : idx + chunk_size]
        idx += chunk_size
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(
                    _process_one,
                    md5,
                    entries_by_md5[md5][0],
                    entries_by_md5[md5][1],
                    entries_by_md5[md5][2],
                    audio_dir,
                    args.split,
                    args.delay,
                )
                for md5 in batch_keys
            ]
            for fut in as_completed(futs):
                rec = fut.result()
                if rec is None:
                    failed += 1
                elif len(records) < target_n:
                    records.append(rec)
                    pbar.update(1)
    pbar.close()

    # Keep deterministic ordering
    records.sort(key=lambda r: r.track_id)
    save_manifest(records, args.out_manifest)
    n_dyn = sum(1 for r in records if not r.is_constant_bpm)
    n_odd = sum(1 for r in records if _has_interior_odd_meter(r.beat_numbers))
    console.print(
        f"[green]Prepared {len(records)} MD5-verified osu2beat2025 tracks[/green] "
        f"(split={args.split}, odd_meter={n_odd}, dynamic={n_dyn}, failed={failed}) -> {args.out_manifest}"
    )


if __name__ == "__main__":
    main()
