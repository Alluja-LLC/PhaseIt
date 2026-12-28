#!/usr/bin/env python3
"""Merge Rekordbox (v3) + Ballroom + disjoint osu2beat2025 into a unified leak-free v4 manifest.

Guarantees:
- Preserves the exact frozen 107-track reference DJ test split from `manifest_v3.jsonl`.
- Excludes Ballroom's `test` split (so `manifest_ballroom.jsonl --split test` stays a pure OOD acoustic/3/4 test set).
- Excludes every MD5 present in `manifest_osu2beat.jsonl` (so the 50-track osu2beat OOD test set stays 100% leak-free).
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from rich.console import Console

from phaseit.data.manifest import TrackRecord, load_manifest, save_manifest


def _meter_summary(records: list[TrackRecord]) -> dict[int, int]:
    bars: Counter[int] = Counter()
    for r in records:
        nums = r.beat_numbers
        dbs = [i for i, n in enumerate(nums) if n == 1]
        for j in range(len(dbs) - 1):
            bars[dbs[j + 1] - dbs[j]] += 1
    return dict(bars.most_common(8))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=Path("data/manifest_v3.jsonl"))
    ap.add_argument("--extra-rekordbox", type=Path, default=Path("data/manifest_extra_aligned.jsonl"))
    ap.add_argument("--ballroom", type=Path, default=Path("data/manifest_ballroom_aligned.jsonl"))
    ap.add_argument("--osu-train", type=Path, default=Path("data/manifest_osu2beat_train_aligned.jsonl"))
    ap.add_argument("--osu-test", type=Path, default=Path("data/manifest_osu2beat.jsonl"))
    ap.add_argument("--osu-val-frac", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("data/manifest_v4.jsonl"))
    args = ap.parse_args()

    console = Console()
    base_recs = load_manifest(args.base)
    seen_ids = {r.track_id for r in base_recs}
    test_groups = {r.artist_group for r in base_recs if r.split == "test"}
    merged: list[TrackRecord] = list(base_recs)

    # 0. Add extra Rekordbox tracks (strictly excluding frozen test artist_groups & duplicates!)
    if args.extra_rekordbox.exists():
        from phaseit.data.manifest import assign_splits, normalize_text

        seen_meta = {
            (normalize_text(r.artist), normalize_text(r.title), int(round(r.duration_sec / 2.0)))
            for r in base_recs
            if r.title and r.artist
        }
        hz_pool: list[TrackRecord] = []
        skipped_leak = 0
        skipped_dup = 0
        for r in load_manifest(args.extra_rekordbox):
            if r.track_id in seen_ids:
                skipped_dup += 1
                continue
            mk = (normalize_text(r.artist), normalize_text(r.title), int(round(r.duration_sec / 2.0)))
            if r.title and r.artist and mk in seen_meta:
                skipped_dup += 1
                continue
            if r.artist_group in test_groups:
                skipped_leak += 1
                continue
            hz_pool.append(r)
            seen_ids.add(r.track_id)
            if r.title and r.artist:
                seen_meta.add(mk)
        hz_split = assign_splits(hz_pool, val_frac=0.08, test_frac=0.0, seed=args.seed)
        merged.extend(hz_split)
        n_hz_tr = sum(1 for r in hz_split if r.split == "train")
        n_hz_va = sum(1 for r in hz_split if r.split == "val")
        console.print(
            f"Added [bold]{len(hz_split)}[/bold] extra Rekordbox tracks "
            f"(train={n_hz_tr}, val={n_hz_va}, skipped_dup={skipped_dup}, skipped_test_artist={skipped_leak})"
        )

    # 1. Add Ballroom train + val (strictly keep Ballroom test out of training!)
    if args.ballroom.exists():
        br = load_manifest(args.ballroom)
        added_br = 0
        for r in br:
            if r.split in ("train", "val") and r.track_id not in seen_ids:
                merged.append(r)
                seen_ids.add(r.track_id)
                added_br += 1
        console.print(f"Added [bold]{added_br}[/bold] Ballroom train/val tracks (excluded Ballroom test split)")

    # 2. Add disjoint osu2beat train/val (strictly verify zero MD5 overlap with frozen osu2beat test!)
    osu_test_md5s: set[str] = set()
    if args.osu_test.exists():
        for r in load_manifest(args.osu_test):
            if ":" in r.track_id:
                osu_test_md5s.add(r.track_id.split(":", 1)[1].split("_", 1)[0].lower())

    if args.osu_train.exists():
        osu_raw = [
            r
            for r in load_manifest(args.osu_train)
            if r.track_id not in seen_ids
            and (r.track_id.split(":", 1)[1].split("_", 1)[0].lower() not in osu_test_md5s)
        ]
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(len(osu_raw))
        n_val = max(1, int(round(len(osu_raw) * args.osu_val_frac))) if osu_raw else 0
        val_idx = set(int(i) for i in perm[:n_val])
        for idx, r in enumerate(osu_raw):
            sp = "val" if idx in val_idx else "train"
            merged.append(r.model_copy(update={"split": sp}))
            seen_ids.add(r.track_id)
        console.print(
            f"Added [bold]{len(osu_raw)}[/bold] disjoint osu2beat2025 tracks "
            f"(train={len(osu_raw) - len(val_idx)}, val={len(val_idx)}; 0 test MD5 overlap)"
        )

    save_manifest(merged, args.out)
    sp_cnt = Counter(r.split for r in merged)
    src_cnt = Counter(r.source for r in merged)
    n_dyn = sum(1 for r in merged if not r.is_constant_bpm)
    console.print(
        f"[green]Wrote {len(merged)} tracks[/green] -> {args.out}\n"
        f"  splits={dict(sp_cnt)} | dynamic={n_dyn}\n"
        f"  sources={dict(src_cnt)}\n"
        f"  interior bar meters={_meter_summary(merged)}"
    )


if __name__ == "__main__":
    main()
