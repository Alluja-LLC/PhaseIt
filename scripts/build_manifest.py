#!/usr/bin/env python3
"""Build a unified, deduplicated, artist-grouped Train/Val/Test manifest."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from rich.console import Console

from phaseit.data.manifest import (
    TrackRecord,
    assign_splits,
    deduplicate_records,
    load_mir_beats_dir,
    load_rekordbox_jsonl,
    save_manifest,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--rekordbox",
        type=Path,
        action="append",
        default=[],
        help="Path to a `rekord-ripper export-grids` JSONL (repeatable for friends' libraries)",
    )
    ap.add_argument(
        "--mir",
        nargs=3,
        action="append",
        metavar=("NAME", "AUDIO_DIR", "BEATS_DIR"),
        default=[],
        help="Add a public MIR dataset (repeatable)",
    )
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--test-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--keep-test-from",
        type=Path,
        default=None,
        help="Freeze test split (and block its artist groups from train/val) from an existing manifest",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    console = Console()
    all_records: list[TrackRecord] = []

    for rb_path in args.rekordbox:
        recs = load_rekordbox_jsonl(rb_path)
        console.print(f"Loaded {len(recs)} tracks from Rekordbox export {rb_path}")
        all_records.extend(recs)

    for name, audio_dir, beats_dir in args.mir:
        recs = load_mir_beats_dir(Path(audio_dir), Path(beats_dir), source_name=name)
        console.print(f"Loaded {len(recs)} tracks from MIR dataset '{name}'")
        all_records.extend(recs)

    if not all_records:
        raise SystemExit("No tracks loaded; pass at least one --rekordbox or --mir input.")

    deduped = deduplicate_records(all_records)
    if args.keep_test_from is not None:
        from phaseit.data.manifest import load_manifest

        prev = load_manifest(args.keep_test_from)
        prev_test_ids = {r.track_id for r in prev if r.split == "test"}
        test_groups = {r.artist_group for r in prev if r.split == "test"}
        test_recs = [r.model_copy(update={"split": "test"}) for r in deduped if r.track_id in prev_test_ids]
        # Drop any new contributor tracks sharing an artist_group with frozen test tracks (zero leakage!)
        pool = [r for r in deduped if r.track_id not in prev_test_ids and r.artist_group not in test_groups]
        pool_split = assign_splits(pool, val_frac=args.val_frac, test_frac=0.0, seed=args.seed)
        split_records = pool_split + test_recs
    else:
        split_records = assign_splits(deduped, val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed)
    save_manifest(split_records, args.out)

    by_split = Counter(r.split for r in split_records)
    n_dyn = sum(1 for r in split_records if not r.is_constant_bpm)
    n_phrase = sum(1 for r in split_records if r.has_phrase_label)
    console.print(
        f"[green]Wrote {len(split_records)} unique tracks[/green] to {args.out} "
        f"(train={by_split['train']}, val={by_split['val']}, test={by_split['test']}; "
        f"dynamic={n_dyn}, cue-anchored phrase={n_phrase})"
    )


if __name__ == "__main__":
    main()
