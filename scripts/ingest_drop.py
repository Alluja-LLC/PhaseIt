#!/usr/bin/env python3
"""Ingest a friend's `phaseit-share` drop folder into PhaseIt's manifest & feature cache.

Supports both `features_50fps` drops (unpacks `.npy` straight into `cache/features/`)
and `raw_audio` drops (reassembles any split `.partNNN` files and unpacks into `data/drops/<session>/audio/`).
"""

from __future__ import annotations

import argparse
import json
import tarfile
from collections import defaultdict
from pathlib import Path

from rich.console import Console


def _extract_archive(archive_path: Path, target_root: Path, split_parts: dict[str, list[tuple[int, bytes]]]) -> int:
    count = 0
    mode = "r:gz" if archive_path.name.endswith(".gz") else "r:"
    with tarfile.open(archive_path, mode) as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            f = tf.extractfile(member)
            if f is None:
                continue
            data = f.read()
            name = member.name.lstrip("./")
            if ".part" in Path(name).suffix:
                # Reassemble split large raw files (`audio/<key>.wav.part000`)
                base, part_tag = name.rsplit(".part", 1)
                split_parts[base].append((int(part_tag), data))
                continue
            dst = target_root / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            count += 1
    return count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("drop_dir", type=Path, help="Downloaded copyparty folder containing DONE.json, manifest.jsonl, part-*.tar*")
    ap.add_argument("--cache-dir", type=Path, default=Path("cache/features"))
    ap.add_argument("--out-jsonl", type=Path, default=None, help="Output Rekordbox-compatible JSONL for build_manifest.py")
    ap.add_argument("--audio-root", type=Path, default=Path("data/drops"))
    args = ap.parse_args()

    console = Console()
    done_path = args.drop_dir / "DONE.json"
    manifest_path = args.drop_dir / "manifest.jsonl"
    if not manifest_path.exists():
        raise SystemExit(f"Missing {manifest_path}")

    done = json.loads(done_path.read_text(encoding="utf-8")) if done_path.exists() else {}
    session_id = done.get("session_id", args.drop_dir.name)
    mode = done.get("payload_mode", "features_50fps")
    console.print(f"[cyan]Ingesting drop[/cyan] session={session_id} mode={mode}")

    parts = sorted(list(args.drop_dir.glob("part-*.tar.gz")) + list(args.drop_dir.glob("part-*.tar")))
    split_parts: dict[str, list[tuple[int, bytes]]] = defaultdict(list)

    if mode == "features_50fps":
        # Extract `features/<key>.npy` directly into `cache/features/<key>.npy`
        target_root = args.cache_dir.parent
        # Wait: ensure features/ goes directly into args.cache_dir even if named differently
        extracted = 0
        for p in parts:
            with tarfile.open(p, "r:gz") as tf:
                for m in tf.getmembers():
                    if not m.isfile():
                        continue
                    f = tf.extractfile(m)
                    if f is None:
                        continue
                    dst = args.cache_dir / Path(m.name).name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(f.read())
                    extracted += 1
        console.print(f"Unpacked [green]{extracted}[/green] 50 FPS spectrograms into {args.cache_dir}")
        audio_base = args.cache_dir
    else:
        target_root = args.audio_root / session_id
        extracted = 0
        for p in parts:
            extracted += _extract_archive(p, target_root, split_parts)
        for base_rel, chunks in split_parts.items():
            chunks.sort(key=lambda kv: kv[0])
            dst = target_root / base_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            with dst.open("wb") as out_f:
                for _, blob in chunks:
                    out_f.write(blob)
            extracted += 1
        console.print(f"Unpacked [green]{extracted}[/green] raw audio files into {target_root}")
        audio_base = target_root

    out_jsonl = args.out_jsonl or Path(f"data/drops/{session_id}.jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with manifest_path.open("r", encoding="utf-8") as fin, out_jsonl.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if mode == "features_50fps":
                rec["audio_path"] = str((args.cache_dir / Path(rec["payload_path"]).name).resolve())
            else:
                rec["audio_path"] = str((audio_base / rec["payload_path"]).resolve())
            fout.write(json.dumps(rec) + "\n")
            written += 1

    console.print(
        f"[green]Wrote {written} tracks[/green] to {out_jsonl}\n"
        f"Next: pass `--rekordbox {out_jsonl}` to `scripts/build_manifest.py`!"
    )


if __name__ == "__main__":
    main()
