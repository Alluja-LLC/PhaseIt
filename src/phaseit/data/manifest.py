"""Unified dataset manifest combining Rekordbox exports and public MIR datasets."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
from pydantic import BaseModel, Field


class TrackRecord(BaseModel):
    track_id: str
    source: str
    split: Literal["train", "val", "test"] = "train"
    title: str = ""
    artist: str = ""
    artist_group: str = ""
    genre: str = ""
    audio_path: str
    codec: str = "unknown"
    duration_sec: float
    is_constant_bpm: bool = True
    median_bpm: float = 120.0
    beats_sec: list[float]
    beat_numbers: list[int]
    downbeats_sec: list[float] = Field(default_factory=list)
    cues_sec: list[float] = Field(default_factory=list)
    phrase_phase_offset: int | None = None
    has_phrase_label: bool = False
    onset_lag_ms: float | None = None
    label_snapped_ms: float = 0.0


_PAREN_RE = re.compile(r"[\(\[\{][^\)\]\}]*[\)\]\}]")
_WS_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9 ]+")


def normalize_text(s: str) -> str:
    s = _PAREN_RE.sub(" ", s.lower())
    s = _NON_ALNUM_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def derive_artist_group(artist: str, title: str, track_id: str) -> str:
    """Group key preventing remixes/edits of the same artist/track from leaking across splits."""
    primary = re.split(r"\s*(?:,|&|feat\.?|ft\.?|x|vs\.?)\s*", artist.lower())[0]
    norm_artist = normalize_text(primary)
    if norm_artist:
        return norm_artist
    norm_title = normalize_text(title)
    return norm_title if norm_title else track_id


def infer_cue_phrase_offset(
    beats_sec: list[float],
    beat_numbers: list[int],
    cues_sec: list[float],
    tol_sec: float = 0.045,
    phrase_beats: int = 16,
) -> int | None:
    """Infer 4-bar (16-beat) phrase alignment from Rekordbox hot/memory cues.

    DJs overwhelmingly place hot/memory cues on bar 1 of a 4-bar or 8-bar phrase.
    If at least 2 cues snap within `tol_sec` of downbeats (`beat_number == 1`) and
    at least 65% agree on the same `(unwrapped_beat_index % 16)`, we accept that
    offset as a high-confidence phrase-phase label.
    """
    if len(beats_sec) < 32 or len(cues_sec) < 2:
        return None
    beats = np.asarray(beats_sec, dtype=np.float64)
    nums = np.asarray(beat_numbers, dtype=np.int32)

    # Align beat index so index % 4 == 0 on beat_number == 1
    first_db = int(np.argmax(nums == 1)) if np.any(nums == 1) else 0
    base_offset = (-first_db) % 4

    votes: list[int] = []
    for c in cues_sec:
        idx = int(np.argmin(np.abs(beats - c)))
        if abs(beats[idx] - c) <= tol_sec and nums[idx] == 1:
            aligned_k = idx + base_offset
            votes.append(int(aligned_k % phrase_beats))

    if len(votes) < 2:
        return None
    mode, count = Counter(votes).most_common(1)[0]
    if count / len(votes) >= 0.65:
        return int(mode)
    return None


def _validate_beats(beats_sec: list[float], duration_sec: float) -> bool:
    if len(beats_sec) < 16 or duration_sec < 10.0:
        return False
    arr = np.asarray(beats_sec, dtype=np.float64)
    diffs = np.diff(arr)
    if np.any(diffs <= 0.0):
        return False
    # Reject grids whose median IBI is outside [200ms, 2000ms] (30..300 BPM)
    med_ibi = float(np.median(diffs))
    if not (0.20 <= med_ibi <= 2.0):
        return False
    # Ensure grid spans at least 50% of the audio file
    span = float(arr[-1] - arr[0])
    if span < 0.50 * duration_sec:
        return False
    return True


def load_rekordbox_jsonl(path: Path) -> list[TrackRecord]:
    """Load tracks exported by `rekord-ripper export-grids`."""
    records: list[TrackRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            beats_raw = raw.get("beats") or []
            if len(beats_raw) < 16:
                continue
            beats_sec = [b["time_ms"] / 1000.0 for b in beats_raw]
            beat_numbers = [int(b["beat_number"]) for b in beats_raw]
            duration = float(raw.get("length_secs") or (beats_sec[-1] + 1.0))
            if not _validate_beats(beats_sec, duration):
                continue

            cues_sec = sorted(
                {float(c["ms"]) / 1000.0 for c in (raw.get("cues") or []) if c.get("ms") is not None}
            )
            phrase_off = infer_cue_phrase_offset(beats_sec, beat_numbers, cues_sec)
            stats = raw.get("grid_stats") or {}
            title = raw.get("title") or ""
            artist = raw.get("artist") or ""
            source = raw.get("source") or "rekordbox"
            tid = f"{source}:{raw['track_id']}"
            codec = (raw.get("file_type_name") or Path(raw["audio_path"]).suffix.lstrip(".")).lower()

            records.append(
                TrackRecord(
                    track_id=tid,
                    source=source,
                    title=title,
                    artist=artist,
                    artist_group=derive_artist_group(artist, title, tid),
                    genre=raw.get("genre") or "",
                    audio_path=raw["audio_path"],
                    codec=codec,
                    duration_sec=duration,
                    is_constant_bpm=bool(stats.get("is_constant_bpm", True)),
                    median_bpm=float(stats.get("median_bpm") or (60.0 / np.median(np.diff(beats_sec)))),
                    beats_sec=beats_sec,
                    beat_numbers=beat_numbers,
                    downbeats_sec=[t for t, n in zip(beats_sec, beat_numbers) if n == 1],
                    cues_sec=cues_sec,
                    phrase_phase_offset=phrase_off,
                    has_phrase_label=phrase_off is not None,
                )
            )
    return records


def load_mir_beats_dir(
    audio_dir: Path,
    beats_dir: Path,
    source_name: str,
    audio_exts: tuple[str, ...] = (".wav", ".flac", ".mp3", ".m4a", ".aiff", ".ogg"),
) -> list[TrackRecord]:
    """Load a public MIR dataset with paired audio and `.beats`/`.txt` annotations.

    Each annotation line should be `<time_sec> <beat_number>` (tab or space separated).
    """
    import soundfile as sf

    audio_by_stem: dict[str, Path] = {}
    for p in audio_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in audio_exts:
            audio_by_stem[p.stem] = p

    records: list[TrackRecord] = []
    for ann in sorted(beats_dir.rglob("*")):
        if not ann.is_file() or ann.suffix.lower() not in (".beats", ".txt"):
            continue
        audio = audio_by_stem.get(ann.stem)
        if audio is None:
            continue

        beats_sec: list[float] = []
        beat_numbers: list[int] = []
        for line in ann.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            try:
                t = float(parts[0])
                bn = int(float(parts[1])) if len(parts) >= 2 else 1
            except ValueError:
                continue
            if beats_sec and t <= beats_sec[-1]:
                continue
            beats_sec.append(t)
            beat_numbers.append(max(1, bn))

        try:
            info = sf.info(str(audio))
            duration = float(info.duration)
        except Exception:
            duration = beats_sec[-1] + 1.0 if beats_sec else 0.0

        if not _validate_beats(beats_sec, duration):
            continue

        diffs = np.diff(np.asarray(beats_sec, dtype=np.float64))
        ibis_bpm = 60.0 / diffs
        is_const = bool(np.std(ibis_bpm) < 0.35)
        tid = f"{source_name}:{ann.stem}"

        records.append(
            TrackRecord(
                track_id=tid,
                source=source_name,
                title=ann.stem,
                artist="",
                artist_group=derive_artist_group("", ann.stem, tid),
                audio_path=str(audio.resolve()),
                codec=audio.suffix.lstrip(".").lower(),
                duration_sec=duration,
                is_constant_bpm=is_const,
                median_bpm=float(np.median(ibis_bpm)),
                beats_sec=beats_sec,
                beat_numbers=beat_numbers,
                downbeats_sec=[t for t, n in zip(beats_sec, beat_numbers) if n == 1],
            )
        )
    return records


def deduplicate_records(records: Iterable[TrackRecord]) -> list[TrackRecord]:
    """Deduplicate merged libraries by audio path or normalized (artist, title, duration)."""
    seen_paths: set[str] = set()
    seen_meta: set[tuple[str, str, int]] = set()
    out: list[TrackRecord] = []
    for r in records:
        if r.audio_path in seen_paths:
            continue
        nt = normalize_text(r.title)
        na = normalize_text(r.artist)
        meta_key = (na, nt, int(round(r.duration_sec / 2.0)))
        if nt and na and meta_key in seen_meta:
            continue
        seen_paths.add(r.audio_path)
        if nt and na:
            seen_meta.add(meta_key)
        out.append(r)
    return out


def assign_splits(
    records: list[TrackRecord],
    val_frac: float = 0.10,
    test_frac: float = 0.10,
    seed: int = 42,
) -> list[TrackRecord]:
    """Assign leak-free artist-grouped splits, roughly stratified across dynamic vs constant."""
    rng = np.random.default_rng(seed)
    by_group: dict[str, list[TrackRecord]] = defaultdict(list)
    for r in records:
        by_group[r.artist_group].append(r)

    # Sort groups by whether they contain dynamic tracks so dynamic tracks distribute evenly
    dyn_groups = [g for g, rs in by_group.items() if any(not r.is_constant_bpm for r in rs)]
    const_groups = [g for g, rs in by_group.items() if all(r.is_constant_bpm for r in rs)]
    rng.shuffle(dyn_groups)
    rng.shuffle(const_groups)

    def _partition(groups: list[str]) -> dict[str, Literal["train", "val", "test"]]:
        total = sum(len(by_group[g]) for g in groups)
        n_test = int(round(total * test_frac))
        n_val = int(round(total * val_frac))
        mapping: dict[str, Literal["train", "val", "test"]] = {}
        c_test = c_val = 0
        for g in groups:
            sz = len(by_group[g])
            if c_test < n_test:
                mapping[g] = "test"
                c_test += sz
            elif c_val < n_val:
                mapping[g] = "val"
                c_val += sz
            else:
                mapping[g] = "train"
        return mapping

    split_map = {**_partition(dyn_groups), **_partition(const_groups)}
    return [r.model_copy(update={"split": split_map[r.artist_group]}) for r in records]


def save_manifest(records: Iterable[TrackRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")


def load_manifest(path: Path, split: str | None = None) -> list[TrackRecord]:
    out: list[TrackRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = TrackRecord.model_validate_json(line)
            if split is None or r.split == split:
                out.append(r)
    return out
