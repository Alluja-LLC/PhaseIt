"""Whole-song and curriculum-crop PyTorch Dataset with online DJ-failure & SpecAugment."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from phaseit.constants import FPS
from phaseit.data.manifest import TrackRecord
from phaseit.data.synth_dj import apply_random_synth_dj
from phaseit.data.targets import build_frame_targets


def cache_key_for_track(track_id: str) -> str:
    return hashlib.sha1(track_id.encode("utf-8")).hexdigest()[:16]


def _apply_spec_augment(mel: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mild frequency masking, random spectral tilt (club EQ), and light noise."""
    out = mel.copy()
    c, f, t = out.shape

    # Random spectral tilt (simulates bass-heavy club rips vs bright masters)
    if rng.random() < 0.7:
        slope = float(rng.uniform(-0.18, 0.18))
        tilt = np.linspace(1.0 - slope, 1.0 + slope, f, dtype=np.float32)[None, :, None]
        out *= tilt

    # Global gain jitter
    if rng.random() < 0.7:
        out *= float(rng.uniform(0.88, 1.12))

    # 1-2 narrow frequency masks (preserve sub-bass kick fundamentals somewhat)
    if rng.random() < 0.5:
        for _ in range(int(rng.integers(1, 3))):
            width = int(rng.integers(4, 18))
            f0 = int(rng.integers(0, max(1, f - width)))
            out[:, f0 : f0 + width, :] *= float(rng.uniform(0.0, 0.25))

    # Light additive noise
    if rng.random() < 0.35:
        out += rng.normal(0.0, 0.03, size=out.shape).astype(np.float32)

    return np.maximum(out, 0.0)


class PhaseItDataset(Dataset):
    """Loads cached 2-channel 50 FPS log-mel tracks and constructs full-song or cropped targets."""

    def __init__(
        self,
        records: list[TrackRecord],
        cache_dir: Path,
        training: bool = True,
        synth_prob: float = 0.45,
        spec_augment: bool = True,
        crop_seconds: float | None = None,
        max_full_seconds: float = 480.0,
        fps: int = FPS,
        seed: int = 42,
        adaptive_phase_tol_ms: float = 0.0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.training = training
        self.synth_prob = synth_prob if training else 0.0
        self.spec_augment = spec_augment and training
        self.crop_seconds = crop_seconds
        self.max_full_seconds = max_full_seconds
        self.fps = fps
        self.seed = seed
        self.adaptive_phase_tol_ms = float(adaptive_phase_tol_ms) if training else 0.0

        # Filter to tracks whose feature cache exists on disk
        self.records: list[TrackRecord] = []
        self.mel_paths: list[Path] = []
        for r in records:
            p = self.cache_dir / f"{cache_key_for_track(r.track_id)}.npy"
            if p.exists():
                self.records.append(r)
                self.mel_paths.append(p)

    def set_crop_seconds(self, crop_seconds: float | None) -> None:
        """Curriculum hook: train on 90s crops for early epochs, then None (whole songs)."""
        self.crop_seconds = crop_seconds

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        mel = np.load(self.mel_paths[idx]).astype(np.float32)  # (2, F, T)
        beats_sec = np.asarray(rec.beats_sec, dtype=np.float64)
        beat_numbers = np.asarray(rec.beat_numbers, dtype=np.int32)
        cues_sec = np.asarray(rec.cues_sec, dtype=np.float64)

        rng = np.random.default_rng() if self.training else np.random.default_rng(self.seed + idx)
        explicit_anchors: list[float] = []
        explicit_elasticity: np.ndarray | float | None = None

        if self.training and self.synth_prob > 0.0:
            synth = apply_random_synth_dj(
                mel=mel,
                beats_sec=beats_sec,
                beat_numbers=beat_numbers,
                cues_sec=cues_sec,
                rng=rng,
                prob=self.synth_prob,
                fps=self.fps,
            )
            if len(synth.beats_sec) >= 8:
                mel = synth.mel
                beats_sec = synth.beats_sec
                beat_numbers = synth.beat_numbers
                cues_sec = synth.cues_sec
                explicit_anchors = synth.explicit_anchors_sec
                explicit_elasticity = synth.explicit_elasticity

        if self.spec_augment:
            mel = _apply_spec_augment(mel, rng)

        n_frames = mel.shape[2]
        targets = build_frame_targets(
            n_frames=n_frames,
            beats_sec=beats_sec,
            beat_numbers=beat_numbers,
            cues_sec=cues_sec,
            phrase_phase_offset=rec.phrase_phase_offset if not explicit_anchors else None,
            explicit_anchors_sec=explicit_anchors,
            explicit_elasticity=explicit_elasticity,
            fps=self.fps,
        )

        # Optional curriculum crop (training) or max-length cap (e.g. >8 min tracks)
        max_frames = (
            int(round(self.crop_seconds * self.fps))
            if (self.training and self.crop_seconds is not None)
            else int(round(self.max_full_seconds * self.fps))
        )
        start = 0
        end = n_frames
        if n_frames > max_frames:
            if self.training:
                start = int(rng.integers(0, n_frames - max_frames + 1))
            end = start + max_frames

        mel_slice = mel[:, :, start:end]
        sl = slice(start, end)
        # Verified tightly-aligned tracks stay locked at 0 ms to anchor the global transient
        # reference; unaudited / contributor / snapped tracks get +/- adaptive_phase_tol_ms.
        tol_ms = float(getattr(self, "adaptive_phase_tol_ms", 0.0)) if self.training else 0.0
        if (
            tol_ms > 0.0
            and rec.onset_lag_ms is not None
            and abs(rec.onset_lag_ms) <= 8.0
            and abs(rec.label_snapped_ms) < 1e-3
        ):
            tol_ms = 0.0

        return {
            "track_id": rec.track_id,
            "mel": torch.from_numpy(np.ascontiguousarray(mel_slice)),
            "phase_beat": torch.from_numpy(np.ascontiguousarray(targets.phase_beat[:, sl])),
            "phase_bar": torch.from_numpy(np.ascontiguousarray(targets.phase_bar[:, sl])),
            "phase_phrase": torch.from_numpy(np.ascontiguousarray(targets.phase_phrase[:, sl])),
            "log_tempo": torch.from_numpy(np.ascontiguousarray(targets.log_tempo[sl])),
            "anchor_target": torch.from_numpy(np.ascontiguousarray(targets.anchor_target[sl])),
            "elasticity_target": torch.from_numpy(np.ascontiguousarray(targets.elasticity_target[sl])),
            "cue_target": torch.from_numpy(np.ascontiguousarray(targets.cue_target[sl])),
            "meter_target": torch.from_numpy(np.ascontiguousarray(targets.meter_target[sl])),
            "meter_mask": torch.from_numpy(np.ascontiguousarray(targets.meter_mask[sl])),
            "valid_mask": torch.from_numpy(np.ascontiguousarray(targets.valid_mask[sl])),
            "kinematic_mask": torch.from_numpy(np.ascontiguousarray(targets.kinematic_mask[sl])),
            "beat_binary": torch.from_numpy(np.ascontiguousarray(targets.beat_binary[sl])),
            "downbeat_binary": torch.from_numpy(np.ascontiguousarray(targets.downbeat_binary[sl])),
            "has_phrase_label": torch.tensor(targets.has_phrase_label, dtype=torch.float32),
            "has_cue_label": torch.tensor(targets.has_cue_label, dtype=torch.float32),
            "phase_tol_sec": torch.tensor(tol_ms / 1000.0, dtype=torch.float32),
            "length": end - start,
        }


# Fixed length buckets (60s, 120s, 180s, 240s, 360s, 480s at 50 FPS) prevent
# Apple MPSGraph from recompiling a new Metal compute graph for every unique song length.
LENGTH_BUCKETS: tuple[int, ...] = (3000, 6000, 9000, 12000, 18000, 24000)


def _bucket_length(raw_t: int) -> int:
    for b in LENGTH_BUCKETS:
        if raw_t <= b:
            return b
    return ((raw_t + 15) // 16) * 16


class BucketBatchSampler(Sampler[list[int]]):
    """Groups whole-song tracks into same-length buckets (`batch_size=2` for <=240s,
    `1` for >240s) for ~2x faster Apple MPS whole-song epochs with minimal padding."""

    def __init__(
        self,
        records: list[TrackRecord],
        fps: int = FPS,
        max_full_seconds: float = 360.0,
        seed: int = 42,
        sample_repeats: list[int] | None = None,
    ) -> None:
        self.buckets: dict[int, list[int]] = {}
        for idx, rec in enumerate(records):
            est_frames = int(min(rec.duration_sec, max_full_seconds) * fps)
            b = _bucket_length(est_frames)
            rep = int(sample_repeats[idx]) if sample_repeats is not None else 1
            for _ in range(max(1, rep)):
                self.buckets.setdefault(b, []).append(idx)
        self.seed = seed
        self._epoch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self._epoch)
        self._epoch += 1
        batches: list[list[int]] = []
        for b_len, idxs in self.buckets.items():
            perm = list(rng.permutation(idxs))
            bs = 2 if b_len <= 12000 else 1
            for i in range(0, len(perm), bs):
                batches.append([int(x) for x in perm[i : i + bs]])
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        total = 0
        for b_len, idxs in self.buckets.items():
            bs = 2 if b_len <= 12000 else 1
            total += (len(idxs) + bs - 1) // bs
        return total


def collate_variable_tracks(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad variable-length full songs in a batch to a fixed MPS-friendly bucket length."""
    b_size = len(batch)
    raw_max_t = max(item["length"] for item in batch)
    pad_t = _bucket_length(raw_max_t)
    c, f = batch[0]["mel"].shape[:2]

    mel = torch.zeros((b_size, c, f, pad_t), dtype=torch.float32)
    phase_beat = torch.zeros((b_size, 2, pad_t), dtype=torch.float32)
    phase_bar = torch.zeros((b_size, 2, pad_t), dtype=torch.float32)
    phase_phrase = torch.zeros((b_size, 2, pad_t), dtype=torch.float32)
    log_tempo = torch.zeros((b_size, pad_t), dtype=torch.float32)
    anchor_target = torch.zeros((b_size, pad_t), dtype=torch.float32)
    elasticity_target = torch.zeros((b_size, pad_t), dtype=torch.float32)
    cue_target = torch.zeros((b_size, pad_t), dtype=torch.float32)
    meter_target = torch.full((b_size, pad_t), 2, dtype=torch.long)
    meter_mask = torch.zeros((b_size, pad_t), dtype=torch.float32)
    valid_mask = torch.zeros((b_size, pad_t), dtype=torch.float32)
    kinematic_mask = torch.zeros((b_size, pad_t), dtype=torch.float32)
    beat_binary = torch.zeros((b_size, pad_t), dtype=torch.float32)
    downbeat_binary = torch.zeros((b_size, pad_t), dtype=torch.float32)
    pad_mask = torch.zeros((b_size, pad_t), dtype=torch.bool)
    lengths = torch.zeros(b_size, dtype=torch.long)

    for i, item in enumerate(batch):
        t = item["length"]
        mel[i, :, :, :t] = item["mel"]
        phase_beat[i, :, :t] = item["phase_beat"]
        phase_bar[i, :, :t] = item["phase_bar"]
        phase_phrase[i, :, :t] = item["phase_phrase"]
        log_tempo[i, :t] = item["log_tempo"]
        anchor_target[i, :t] = item["anchor_target"]
        elasticity_target[i, :t] = item["elasticity_target"]
        cue_target[i, :t] = item["cue_target"]
        if "meter_target" in item:
            meter_target[i, :t] = item["meter_target"]
            meter_mask[i, :t] = item["meter_mask"]
        valid_mask[i, :t] = item["valid_mask"]
        kinematic_mask[i, :t] = item["kinematic_mask"]
        beat_binary[i, :t] = item["beat_binary"]
        downbeat_binary[i, :t] = item["downbeat_binary"]
        pad_mask[i, :t] = True
        lengths[i] = t

    return {
        "track_ids": [item["track_id"] for item in batch],
        "mel": mel,
        "phase_beat": phase_beat,
        "phase_bar": phase_bar,
        "phase_phrase": phase_phrase,
        "log_tempo": log_tempo,
        "anchor_target": anchor_target,
        "elasticity_target": elasticity_target,
        "cue_target": cue_target,
        "meter_target": meter_target,
        "meter_mask": meter_mask,
        "valid_mask": valid_mask,
        "kinematic_mask": kinematic_mask,
        "beat_binary": beat_binary,
        "downbeat_binary": downbeat_binary,
        "has_phrase_label": torch.stack([item["has_phrase_label"] for item in batch]),
        "has_cue_label": torch.stack([item["has_cue_label"] for item in batch]),
        "phase_tol_sec": torch.stack(
            [item.get("phase_tol_sec", torch.tensor(0.0, dtype=torch.float32)) for item in batch]
        ),
        "pad_mask": pad_mask,
        "lengths": lengths,
    }
