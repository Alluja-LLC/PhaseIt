"""Tests for continuous phase targets, harmonic/kinematic physics invariants, and manifest logic."""

from __future__ import annotations

import numpy as np
import torch

from phaseit.constants import FPS
from phaseit.data.manifest import TrackRecord, assign_splits, infer_cue_phrase_offset
from phaseit.data.targets import build_frame_targets
from phaseit.model.losses import PhaseItLoss, ShiftTolerantBCELoss


def test_continuous_phase_obeys_exact_harmonic_and_kinematic_physics() -> None:
    # 128.00 BPM -> IBI = 0.46875 s; 60 seconds -> 3000 frames
    bpm = 128.0
    ibi = 60.0 / bpm
    beats = np.arange(0.25, 59.5, ibi)
    beat_nums = [(i % 4) + 1 for i in range(len(beats))]
    cues = [beats[0], beats[16], beats[48]]  # All aligned on 4-bar phrase boundaries

    phrase_off = infer_cue_phrase_offset(beats.tolist(), beat_nums, cues)
    assert phrase_off == 0

    targets = build_frame_targets(
        n_frames=60 * FPS,
        beats_sec=beats,
        beat_numbers=beat_nums,
        cues_sec=cues,
        phrase_phase_offset=phrase_off,
        fps=FPS,
    )

    # Verify exact complex harmonic identity: z_1 == (z_4)^4 and z_4 == (z_16)^4
    z1 = targets.phase_beat[0] + 1j * targets.phase_beat[1]
    z4 = targets.phase_bar[0] + 1j * targets.phase_bar[1]
    z16 = targets.phase_phrase[0] + 1j * targets.phase_phrase[1]
    assert np.max(np.abs(z1 - z4**4)) < 1e-5
    assert np.max(np.abs(z4 - z16**4)) < 1e-5

    # Feed exact ground-truth targets as "perfect predictions" into PhaseItLoss
    batch = {
        "phase_beat": torch.from_numpy(targets.phase_beat).unsqueeze(0),
        "phase_bar": torch.from_numpy(targets.phase_bar).unsqueeze(0),
        "phase_phrase": torch.from_numpy(targets.phase_phrase).unsqueeze(0),
        "log_tempo": torch.from_numpy(targets.log_tempo).unsqueeze(0),
        "anchor_target": torch.from_numpy(targets.anchor_target).unsqueeze(0),
        "elasticity_target": torch.from_numpy(targets.elasticity_target).unsqueeze(0),
        "cue_target": torch.from_numpy(targets.cue_target).unsqueeze(0),
        "valid_mask": torch.from_numpy(targets.valid_mask).unsqueeze(0),
        "kinematic_mask": torch.from_numpy(targets.kinematic_mask).unsqueeze(0),
        "has_phrase_label": torch.tensor([1.0]),
        "has_cue_label": torch.tensor([1.0]),
    }
    perfect_preds = {
        "phase_beat": batch["phase_beat"],
        "phase_bar": batch["phase_bar"],
        "phase_phrase": batch["phase_phrase"],
        "log_tempo": batch["log_tempo"],
        "anchor_logit": torch.where(batch["anchor_target"] > 0.5, 10.0, -10.0),
        "elasticity_logit": torch.full_like(batch["elasticity_target"], -10.0),
        "cue_logit": torch.where(batch["cue_target"] > 0.5, 10.0, -10.0),
    }
    loss, m = PhaseItLoss()(perfect_preds, batch)
    assert m["l_p1"] < 1e-7
    assert m["l_p4"] < 1e-7
    assert m["l_harm"] < 1e-7
    assert m["l_kin"] < 1e-6
    assert float(loss) < 0.05


def test_shift_tolerant_bce_rewards_one_frame_shifted_peak() -> None:
    t = 200
    targets_b = torch.zeros((1, t))
    targets_b[0, [25, 50, 75, 100]] = 1.0
    targets_db = torch.zeros((1, t))
    targets_db[0, [25, 100]] = 1.0
    valid = torch.ones((1, t))

    # Predict peak shifted by +1 frame (20 ms) — shift-tolerant BCE should score low loss!
    shifted_logits = torch.full((1, t), -6.0)
    shifted_logits[0, [26, 51, 76, 101]] = 6.0
    shifted_db = torch.full((1, t), -6.0)
    shifted_db[0, [26, 101]] = 6.0

    # Compare against completely missed predictions
    missed_logits = torch.full((1, t), -6.0)

    crit = ShiftTolerantBCELoss(tolerance_frames=2)
    batch = {"beat_binary": targets_b, "downbeat_binary": targets_db, "valid_mask": valid}
    l_shift, _ = crit({"beat_logit": shifted_logits, "downbeat_logit": shifted_db}, batch)
    l_miss, _ = crit({"beat_logit": missed_logits, "downbeat_logit": missed_logits}, batch)
    assert float(l_shift) < 0.05
    assert float(l_miss) > 2.0


def test_artist_grouped_splits_prevent_leakage() -> None:
    recs = []
    for i in range(20):
        artist = f"Artist {i // 2}"  # 2 tracks per artist
        recs.append(
            TrackRecord(
                track_id=f"rb:{i}",
                source="rb",
                title=f"Track {i}",
                artist=artist,
                artist_group=artist.lower(),
                audio_path=f"/tmp/track_{i}.flac",
                duration_sec=180.0,
                is_constant_bpm=(i % 4 != 0),
                beats_sec=[0.5 * k for k in range(1, 300)],
                beat_numbers=[(k % 4) + 1 for k in range(299)],
            )
        )
    split_recs = assign_splits(recs, val_frac=0.2, test_frac=0.2, seed=42)
    by_artist: dict[str, set[str]] = {}
    for r in split_recs:
        by_artist.setdefault(r.artist_group, set()).add(r.split)
    assert all(len(s) == 1 for s in by_artist.values())
