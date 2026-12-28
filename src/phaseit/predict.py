"""Whole-song inference & Rekordbox PQTZ-compatible JSON grid prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from phaseit.constants import FPS
from phaseit.data.features import decode_audio, extract_multires_mel
from phaseit.decode.pll_grid import DecodedGrid, decode_bce_peaks, decode_phaseit_grid
from phaseit.model.phaseit import PhaseItConfig, PhaseItModel
from phaseit.train import select_device


def load_checkpoint(ckpt_path: Path, device: torch.device) -> PhaseItModel:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = PhaseItConfig(**ckpt["model_cfg"])
    model = PhaseItModel(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict_from_mel(
    model: PhaseItModel,
    mel: np.ndarray,
    device: torch.device,
    mode: Literal["auto", "constant", "elastic"] = "auto",
    fps: int = FPS,
) -> DecodedGrid:
    """Run whole-song inference on a `(2, 128, T)` log-mel tensor and decode its grid."""
    x = torch.from_numpy(mel.astype(np.float32)).unsqueeze(0).to(device)
    preds = model(x)
    if model.cfg.head_mode == "phaseit":
        beat_prob = torch.sigmoid(preds["beat_logit"][0]).cpu().numpy() if "beat_logit" in preds else None
        db_prob = torch.sigmoid(preds["downbeat_logit"][0]).cpu().numpy() if "downbeat_logit" in preds else None
        meter_prob = (
            torch.softmax(preds["meter_logit"][0], dim=0).cpu().numpy()
            if "meter_logit" in preds
            else None
        )
        return decode_phaseit_grid(
            phase_beat=preds["phase_beat"][0].cpu().numpy(),
            phase_bar=preds["phase_bar"][0].cpu().numpy(),
            phase_phrase=preds["phase_phrase"][0].cpu().numpy(),
            log_tempo=preds["log_tempo"][0].cpu().numpy(),
            anchor_prob=torch.sigmoid(preds["anchor_logit"][0]).cpu().numpy(),
            elasticity=torch.sigmoid(preds["elasticity_logit"][0]).cpu().numpy(),
            beat_prob=beat_prob,
            downbeat_prob=db_prob,
            meter_prob=meter_prob,
            fps=fps,
            mode=mode,
        )
    return decode_bce_peaks(
        beat_prob=torch.sigmoid(preds["beat_logit"][0]).cpu().numpy(),
        downbeat_prob=torch.sigmoid(preds["downbeat_logit"][0]).cpu().numpy(),
        fps=fps,
    )


def predict_audio(
    audio_path: Path,
    checkpoint: Path,
    mode: Literal["auto", "constant", "elastic"] = "auto",
    backend: str = "ffmpeg",
    device_str: str | None = None,
) -> DecodedGrid:
    device = select_device(device_str)
    model = load_checkpoint(checkpoint, device)
    audio = decode_audio(audio_path, backend=backend)
    mel = extract_multires_mel(audio)
    return predict_from_mel(model, mel, device=device, mode=mode)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("audio", type=Path, help="Input audio file (FLAC/WAV/AIFF/MP3/M4A)")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--mode", choices=["auto", "constant", "elastic"], default="auto")
    ap.add_argument("--backend", choices=["ffmpeg", "coreaudio"], default="ffmpeg")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    grid = predict_audio(
        audio_path=args.audio,
        checkpoint=args.checkpoint,
        mode=args.mode,
        backend=args.backend,
        device_str=args.device,
    )
    payload = {
        "audio": str(args.audio),
        "regime": grid.regime,
        "dominant_meter": grid.dominant_meter,
        "median_bpm": round(grid.median_bpm, 3),
        "anchors_sec": grid.anchors_sec,
        "phrase_offset_beats": grid.phrase_offset_beats,
        "beats": [
            {
                "beat_number": b.beat_number,
                "tempo_x100": b.tempo_x100,
                "time_ms": b.time_ms,
            }
            for b in grid.beats
        ],
    }
    text = json.dumps(payload, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
