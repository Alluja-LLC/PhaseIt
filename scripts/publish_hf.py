#!/usr/bin/env python3
"""Export a PhaseIt checkpoint to safetensors + verified dynamic-length ONNX + Model Card and publish to HuggingFace."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from phaseit.constants import (
    FMAX_HZ,
    FMIN_HZ,
    FPS,
    HOP_LENGTH,
    MAX_BPM,
    METER_CLASSES,
    MIN_BPM,
    N_FFT_HARM,
    N_FFT_PERC,
    N_MELS,
    SAMPLE_RATE,
    TARGET_RMS_DB,
)
from phaseit.model.phaseit import PhaseItConfig, PhaseItModel


class PhaseItONNXWrapper(nn.Module):
    """Tuple-returning wrapper around PhaseItModel for clean dynamic-axis ONNX export."""

    def __init__(self, model: PhaseItModel) -> None:
        super().__init__()
        self.model = model
        self.use_meter_head = model.cfg.use_meter_head

    def forward(self, mel: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = self.model(mel, pad_mask=None)
        tensors = [
            out["phase_beat"],
            out["phase_bar"],
            out["phase_phrase"],
            out["log_tempo"],
            out["anchor_logit"],
            out["elasticity_logit"],
            out["cue_logit"],
            out["beat_logit"],
            out["downbeat_logit"],
        ]
        if self.use_meter_head:
            tensors.append(out["meter_logit"])
        return tuple(tensors)


def export_onnx_and_verify(model: PhaseItModel, onnx_path: Path) -> dict[str, float]:
    import onnxruntime as ort

    model_cpu = model.to("cpu").eval()
    wrapper = PhaseItONNXWrapper(model_cpu).eval()

    output_names = [
        "phase_beat",
        "phase_bar",
        "phase_phrase",
        "log_tempo",
        "anchor_logit",
        "elasticity_logit",
        "cue_logit",
        "beat_logit",
        "downbeat_logit",
    ]
    if model_cpu.cfg.use_meter_head:
        output_names.append("meter_logit")

    dynamic_axes: dict[str, dict[int, str]] = {"mel": {0: "batch", 3: "frames"}}
    for name in output_names:
        if name in ("phase_beat", "phase_bar", "phase_phrase", "meter_logit"):
            dynamic_axes[name] = {0: "batch", 2: "frames"}
        else:
            dynamic_axes[name] = {0: "batch", 1: "frames"}

    dummy = torch.randn((1, model_cpu.cfg.in_channels, model_cpu.cfg.n_mels, 512), dtype=torch.float32)

    # Use legacy TorchScript exporter (dynamo=False) for clean single-file dynamic-length ONNX
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(onnx_path),
        input_names=["mel"],
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Verify numerical parity across multiple lengths (both non-multiples and multiples of 16!)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    max_diffs: dict[str, float] = {}
    for t_len in (507, 512, 1600):
        x = torch.randn((1, model_cpu.cfg.in_channels, model_cpu.cfg.n_mels, t_len), dtype=torch.float32)
        with torch.no_grad():
            pt_outs = wrapper(x)
        ort_outs = sess.run(output_names, {"mel": x.numpy()})
        for name, pt_t, ort_a in zip(output_names, pt_outs, ort_outs):
            diff = float(np.max(np.abs(pt_t.numpy() - ort_a)))
            max_diffs[name] = max(max_diffs.get(name, 0.0), diff)
            if diff > 5e-3:
                raise RuntimeError(f"ONNX parity mismatch on {name} (T={t_len}): max_abs_diff={diff:.6f}")
    return max_diffs


def build_config_json(cfg: PhaseItConfig, version: str, repo_id: str, extra: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "PhaseIt",
        "version": version,
        "repo_id": repo_id,
        "license": "apache-2.0",
        "architecture": "PhaseItModel",
        "model": cfg.__dict__,
        "audio": {
            "sample_rate": SAMPLE_RATE,
            "fps": FPS,
            "hop_length": HOP_LENGTH,
            "n_mels": N_MELS,
            "n_fft_harm": N_FFT_HARM,
            "n_fft_perc": N_FFT_PERC,
            "fmin_hz": FMIN_HZ,
            "fmax_hz": FMAX_HZ,
            "target_rms_db": TARGET_RMS_DB,
            "log_compression": "log1p(1000 * mel)",
            "channels": ["harmonic_mel_2048", "percussive_mel_256"],
        },
        "decoder": {
            "min_bpm": MIN_BPM,
            "max_bpm": MAX_BPM,
            "meter_classes": list(METER_CLASSES) + ["other"],
        },
        **extra,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--release-dir", type=Path, default=Path("release/v1.0.0"))
    ap.add_argument("--repo-id", type=str, default="alluja/PhaseIt")
    ap.add_argument("--version", type=str, default="1.0.0")
    ap.add_argument("--readme", type=Path, default=None, help="Optional pre-written README.md model card to copy")
    ap.add_argument("--license-file", type=Path, default=None, help="Optional LICENSE file to copy")
    ap.add_argument("--push", action="store_true", help="Create/update HuggingFace repo and push release files + tag")
    args = ap.parse_args()

    from safetensors.torch import load_file, save_file

    rel_dir = args.release_dir
    rel_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = PhaseItConfig(**ckpt["model_cfg"])
    model = PhaseItModel(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {args.checkpoint} ({n_params / 1e6:.2f}M params, epoch={ckpt.get('epoch')})")

    # 1. Save & verify model.safetensors
    st_path = rel_dir / "model.safetensors"
    sd_clean = {k: v.detach().cpu().contiguous().float() for k, v in model.state_dict().items()}
    save_file(sd_clean, str(st_path), metadata={"version": args.version, "architecture": "PhaseItModel"})
    reloaded = load_file(str(st_path))
    assert len(reloaded) == len(sd_clean)
    for k in sd_clean:
        assert torch.equal(sd_clean[k], reloaded[k]), f"safetensors mismatch on {k}"
    print(f"Verified {st_path} ({st_path.stat().st_size / 1e6:.2f} MB)")

    # 2. Export & verify phaseit.onnx
    onnx_path = rel_dir / "phaseit.onnx"
    diffs = export_onnx_and_verify(model, onnx_path)
    worst = max(diffs.values())
    print(f"Verified {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB) | max_abs_diff={worst:.2e}")

    # 3. Write config.json
    cfg_payload = build_config_json(
        cfg,
        version=args.version,
        repo_id=args.repo_id,
        extra={
            "num_parameters": n_params,
            "onnx_max_abs_diff": round(worst, 7),
        },
    )
    (rel_dir / "config.json").write_text(json.dumps(cfg_payload, indent=2) + "\n", encoding="utf-8")

    if args.readme is not None and args.readme.exists():
        (rel_dir / "README.md").write_text(args.readme.read_text(encoding="utf-8"), encoding="utf-8")
    if args.license_file is not None and args.license_file.exists():
        (rel_dir / "LICENSE").write_text(args.license_file.read_text(encoding="utf-8"), encoding="utf-8")

    if args.push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.repo_id, repo_type="model", private=False, exist_ok=True)
        commit = api.upload_folder(
            repo_id=args.repo_id,
            folder_path=str(rel_dir),
            repo_type="model",
            commit_message=f"Release PhaseIt v{args.version}",
        )
        tag = f"v{args.version}"
        try:
            api.create_tag(repo_id=args.repo_id, tag=tag, repo_type="model", tag_message=f"PhaseIt {tag}")
        except Exception as exc:
            print(f"Note: tag {tag} already exists or skipped: {exc}")
        print(f"Published https://huggingface.co/{args.repo_id} (tag {tag}, commit {commit.oid})")


if __name__ == "__main__":
    main()
