"""Training loop for PhaseIt (and controlled Whole-Song BCE Ablation) on MPS / CUDA / CPU."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from rich.console import Console
from torch.utils.data import DataLoader

from phaseit.constants import FPS
from phaseit.data.dataset import BucketBatchSampler, PhaseItDataset, collate_variable_tracks
from phaseit.data.manifest import TrackRecord, load_manifest
from phaseit.decode.pll_grid import decode_bce_peaks, decode_phaseit_grid
from phaseit.eval.metrics import TrackMetrics, aggregate_metrics, evaluate_track
from phaseit.model.losses import PhaseItLoss, PhaseItLossWeights, ShiftTolerantBCELoss
from phaseit.model.phaseit import PhaseItConfig, PhaseItModel


def select_device(pref: str | None = None) -> torch.device:
    if pref:
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)


@torch.no_grad()
def evaluate_split(
    model: PhaseItModel,
    criterion: torch.nn.Module,
    loader: DataLoader,
    records_by_id: dict[str, TrackRecord],
    device: torch.device,
    fps: int = FPS,
) -> dict[str, float]:
    model.eval()
    loss_accum: dict[str, list[float]] = {}
    track_metrics: list[TrackMetrics] = []

    for batch in loader:
        mel = batch["mel"].to(device)
        pad_mask = batch["pad_mask"].to(device)
        batch_dev = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
        }
        use_amp = device.type == "cuda"
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            preds = model(mel, pad_mask=pad_mask)
        preds = {k: v.float() for k, v in preds.items()}
        _, loss_dict = criterion(preds, batch_dev)
        for k, v in loss_dict.items():
            loss_accum.setdefault(k, []).append(v)

        lengths = batch["lengths"].tolist()
        for i, tid in enumerate(batch["track_ids"]):
            t = int(lengths[i])
            rec = records_by_id[tid]
            if model.cfg.head_mode == "phaseit":
                beat_prob = torch.sigmoid(preds["beat_logit"][i, :t]).cpu().numpy() if "beat_logit" in preds else None
                db_prob = (
                    torch.sigmoid(preds["downbeat_logit"][i, :t]).cpu().numpy()
                    if "downbeat_logit" in preds
                    else None
                )
                meter_prob = (
                    torch.softmax(preds["meter_logit"][i, :, :t], dim=0).cpu().numpy()
                    if "meter_logit" in preds
                    else None
                )
                grid = decode_phaseit_grid(
                    phase_beat=preds["phase_beat"][i, :, :t].cpu().numpy(),
                    phase_bar=preds["phase_bar"][i, :, :t].cpu().numpy(),
                    phase_phrase=preds["phase_phrase"][i, :, :t].cpu().numpy(),
                    log_tempo=preds["log_tempo"][i, :t].cpu().numpy(),
                    anchor_prob=torch.sigmoid(preds["anchor_logit"][i, :t]).cpu().numpy(),
                    elasticity=torch.sigmoid(preds["elasticity_logit"][i, :t]).cpu().numpy(),
                    beat_prob=beat_prob,
                    downbeat_prob=db_prob,
                    meter_prob=meter_prob,
                    fps=fps,
                )
            else:
                grid = decode_bce_peaks(
                    beat_prob=torch.sigmoid(preds["beat_logit"][i, :t]).cpu().numpy(),
                    downbeat_prob=torch.sigmoid(preds["downbeat_logit"][i, :t]).cpu().numpy(),
                    fps=fps,
                )

            est_beats = [b.time_sec for b in grid.beats]
            est_dbs = [b.time_sec for b in grid.beats if b.beat_number == 1]
            est_bpms = [b.tempo_x100 / 100.0 for b in grid.beats]
            max_sec = t / float(fps)
            ref_beats = [x for x in rec.beats_sec if x <= max_sec]
            ref_dbs = [x for x in rec.downbeats_sec if x <= max_sec]
            track_metrics.append(evaluate_track(ref_beats, ref_dbs, est_beats, est_dbs, est_bpms))

    summary = {f"val_{k}": float(np.mean(vs)) for k, vs in loss_accum.items()}
    agg = aggregate_metrics(track_metrics)
    for k, v in agg.items():
        summary[f"val_{k}"] = v
    return summary


def build_criterion(cfg: dict[str, Any], head_mode: str) -> torch.nn.Module:
    loss_cfg = cfg.get("loss", {})
    if head_mode == "phaseit":
        return PhaseItLoss(PhaseItLossWeights(**loss_cfg))
    return ShiftTolerantBCELoss(**loss_cfg)


def _has_interior_odd_meter(beat_numbers: list[int]) -> bool:
    dbs = [i for i, n in enumerate(beat_numbers) if n == 1]
    if len(dbs) < 2:
        return False
    return any((dbs[j + 1] - dbs[j]) != 4 for j in range(len(dbs) - 1))


def _build_sample_repeats(records: list[TrackRecord], data_cfg: dict[str, Any]) -> list[int] | None:
    br_rep = int(data_cfg.get("ballroom_repeat", 1))
    odd_rep = int(data_cfg.get("odd_meter_repeat", 1))
    dyn_rep = int(data_cfg.get("dynamic_dj_repeat", 1))
    if br_rep <= 1 and odd_rep <= 1 and dyn_rep <= 1:
        return None
    reps: list[int] = []
    for r in records:
        rep = 1
        if r.source == "ballroom":
            rep = max(rep, br_rep)
        if _has_interior_odd_meter(r.beat_numbers):
            rep = max(rep, odd_rep)
        if r.source.startswith("rekordbox") and not r.is_constant_bpm:
            rep = max(rep, dyn_rep)
        reps.append(rep)
    return reps


def train_from_config(
    cfg: dict[str, Any],
    device_override: str | None = None,
    resume_path: Path | None = None,
    init_weights_path: Path | None = None,
) -> Path:
    console = Console()
    seed_everything(int(cfg.get("seed", 42)))
    device = select_device(device_override)
    console.print(f"[bold cyan]PhaseIt Training[/bold cyan] exp={cfg['experiment']} device={device}")

    manifest_path = Path(cfg["manifest"])
    cache_dir = Path(cfg["cache_dir"])
    run_dir = Path(cfg.get("runs_dir", "runs")) / cfg["experiment"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    train_recs = load_manifest(manifest_path, split="train")
    val_recs = load_manifest(manifest_path, split="val")
    if not val_recs:
        val_recs = train_recs[: max(1, min(10, len(train_recs)))]
    recs_by_id = {r.track_id: r for r in (train_recs + val_recs)}

    data_cfg = cfg.get("data", {})
    fps = int(data_cfg.get("fps", FPS))
    crop_epochs = int(data_cfg.get("crop_curriculum_epochs", 15))
    crop_seconds = float(data_cfg.get("crop_seconds", 90.0))
    max_full_seconds = float(data_cfg.get("max_full_seconds", 480.0))

    train_ds = PhaseItDataset(
        train_recs,
        cache_dir=cache_dir,
        training=True,
        synth_prob=float(data_cfg.get("synth_prob", 0.45)),
        spec_augment=bool(data_cfg.get("spec_augment", True)),
        crop_seconds=crop_seconds if crop_epochs > 0 else None,
        max_full_seconds=max_full_seconds,
        fps=fps,
        adaptive_phase_tol_ms=float(cfg.get("loss", {}).get("adaptive_phase_max_ms", 0.0)),
    )
    val_ds = PhaseItDataset(
        val_recs,
        cache_dir=cache_dir,
        training=False,
        synth_prob=0.0,
        spec_augment=False,
        crop_seconds=None,
        max_full_seconds=max_full_seconds,
        fps=fps,
    )
    if len(train_ds) == 0:
        raise RuntimeError(f"No cached feature files found in {cache_dir} for manifest {manifest_path}")

    train_cfg = cfg.get("train", {})
    batch_size = int(train_cfg.get("batch_size", 4))
    grad_accum = int(train_cfg.get("grad_accum", 2))
    epochs = int(train_cfg.get("epochs", 60))
    num_workers = int(train_cfg.get("num_workers", 2))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_variable_tracks,
        drop_last=False,
    )
    sample_repeats = _build_sample_repeats(train_ds.records, data_cfg)
    whole_song_sampler = BucketBatchSampler(
        train_ds.records,
        fps=fps,
        max_full_seconds=max_full_seconds,
        seed=int(cfg.get("seed", 42)),
        sample_repeats=sample_repeats,
    )
    if sample_repeats is not None:
        console.print(
            f"Balanced whole-song oversampling active: {len(train_ds)} unique -> "
            f"{sum(sample_repeats)} effective tracks/epoch"
        )
    whole_song_loader = DataLoader(
        train_ds,
        batch_sampler=whole_song_sampler,
        num_workers=num_workers,
        collate_fn=collate_variable_tracks,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_variable_tracks,
    )

    model_cfg = PhaseItConfig(**cfg["model"])
    model = PhaseItModel(model_cfg).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_decay = float(train_cfg.get("ema_decay", 0.995))

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    console.print(
        f"Model head_mode={model_cfg.head_mode} params={n_params:.2f}M | "
        f"train={len(train_ds)} tracks, val={len(val_ds)} tracks"
    )

    criterion = build_criterion(cfg, model_cfg.head_mode)
    lr = float(train_cfg.get("lr", 6e-4))
    min_lr = float(train_cfg.get("min_lr", 1e-5))
    warmup_epochs = int(train_cfg.get("warmup_epochs", 3))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=float(train_cfg.get("weight_decay", 1e-2)),
    )

    best_score = -1.0
    best_path = run_dir / "best.pt"
    history_path = run_dir / "history.jsonl"
    start_epoch = 1
    early_stop_patience = int(train_cfg.get("early_stop_patience", 0))
    save_every_eval = bool(train_cfg.get("save_every_eval", False))
    stale_evals = 0
    is_finetune = False

    if init_weights_path is not None and init_weights_path.exists():
        ckpt = torch.load(init_weights_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        ema_model.load_state_dict(ckpt["state_dict"])
        is_finetune = True
        console.print(f"[cyan]Initialized fine-tune weights from {init_weights_path}[/cyan]")
    elif resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        ema_model.load_state_dict(ckpt["state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        vm = ckpt.get("val_metrics") or {}
        best_score = 0.5 * vm.get("val_beat_f1_25ms", 0.0) + 0.5 * vm.get("val_downbeat_f1_70ms", 0.0)
        console.print(f"[yellow]Resuming from {resume_path} at epoch {start_epoch} (best_score={best_score:.4f})[/yellow]")

    for epoch in range(start_epoch, epochs + 1):
        t_ep = time.perf_counter()
        # Curriculum transition: 60-90s crops for early convergence -> full whole songs
        # with batch_size=1 & matching grad_accum (zero padding waste, 4x lower MPS RAM).
        is_whole = epoch > crop_epochs
        if is_whole:
            train_ds.set_crop_seconds(None)
            active_loader = whole_song_loader
            active_accum = max(1, (batch_size * grad_accum) // 2)
        else:
            active_loader = train_loader
            active_accum = grad_accum

        # Ramp harmonic/kinematic coupling smoothly after warmup (already 1.0 during fine-tune).
        if hasattr(criterion, "set_physics_scale"):
            phys_scale = 1.0 if is_finetune else min(1.0, max(0.0, (epoch - 1) / max(warmup_epochs + 1, 1)))
            criterion.set_physics_scale(phys_scale)

        # Warmup + cosine LR schedule
        if epoch <= warmup_epochs:
            cur_lr = lr * epoch / max(warmup_epochs, 1)
        else:
            prog = (epoch - warmup_epochs) / max(epochs - warmup_epochs, 1)
            cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_logs: dict[str, list[float]] = {}

        for step, batch in enumerate(active_loader, start=1):
            mel = batch["mel"].to(device)
            pad_mask = batch["pad_mask"].to(device)
            batch_dev = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
            }

            use_amp = device.type == "cuda"
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                preds = model(mel, pad_mask=pad_mask)
            preds_fp32 = {k: v.float() for k, v in preds.items()}
            loss, metrics = criterion(preds_fp32, batch_dev)
            (loss / active_accum).backward()

            for k, v in metrics.items():
                train_logs.setdefault(k, []).append(v)

            if step % active_accum == 0 or step == len(active_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update_ema(ema_model, model, ema_decay)
            if device.type == "mps" and is_whole and step % 64 == 0:
                torch.mps.empty_cache()

        if device.type == "mps":
            torch.mps.empty_cache()

        elapsed = time.perf_counter() - t_ep
        row: dict[str, Any] = {
            "epoch": epoch,
            "lr": cur_lr,
            "elapsed_sec": round(elapsed, 2),
            "whole_song": epoch > crop_epochs,
            **{f"train_{k}": float(np.mean(vs)) for k, vs in train_logs.items()},
        }

        if epoch % int(train_cfg.get("eval_every", 1)) == 0 or epoch == epochs:
            val_metrics = evaluate_split(ema_model, criterion, val_loader, recs_by_id, device, fps=fps)
            row.update(val_metrics)
            # Composite DJ selection score: tight beat F1@25ms + downbeat F1@70ms
            score = 0.5 * val_metrics.get("val_beat_f1_25ms", 0.0) + 0.5 * val_metrics.get("val_downbeat_f1_70ms", 0.0)
            row["val_dj_score"] = score

            ckpt = {
                "epoch": epoch,
                "model_cfg": model_cfg.__dict__,
                "state_dict": ema_model.state_dict(),
                "val_metrics": val_metrics,
            }
            torch.save(ckpt, run_dir / "last.pt")
            if save_every_eval:
                torch.save(ckpt, run_dir / f"epoch_{epoch:02d}.pt")
            if score > best_score:
                best_score = score
                stale_evals = 0
                torch.save(ckpt, best_path)
            else:
                stale_evals += 1

            console.print(
                f"Epoch {epoch:03d}/{epochs:03d} ({elapsed:.1f}s) | lr={cur_lr:.2e} | "
                f"loss={row['train_loss']:.4f} | "
                f"F1@70={val_metrics.get('val_beat_f1_70ms', 0):.3f} "
                f"F1@25={val_metrics.get('val_beat_f1_25ms', 0):.3f} "
                f"DB@70={val_metrics.get('val_downbeat_f1_70ms', 0):.3f} "
                f"err={val_metrics.get('val_median_abs_err_ms', 0):.1f}ms "
                f"bar1={val_metrics.get('val_bar1_exact_phase', 0):.2f}"
            )
        else:
            console.print(
                f"Epoch {epoch:03d}/{epochs:03d} ({elapsed:.1f}s) | lr={cur_lr:.2e} | "
                f"loss={row['train_loss']:.4f}"
            )

        with history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        if early_stop_patience > 0 and stale_evals >= early_stop_patience:
            console.print(
                f"[yellow]Early stopping at epoch {epoch:03d}: no val improvement for "
                f"{stale_evals} evals (best={best_score:.4f})[/yellow]"
            )
            break

    console.print(f"[green]Training finished.[/green] Best checkpoint: {best_path} (score={best_score:.4f})")
    return best_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--device", type=str, default=None, help="mps | cuda | cpu")
    ap.add_argument("--resume", type=Path, default=None, help="Optional checkpoint to resume from")
    ap.add_argument(
        "--init-weights",
        type=Path,
        default=None,
        help="Optional checkpoint to initialize weights for a fresh fine-tuning run",
    )
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train_from_config(cfg, device_override=args.device, resume_path=args.resume, init_weights_path=args.init_weights)


if __name__ == "__main__":
    main()
