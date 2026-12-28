#!/usr/bin/env python3
"""Controlled head-to-head SOTA benchmark for PhaseIt.

Supports comparing any combination of:
- PhaseIt checkpoints (`--ckpt "PhaseIt v3=runs/phaseit_v3/best.pt"`, repeatable)
- Controlled Whole-Song BCE Ablation (`--bce-ckpt`)
- Beat This! (ISMIR 2024) raw AND Beat This! + DJ Grid Fitter (`--with-beat-this`)
- MD Beat This! (2026 Masked Diffusion successor, `--with-md-beat-this`)
- All-In-One (demixed stem + structure-aware SOTA, `--with-allin1`)

Evaluates across `all`, `clean_aligned` (|onset_lag|<=15ms), `constant`,
`dynamic`, `stress_breakdown`, and `stress_splice`.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from rich.console import Console
from rich.table import Table
from tqdm import tqdm

from phaseit.constants import FPS, SAMPLE_RATE
from phaseit.data.features import decode_audio, extract_multires_mel
from phaseit.data.manifest import load_manifest
from phaseit.data.synth_dj import synth_wav_bootleg_splice, synth_wav_breakdown
from phaseit.decode.pll_grid import fit_dj_grid_from_beats
from phaseit.eval.metrics import TrackMetrics, aggregate_metrics, evaluate_track
from phaseit.predict import load_checkpoint, predict_from_mel
from phaseit.train import select_device


def _try_load_beat_this(device_str: str):
    try:
        from beat_this.inference import Audio2Beats
        return Audio2Beats(checkpoint_path="final0", device=device_str, dbn=False)
    except ImportError:
        return None


def _try_load_md_beat_this(device_str: str):
    try:
        from md_beat_this.inference import Audio2Beats
        return Audio2Beats(checkpoint_path="run1", device=device_str, steps=8, snippets=True)
    except ImportError:
        return None


def _try_load_allin1():
    try:
        import allin1_infer
        return allin1_infer
    except ImportError:
        return None


def _eval_phaseit_on_audio(model, device, audio: np.ndarray, ref_b: list[float], ref_db: list[float]) -> TrackMetrics:
    mel = extract_multires_mel(audio)
    grid = predict_from_mel(model, mel, device=device, mode="auto", fps=FPS)
    eb = [b.time_sec for b in grid.beats]
    ed = [b.time_sec for b in grid.beats if b.beat_number == 1]
    bpms = [b.tempo_x100 / 100.0 for b in grid.beats]
    return evaluate_track(ref_b, ref_db, eb, ed, bpms)


def _eval_allin1_on_audio(
    allin1_mod,
    audio: np.ndarray,
    sr: int,
    ref_b: list[float],
    ref_db: list[float],
    device_str: str,
    tmp_root: Path,
) -> TrackMetrics:
    wav_path = tmp_root / "track.wav"
    sf.write(str(wav_path), audio, sr)
    res = allin1_mod.analyze(
        str(wav_path),
        model="harmonix-all",
        device=device_str,
        demix_dir=str(tmp_root / "demix"),
        spec_dir=str(tmp_root / "spec"),
        keep_byproducts=False,
        overwrite=True,
        multiprocess=False,
    )
    beats = list(res.beats) if res.beats is not None else []
    dbs = list(res.downbeats) if res.downbeats is not None else []
    return evaluate_track(ref_b, ref_db, beats, dbs)


def _load_rekordbox_preds(jsonl_path: Path) -> dict[str, tuple[list[float], list[float], list[float]]]:
    """Load exported Rekordbox PQTZ predictions keyed by audio filename stem (lowercase)."""
    out: dict[str, tuple[list[float], list[float], list[float]]] = {}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            beats_raw = raw.get("beats") or []
            if not beats_raw:
                continue
            stem = Path(raw["audio_path"]).stem.lower()
            eb: list[float] = []
            ed: list[float] = []
            bpms: list[float] = []
            for b in sorted(beats_raw, key=lambda x: x["time_ms"]):
                t_sec = b["time_ms"] / 1000.0
                if eb and t_sec <= eb[-1] + 1e-4:
                    continue
                eb.append(t_sec)
                if int(b["beat_number"]) == 1:
                    ed.append(t_sec)
                bpms.append(b["tempo_x100"] / 100.0)
            if eb:
                out[stem] = (eb, ed, bpms)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--phaseit-ckpt", type=Path, default=None)
    ap.add_argument("--bce-ckpt", type=Path, default=None)
    ap.add_argument(
        "--ckpt",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Add any named PhaseIt/BCE checkpoint to compare (repeatable)",
    )
    ap.add_argument(
        "--rb-preds",
        action="append",
        default=[],
        metavar="LABEL=JSONL_PATH",
        help="Add Rekordbox export-grids JSONL predictions to compare (repeatable)",
    )
    ap.add_argument(
        "--rb-stage-map",
        type=Path,
        default=None,
        help="Optional stage_map.json produced by scripts/stage_rekordbox_eval.py",
    )
    ap.add_argument("--with-beat-this", action="store_true", help="Include Beat This! (raw + DJ Grid)")
    ap.add_argument("--with-md-beat-this", action="store_true", help="Include MD Beat This! (2026)")
    ap.add_argument("--with-allin1", action="store_true", help="Include All-In-One (harmonix-all)")
    ap.add_argument("--all-sota", action="store_true", help="Enable all external SOTA baselines")
    ap.add_argument("--with-stress", action="store_true", help="Also run breakdown + splice stress suite")
    ap.add_argument("--max-tracks", type=int, default=107)
    ap.add_argument("--backend", choices=["ffmpeg", "coreaudio"], default="ffmpeg")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.all_sota:
        args.with_beat_this = True
        args.with_md_beat_this = True
        args.with_allin1 = True

    console = Console(width=140)
    device = select_device(args.device)
    records = load_manifest(args.manifest, split=args.split)[: args.max_tracks]
    if not records:
        raise SystemExit(f"No tracks found for split={args.split} in {args.manifest}")

    # Registry of runners: name -> (kind, object)
    runners: dict[str, tuple[str, object]] = {}

    if args.with_beat_this:
        bt = _try_load_beat_this(str(device))
        if bt is None:
            console.print("[yellow]beat-this not installed; skipping[/yellow]")
        else:
            runners["Beat This! (raw)"] = ("beat_this_raw", bt)
            runners["Beat This! + DJ Grid"] = ("beat_this_grid", bt)

    if args.with_md_beat_this:
        md = _try_load_md_beat_this(str(device))
        if md is None:
            console.print("[yellow]md-beat-this not installed; skipping[/yellow]")
        else:
            runners["MD Beat This! (2026)"] = ("md_beat_this", md)

    if args.with_allin1:
        a1 = _try_load_allin1()
        if a1 is None:
            console.print("[yellow]all-in-one-infer not installed; skipping[/yellow]")
        else:
            runners["All-In-One"] = ("allin1", a1)

    if args.bce_ckpt is not None:
        bce_model = load_checkpoint(args.bce_ckpt, device)
        runners["BCE Ablation (raw)"] = ("bce_raw", bce_model)
        runners["BCE Ablation + DJ Grid"] = ("bce_grid", bce_model)
    if args.phaseit_ckpt is not None:
        runners["PhaseIt (Full)"] = ("phaseit", load_checkpoint(args.phaseit_ckpt, device))
    for spec in args.ckpt:
        if "=" not in spec:
            raise SystemExit(f"--ckpt expects LABEL=PATH, got {spec!r}")
        label, path_str = spec.split("=", 1)
        runners[label] = ("phaseit", load_checkpoint(Path(path_str), device))

    rb_stage_by_key: dict[str, str] = {}
    if args.rb_stage_map is not None and args.rb_stage_map.exists():
        rb_stage_by_key = json.loads(args.rb_stage_map.read_text(encoding="utf-8")).get("by_key", {})

    for spec in args.rb_preds:
        if "=" not in spec:
            raise SystemExit(f"--rb-preds expects LABEL=JSONL_PATH, got {spec!r}")
        label, path_str = spec.split("=", 1)
        preds_map = _load_rekordbox_preds(Path(path_str))
        console.print(f"Loaded [bold]{len(preds_map)}[/bold] Rekordbox grid predictions for '{label}'")
        runners[label] = ("rb_preds", preds_map)

    if not runners:
        raise SystemExit("Pass at least one checkpoint or SOTA baseline flag.")

    slices = ("all", "clean_aligned", "constant", "dynamic", "stress_breakdown", "stress_splice")
    results: dict[str, dict[str, list[TrackMetrics]]] = {
        name: {s: [] for s in slices} for name in runners
    }

    with tempfile.TemporaryDirectory(prefix="phaseit_bench_") as td:
        tmp_root = Path(td)
        for rec in tqdm(records, desc=f"Benchmarking ({args.split})"):
            audio = decode_audio(rec.audio_path, backend=args.backend)
            dur_sec = float(audio.size) / float(SAMPLE_RATE)
            slice_key = "constant" if rec.is_constant_bpm else "dynamic"
            is_clean = rec.onset_lag_ms is not None and abs(rec.onset_lag_ms) <= 15.0

            eval_items: list[tuple[str, np.ndarray, list[float], list[float]]] = [
                ("orig", audio, rec.beats_sec, rec.downbeats_sec)
            ]
            if args.with_stress and rec.is_constant_bpm and len(rec.beats_sec) >= 80:
                rb_arr = np.asarray(rec.beats_sec, dtype=np.float64)
                rn_arr = np.asarray(rec.beat_numbers, dtype=np.int32)
                y_bd, b_bd = synth_wav_breakdown(audio, rb_arr, start_beat=len(rb_arr) // 3, duration_beats=32)
                eval_items.append(("stress_breakdown", y_bd, b_bd.tolist(), rec.downbeats_sec))

                y_sp, b_sp, n_sp, _ = synth_wav_bootleg_splice(
                    audio, rb_arr, rn_arr, splice_beat=len(rb_arr) // 2, drop_beats=1.5
                )
                db_sp = [t for t, n in zip(b_sp.tolist(), n_sp.tolist()) if n == 1]
                eval_items.append(("stress_splice", y_sp, b_sp.tolist(), db_sp))

            for tag, wav, ref_b, ref_db in eval_items:
                # Cache Beat This! and BCE inference per audio variant so raw + DJ Grid don't run twice
                bt_cache: tuple[np.ndarray, np.ndarray] | None = None
                bce_cache: tuple[list[float], list[float], list[float]] | None = None
                cur_dur = float(wav.size) / float(SAMPLE_RATE) if tag != "orig" else dur_sec

                for name, (kind, model) in runners.items():
                    if kind == "beat_this_raw":
                        if bt_cache is None:
                            bt_cache = model(wav, SAMPLE_RATE)
                        m = evaluate_track(ref_b, ref_db, bt_cache[0], bt_cache[1])
                    elif kind == "beat_this_grid":
                        if bt_cache is None:
                            bt_cache = model(wav, SAMPLE_RATE)
                        grid = fit_dj_grid_from_beats(bt_cache[0], bt_cache[1], cur_dur)
                        eb = [b.time_sec for b in grid.beats]
                        ed = [b.time_sec for b in grid.beats if b.beat_number == 1]
                        bpms = [b.tempo_x100 / 100.0 for b in grid.beats]
                        m = evaluate_track(ref_b, ref_db, eb, ed, bpms)
                    elif kind == "bce_raw":
                        if bce_cache is None:
                            mel = extract_multires_mel(wav)
                            grid = predict_from_mel(model, mel, device=device, mode="auto", fps=FPS)
                            bce_cache = (
                                [b.time_sec for b in grid.beats],
                                [b.time_sec for b in grid.beats if b.beat_number == 1],
                                [b.tempo_x100 / 100.0 for b in grid.beats],
                            )
                        m = evaluate_track(ref_b, ref_db, bce_cache[0], bce_cache[1], bce_cache[2])
                    elif kind == "bce_grid":
                        if bce_cache is None:
                            mel = extract_multires_mel(wav)
                            grid = predict_from_mel(model, mel, device=device, mode="auto", fps=FPS)
                            bce_cache = (
                                [b.time_sec for b in grid.beats],
                                [b.time_sec for b in grid.beats if b.beat_number == 1],
                                [b.tempo_x100 / 100.0 for b in grid.beats],
                            )
                        grid = fit_dj_grid_from_beats(bce_cache[0], bce_cache[1], cur_dur)
                        eb = [b.time_sec for b in grid.beats]
                        ed = [b.time_sec for b in grid.beats if b.beat_number == 1]
                        bpms = [b.tempo_x100 / 100.0 for b in grid.beats]
                        m = evaluate_track(ref_b, ref_db, eb, ed, bpms)
                    elif kind == "md_beat_this":
                        beats, dbs = model(wav, SAMPLE_RATE)
                        m = evaluate_track(ref_b, ref_db, beats, dbs)
                    elif kind == "allin1":
                        # Use CPU for allin1 when MPS has unsupported ops, else device
                        a1_dev = "cpu" if device.type == "mps" else str(device)
                        m = _eval_allin1_on_audio(model, wav, SAMPLE_RATE, ref_b, ref_db, a1_dev, tmp_root)
                    elif kind == "rb_preds":
                        stem = rb_stage_by_key.get(f"{rec.track_id}|{tag}", Path(rec.audio_path).stem).lower()
                        pred_tuple = model.get(stem)  # type: ignore[union-attr]
                        if pred_tuple is None:
                            continue
                        m = evaluate_track(ref_b, ref_db, pred_tuple[0], pred_tuple[1], pred_tuple[2])
                    else:
                        m = _eval_phaseit_on_audio(model, device, wav, ref_b, ref_db)

                    if tag == "orig":
                        results[name]["all"].append(m)
                        results[name][slice_key].append(m)
                        if is_clean:
                            results[name]["clean_aligned"].append(m)
                    else:
                        results[name][tag].append(m)

    summary_out: dict[str, dict[str, dict[str, float]]] = {}
    for slice_name in slices:
        if not any(results[n][slice_name] for n in runners):
            continue
        table = Table(title=f"Benchmark Slice: {slice_name}")
        table.add_column("Model")
        for col in ("F1@70", "F1@25", "F1@15", "DB@70", "DB@25", "Bar1%", "CMLt", "MedErr(ms)", "BPM Jitter", "OctErr%"):
            table.add_column(col, justify="right")

        summary_out[slice_name] = {}
        for name in runners:
            agg = aggregate_metrics(results[name][slice_name])
            summary_out[slice_name][name] = agg
            table.add_row(
                name,
                f"{agg.get('beat_f1_70ms', 0):.3f}",
                f"{agg.get('beat_f1_25ms', 0):.3f}",
                f"{agg.get('beat_f1_15ms', 0):.3f}",
                f"{agg.get('downbeat_f1_70ms', 0):.3f}",
                f"{agg.get('downbeat_f1_25ms', 0):.3f}",
                f"{100 * agg.get('bar1_exact_phase', 0):.1f}%",
                f"{agg.get('cmlt', 0):.3f}",
                f"{agg.get('median_abs_err_ms', 0):.1f}",
                f"{agg.get('bpm_jitter', 0):.3f}",
                f"{100 * agg.get('octave_error', 0):.1f}%",
            )
        console.print(table)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
