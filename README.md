# PhaseIt

Whole-song continuous multi-scale phase-field & neural DJ beat-grid analysis by **Alluja**.

- **Pretrained weights & ONNX (`v1.0.0`, Apache-2.0):** [huggingface.co/Alluja-LLC/PhaseIt](https://huggingface.co/Alluja-LLC/PhaseIt)
- **License:** [Apache-2.0](LICENSE)

## Quickstart

1. Export locked Rekordbox grids + cues from `rekord-ripper`:
   ```bash
   cd ../rekord-ripper
   cargo run --release -- export-grids --out ../PhaseIt/data/rekordbox_grids.jsonl
   ```
2. Install the Python 3.12 environment with `uv`:
   ```bash
   cd ../PhaseIt
   uv sync --extra dev
   ```
3. Run codec timing-alignment calibration before caching spectrograms:
   ```bash
   uv run python scripts/check_alignment.py --manifest data/rekordbox_grids.jsonl
   ```
4. Build unified manifest & splits (optionally adding public MIR `.beats` datasets):
   ```bash
   uv run python scripts/build_manifest.py \
     --rekordbox data/rekordbox_grids.jsonl \
     --out data/manifest.jsonl
   ```
5. Precompute multi-resolution 50 FPS log-mel spectrograms (and synthetic DJ-failure augmentations):
   ```bash
   uv run python scripts/precompute_features.py \
     --manifest data/manifest.jsonl \
     --cache-dir cache/features
   ```
6. Train **PhaseIt** (and optionally the controlled **BCE ablation**):
   ```bash
   uv run python -m phaseit.train --config configs/phaseit_base.yaml
   uv run python -m phaseit.train --config configs/bce_ablation.yaml
   ```
7. Benchmark head-to-head against pretrained **Beat This!** and audition click overlays:
   ```bash
   uv run python scripts/benchmark.py --manifest data/manifest.jsonl --checkpoint runs/phaseit_base/best.pt
   uv run python scripts/render_click.py --audio /path/to/track.flac --checkpoint runs/phaseit_base/best.pt --out audition.wav
   ```
