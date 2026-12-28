# phaseit-share

Zero-dependency tool for sharing verified Rekordbox beat grids & cues to help train **PhaseIt**.
No Python, no `ffmpeg`, and no Rekordbox configuration needed.

## For Friends (Quickstart)

1. Run `phaseit-share` with your upload URL (or `--out` for a local bundle):
   ```bash
   ./phaseit-share --url https://your-server.example/drop/
   ```
2. Type your handle (e.g. `alex`). It scans your Rekordbox database **read-only** (defaults to beat-grid-locked tracks only), shows a summary & estimated upload size, and asks for confirmation before sending.
3. By default, **no playable audio leaves your computer**: it strips local file paths and sends only non-playable 50 FPS mel spectrograms (~1.5 MB/track) + beat grids/cues in ~64 MB chunks.

### Useful Options

```bash
# Preview what would be shared without extracting or uploading
./phaseit-share --name alex --dry-run

# Share only a specific Rekordbox playlist (e.g. your grid-checked crate)
./phaseit-share --name alex --playlist "Verified"

# Include unlocked tracks too (e.g. if your playlist is verified but not locked)
./phaseit-share --name alex --playlist "Verified" --include-unlocked

# Send original audio files instead of spectrograms (larger upload)
./phaseit-share --name alex --raw-audio

# Save locally instead of uploading over HTTP
./phaseit-share --name alex --out ./my-drop
```

## Building Distributable Binaries

```bash
# macOS (Apple Silicon / current host)
cargo build --release
# -> target/release/phaseit-share

# macOS Universal (Apple Silicon + Intel)
rustup target add aarch64-apple-darwin x86_64-apple-darwin
cargo build --release --target aarch64-apple-darwin
cargo build --release --target x86_64-apple-darwin
lipo -create target/aarch64-apple-darwin/release/phaseit-share \
             target/x86_64-apple-darwin/release/phaseit-share \
     -output target/phaseit-share-macos-universal

# Windows x86_64 (build natively on Windows or via cargo-zigbuild / GitHub Actions)
cargo build --release --target x86_64-pc-windows-msvc
```

## Ingesting Drops into PhaseIt

```bash
# Download a drop folder from copyparty, then run inside PhaseIt:
uv run python scripts/ingest_drop.py /path/to/alex-20261227-063512
```
