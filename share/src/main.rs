mod audio;
mod rekordbox;
mod upload;

use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Result;
use chrono::Utc;
use clap::Parser;
use rayon::prelude::*;

use crate::rekordbox::{SharedTrackRecord, default_rekordbox_dir, scan_library};
use crate::upload::{
    ChunkedArchiver, DEFAULT_CHUNK_MB, Destination, DoneManifest, sanitize_handle,
};

#[derive(Parser)]
#[command(
    name = "phaseit-share",
    version,
    about = "Share Rekordbox beat grids & 50 FPS spectrograms (or raw audio) for PhaseIt training"
)]
struct Cli {
    /// Your short name/handle (e.g. `alex`). Prompted interactively if omitted.
    #[arg(short = 'n', long)]
    name: Option<String>,

    /// Upload original audio files instead of precomputed non-playable 50 FPS spectrograms.
    #[arg(long)]
    raw_audio: bool,

    /// Only include tracks in a playlist matching this name or path (e.g. "Verified" or "DJ/House").
    #[arg(short, long)]
    playlist: Option<String>,

    /// Include unlocked tracks in addition to beat-grid-locked tracks.
    #[arg(long)]
    include_unlocked: bool,

    /// Maximum number of tracks to include (useful for testing).
    #[arg(long)]
    limit: Option<usize>,

    /// Upload destination URL (e.g. a copyparty drop folder). Can also be set via `PHASEIT_UPLOAD_URL`.
    #[arg(long)]
    url: Option<String>,

    /// Optional copyparty password (`PW` header), if required by the destination.
    #[arg(long)]
    password: Option<String>,

    /// Write the bundle into a local folder instead of uploading over HTTP.
    #[arg(short, long)]
    out: Option<PathBuf>,

    /// Target archive chunk size in MB (kept under 85 MB for Cloudflare compatibility).
    #[arg(long, default_value_t = DEFAULT_CHUNK_MB)]
    chunk_mb: usize,

    /// Override Rekordbox application directory containing `master.db`.
    #[arg(long)]
    rekordbox_dir: Option<PathBuf>,

    /// Scan and report what would be uploaded without extracting or uploading.
    #[arg(long)]
    dry_run: bool,

    /// Skip interactive confirmation prompt.
    #[arg(short = 'y', long)]
    yes: bool,

    /// Internal/test utility: extract a single audio file's 50 FPS mel `.npy` to a path and exit.
    #[arg(long, num_args = 2, value_names = ["AUDIO", "OUT_NPY"], hide = true)]
    dump_npy: Option<Vec<PathBuf>>,
}

fn prompt_line(prompt: &str) -> Result<String> {
    print!("{prompt}");
    io::stdout().flush()?;
    let mut s = String::new();
    io::stdin().read_line(&mut s)?;
    Ok(s.trim().to_string())
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if let Some(pair) = &cli.dump_npy {
        let (npy_bytes, frames) = audio::extract_multires_mel_npy(&pair[0])?;
        if let Some(parent) = pair[1].parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(&pair[1], &npy_bytes)?;
        eprintln!("wrote {} ({frames} frames, {} bytes)", pair[1].display(), npy_bytes.len());
        return Ok(());
    }

    let handle_raw = match cli.name {
        Some(n) => n,
        None => prompt_line("Your name/handle (e.g. alex): ")?,
    };
    let handle = sanitize_handle(&handle_raw)?;
    let source_label = format!("rekordbox:{handle}");

    let rb_dir = match cli.rekordbox_dir {
        Some(d) => d,
        None => default_rekordbox_dir()?,
    };
    eprintln!("Scanning Rekordbox library at {} (read-only)...", rb_dir.display());
    let (tracks, stats) = scan_library(
        &rb_dir,
        &source_label,
        !cli.include_unlocked,
        cli.playlist.as_deref(),
        cli.limit,
    )?;

    let mode_name = if cli.raw_audio { "raw_audio" } else { "features_50fps" };
    let est_mb: f64 = if cli.raw_audio {
        tracks
            .iter()
            .map(|t| fs::metadata(&t.local_audio_path).map(|m| m.len()).unwrap_or(0) as f64)
            .sum::<f64>()
            / (1024.0 * 1024.0)
    } else {
        // ~1.8 MB compressed float16 mel per 3.5-min track
        tracks
            .iter()
            .map(|t| t.length_secs.unwrap_or(210) as f64 * 0.0085)
            .sum::<f64>()
    };

    eprintln!();
    eprintln!("Found {} tracks ready to share ({mode_name}):", tracks.len());
    eprintln!(
        "  - {} constant BPM, {} dynamic BPM, {} with hot/memory cues",
        stats.constant_bpm, stats.dynamic_bpm, stats.with_cues
    );
    eprintln!(
        "  - Skipped: {} unlocked, {} missing local file, {} no beat grid, {} playlist mismatch",
        stats.skipped_unlocked, stats.skipped_missing_audio, stats.skipped_no_grid, stats.skipped_playlist
    );
    eprintln!("  - Estimated transfer size: ~{est_mb:.0} MB (in ~{} MB parts)", cli.chunk_mb);
    if !cli.raw_audio {
        eprintln!("  - Mode: features (local paths stripped; ONLY non-playable 50 FPS spectrograms + beat grids are sent).");
    } else {
        eprintln!("  - Mode: --raw-audio enabled (local paths stripped; original audio files + beat grids will be sent).");
    }

    if tracks.is_empty() {
        eprintln!("Nothing to share. Tip: try --include-unlocked or check your --playlist filter.");
        return Ok(());
    }
    if cli.dry_run {
        eprintln!("Dry-run complete (nothing extracted or uploaded).");
        return Ok(());
    }

    let stamp = Utc::now().format("%Y%m%d-%H%M%S");
    let session_id = format!("{handle}-{stamp}");
    let resolved_url = cli
        .url
        .clone()
        .or_else(|| std::env::var("PHASEIT_UPLOAD_URL").ok());
    let dest = match (&cli.out, resolved_url) {
        (Some(dir), _) => Destination::LocalDir(dir.join(&session_id)),
        (None, Some(url)) if !url.trim().is_empty() => Destination::Copyparty {
            base_url: url.trim().to_string(),
            password: cli.password.clone(),
            session_id: session_id.clone(),
        },
        (None, _) => {
            let url = prompt_line("Upload destination URL (or cancel and use --out <dir>): ")?;
            if url.is_empty() {
                anyhow::bail!("specify --url <URL> (or PHASEIT_UPLOAD_URL) or --out <DIR>");
            }
            Destination::Copyparty {
                base_url: url,
                password: cli.password.clone(),
                session_id: session_id.clone(),
            }
        }
    };

    if !cli.yes {
        let target_desc = match &dest {
            Destination::LocalDir(p) => format!("local folder {}", p.display()),
            Destination::Copyparty { base_url, .. } => format!("{base_url}{session_id}/"),
        };
        let ans = prompt_line(&format!("\nProceed to extract & send to {target_desc}? [Y/n] "))?;
        if !ans.is_empty() && !ans.eq_ignore_ascii_case("y") && !ans.eq_ignore_ascii_case("yes") {
            eprintln!("Cancelled.");
            return Ok(());
        }
    }

    let mut archiver = ChunkedArchiver::new(&dest, !cli.raw_audio, cli.chunk_mb);
    let mut manifest_lines: Vec<String> = Vec::with_capacity(tracks.len());
    let mut failed = 0usize;

    if cli.raw_audio {
        for (i, t) in tracks.iter().enumerate() {
            let ext = t
                .local_audio_path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("bin")
                .to_ascii_lowercase();
            let rel_path = format!("audio/{}.{ext}", t.cache_key);
            if let Err(e) = archiver.add_file(rel_path.clone(), &t.local_audio_path) {
                eprintln!("  [warn] skipped {} ({}): {e}", t.title, t.track_id);
                failed += 1;
                continue;
            }
            let rec = to_shared_record(t, &source_label, rel_path, mode_name);
            manifest_lines.push(serde_json::to_string(&rec)?);
            if (i + 1) % 25 == 0 || i + 1 == tracks.len() {
                eprintln!("  packed {}/{} audio files...", i + 1, tracks.len());
            }
        }
    } else {
        // Process in parallel batches of 24 tracks so we keep peak RAM small while using all CPU cores!
        let done_counter = AtomicUsize::new(0);
        let total = tracks.len();
        for batch in tracks.chunks(24) {
            let results: Vec<_> = batch
                .par_iter()
                .map(|t| {
                    let res = audio::extract_multires_mel_npy(&t.local_audio_path);
                    let n = done_counter.fetch_add(1, Ordering::Relaxed) + 1;
                    if n % 20 == 0 || n == total {
                        eprintln!("  extracted {n}/{total} spectrograms...");
                    }
                    (t, res)
                })
                .collect();

            for (t, res) in results {
                match res {
                    Ok((npy_bytes, _frames)) => {
                        let rel_path = format!("features/{}.npy", t.cache_key);
                        archiver.add_bytes(rel_path.clone(), npy_bytes)?;
                        let rec = to_shared_record(t, &source_label, rel_path, mode_name);
                        manifest_lines.push(serde_json::to_string(&rec)?);
                    }
                    Err(e) => {
                        eprintln!("  [warn] decode failed for \"{}\" ({}): {e}", t.title, t.track_id);
                        failed += 1;
                    }
                }
            }
        }
    }

    archiver.flush()?;

    let manifest_bytes = (manifest_lines.join("\n") + "\n").into_bytes();
    eprintln!("  uploading manifest.jsonl ({} tracks)...", manifest_lines.len());
    dest.send_bytes("manifest.jsonl", &manifest_bytes)?;

    let done = DoneManifest {
        tool_version: env!("CARGO_PKG_VERSION").to_string(),
        contributor: handle,
        session_id: session_id.clone(),
        payload_mode: mode_name.to_string(),
        total_tracks: manifest_lines.len(),
        failed_tracks: failed,
        parts: archiver.uploaded_parts,
    };
    let done_bytes = serde_json::to_vec_pretty(&done)?;
    dest.send_bytes("DONE.json", &done_bytes)?;

    eprintln!(
        "\nDone! Sent {} tracks ({failed} skipped) in {} part(s) as session `{session_id}`.",
        done.total_tracks,
        done.parts.len()
    );
    Ok(())
}

fn to_shared_record(
    t: &rekordbox::CandidateTrack,
    source: &str,
    payload_path: String,
    payload_mode: &str,
) -> SharedTrackRecord {
    SharedTrackRecord {
        source: source.to_string(),
        track_id: t.track_id.clone(),
        cache_key: t.cache_key.clone(),
        uuid: t.uuid.clone(),
        title: t.title.clone(),
        artist: t.artist.clone(),
        genre: t.genre.clone(),
        payload_path,
        payload_mode: payload_mode.to_string(),
        file_type: t.file_type,
        file_type_name: t.file_type_name.clone(),
        length_secs: t.length_secs,
        bpm_x100: t.bpm_x100,
        is_locked: t.is_locked,
        grid_stats: t.grid_stats.clone(),
        beats: t.beats.clone(),
        cues: t.cues.clone(),
    }
}
