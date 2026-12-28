//! Read-only Rekordbox `master.db` + `ANLZ0000.DAT` (`PQTZ`) + `djmdCue` reader.
//!
//! Never writes to or locks Rekordbox's database. Works identically on macOS and Windows.

use std::collections::HashMap;
use std::env::var;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use flate2::read::ZlibDecoder;
use rusqlite::{Connection, OpenFlags, Row, params};
use serde::{Deserialize, Serialize};
use sha1::{Digest, Sha1};

// Same Rekordbox 6/7 SQLCipher key deobfuscation as rekord-ripper / pyrekordbox.
const BLOB: &str = "PN_Pq^*N>(JYe*u^8;Yg76HuZ<mR13S?=>)b9;DpoTXV(6ItkU`}8*m6tx_I{Solh_N#dfe{v=";
const BLOB_KEY: &[u8] = b"657f48f84c437cc1";
const PMAI_MAGIC: &[u8; 4] = b"PMAI";
const PQTZ_FOURCC: &[u8; 4] = b"PQTZ";
const MAX_PLAYLIST_DEPTH: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BeatEntry {
    pub beat_number: u16,
    pub tempo_x100: u16,
    pub time_ms: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CueEntry {
    pub ms: i64,
    pub end_ms: Option<i64>,
    pub kind: i64,
    pub is_hot: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridStats {
    pub num_beats: usize,
    pub is_constant_bpm: bool,
    pub median_bpm: f64,
    pub bpm_min: f64,
    pub bpm_max: f64,
    pub bpm_std: f64,
    pub num_tempo_changes: usize,
    pub rms_phase_residual_ms: f64,
    pub max_phase_residual_ms: f64,
    pub has_downbeats: bool,
}

/// Internal candidate track before stripping private filesystem paths.
#[derive(Debug, Clone)]
pub struct CandidateTrack {
    pub track_id: String,
    pub cache_key: String,
    pub uuid: String,
    pub title: String,
    pub artist: String,
    pub genre: String,
    pub local_audio_path: PathBuf,
    pub file_type: Option<i64>,
    pub file_type_name: String,
    pub length_secs: Option<i64>,
    pub bpm_x100: Option<i64>,
    pub is_locked: bool,
    pub grid_stats: GridStats,
    pub beats: Vec<BeatEntry>,
    pub cues: Vec<CueEntry>,
}

/// Sanitized JSONL record written to the shared bundle (no private local paths!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SharedTrackRecord {
    pub source: String,
    pub track_id: String,
    pub cache_key: String,
    pub uuid: String,
    pub title: String,
    pub artist: String,
    pub genre: String,
    /// Relative path inside the bundle (`features/<key>.npy` or `audio/<key>.<ext>`).
    pub payload_path: String,
    pub payload_mode: String,
    pub file_type: Option<i64>,
    pub file_type_name: String,
    pub length_secs: Option<i64>,
    pub bpm_x100: Option<i64>,
    pub is_locked: bool,
    pub grid_stats: GridStats,
    pub beats: Vec<BeatEntry>,
    pub cues: Vec<CueEntry>,
}

#[derive(Debug, Default)]
pub struct ScanStats {
    pub total_rows: usize,
    pub matched: usize,
    pub constant_bpm: usize,
    pub dynamic_bpm: usize,
    pub with_cues: usize,
    pub skipped_playlist: usize,
    pub skipped_unlocked: usize,
    pub skipped_missing_audio: usize,
    pub skipped_no_grid: usize,
}

pub fn default_rekordbox_dir() -> Result<PathBuf> {
    if let Ok(d) = var("REKORDBOX_DIR") {
        let d = d.trim();
        if !d.is_empty() {
            return Ok(PathBuf::from(d));
        }
    }
    #[cfg(target_os = "macos")]
    {
        let home = var("HOME").map_err(|_| anyhow!("HOME env var not set"))?;
        Ok(PathBuf::from(home).join("Library/Pioneer/rekordbox"))
    }
    #[cfg(target_os = "windows")]
    {
        let appdata = var("APPDATA").map_err(|_| anyhow!("APPDATA env var not set"))?;
        Ok(PathBuf::from(appdata).join("Pioneer/rekordbox"))
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        bail!("Pass --rekordbox-dir on this OS")
    }
}

fn resolve_key() -> Result<String> {
    if let Ok(k) = var("REKORDBOX_KEY") {
        let k = k.trim().to_owned();
        if !k.is_empty() {
            return Ok(k);
        }
    }
    let data = base85::decode(BLOB).map_err(|e| anyhow!("base85 decode failed: {e:?}"))?;
    let xored: Vec<u8> = data
        .iter()
        .enumerate()
        .map(|(i, b)| b ^ BLOB_KEY[i % BLOB_KEY.len()])
        .collect();
    let mut dec = ZlibDecoder::new(&xored[..]);
    let mut out = String::new();
    dec.read_to_string(&mut out)?;
    Ok(out)
}

/// Deterministic 16-hex-char key matching PhaseIt's `cache_key_for_track(f"{source}:{track_id}")`.
pub fn cache_key(source: &str, track_id: &str) -> String {
    let full_id = format!("{source}:{track_id}");
    let digest = Sha1::digest(full_id.as_bytes());
    let mut hex = String::with_capacity(16);
    for b in &digest[..8] {
        use std::fmt::Write;
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

fn file_type_name(ft: Option<i64>) -> &'static str {
    match ft {
        Some(1) => "mp3",
        Some(4) => "m4a",
        Some(5) => "flac",
        Some(6) => "alac",
        Some(11) => "wav",
        Some(12) => "aiff",
        _ => "unknown",
    }
}

pub fn scan_library(
    rb_dir: &Path,
    source_label: &str,
    locked_only: bool,
    playlist_filter: Option<&str>,
    limit: Option<usize>,
) -> Result<(Vec<CandidateTrack>, ScanStats)> {
    let db_path = rb_dir.join("master.db");
    if !db_path.exists() {
        bail!(
            "Rekordbox master.db not found at {}. Pass --rekordbox-dir if yours lives elsewhere.",
            db_path.display()
        );
    }

    let conn = Connection::open_with_flags(
        &db_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .with_context(|| format!("open {}", db_path.display()))?;
    let key = resolve_key()?;
    conn.execute_batch(&format!("PRAGMA key = '{key}'; PRAGMA query_only = ON;"))?;
    conn.query_row::<i64, _, _>("SELECT count(*) FROM sqlite_master", [], |r| r.get(0))
        .map_err(|e| anyhow!("failed to decrypt master.db: {e}"))?;

    let playlist_map = if playlist_filter.is_some() {
        load_playlist_blobs(&conn)?
    } else {
        HashMap::new()
    };
    let playlist_needle = playlist_filter.map(|s| s.trim().to_lowercase());

    let sql = "
        SELECT c.ID, c.UUID, c.Title, c.FolderPath, c.OrgFolderPath,
               c.FileType, c.BPM, c.Length, c.Analysed, c.AnalysisDataPath,
               a.Name AS ArtistName, g.Name AS GenreName
        FROM djmdContent c
        LEFT JOIN djmdArtist a ON a.ID = c.ArtistID
        LEFT JOIN djmdGenre g ON g.ID = c.GenreID
        WHERE (c.rb_local_deleted = 0 OR c.rb_local_deleted IS NULL)
        ORDER BY c.ID";

    let mut stmt = conn.prepare(sql)?;
    let rows = stmt.query_map([], |r: &Row<'_>| {
        Ok((
            r.get::<_, String>("ID")?,
            r.get::<_, String>("UUID")?,
            r.get::<_, Option<String>>("Title")?,
            r.get::<_, Option<String>>("ArtistName")?,
            r.get::<_, Option<String>>("GenreName")?,
            r.get::<_, Option<String>>("FolderPath")?,
            r.get::<_, Option<String>>("OrgFolderPath")?,
            r.get::<_, Option<i64>>("FileType")?,
            r.get::<_, Option<i64>>("BPM")?,
            r.get::<_, Option<i64>>("Length")?,
            r.get::<_, Option<i64>>("Analysed")?,
            r.get::<_, Option<String>>("AnalysisDataPath")?,
        ))
    })?;

    let mut tracks = Vec::new();
    let mut stats = ScanStats::default();

    for row in rows {
        if let Some(lim) = limit
            && tracks.len() >= lim
        {
            break;
        }
        stats.total_rows += 1;
        let (id, uuid, title, artist, genre, folder_path, org_folder_path, file_type, bpm, length, analysed, anlz_rel) =
            row?;

        if let Some(needle) = &playlist_needle {
            let blob = playlist_map.get(&id).map(String::as_str).unwrap_or("");
            if !blob.lines().any(|line| line == needle || line.contains(needle.as_str())) {
                stats.skipped_playlist += 1;
                continue;
            }
        }

        let is_locked = analysed.unwrap_or(0) & 0x80 != 0;
        if locked_only && !is_locked {
            stats.skipped_unlocked += 1;
            continue;
        }

        let local_audio = [folder_path.as_deref(), org_folder_path.as_deref()]
            .into_iter()
            .flatten()
            .find(|p| p.starts_with('/') || p.contains(":\\") || p.contains(":/"))
            .map(PathBuf::from)
            .filter(|p| p.exists());

        let Some(local_audio_path) = local_audio else {
            stats.skipped_missing_audio += 1;
            continue;
        };

        let Some(rel) = anlz_rel.as_deref().filter(|s| !s.is_empty()) else {
            stats.skipped_no_grid += 1;
            continue;
        };
        let anlz_abs = rb_dir.join("share").join(rel.trim_start_matches('/'));
        let Ok(beats) = read_pqtz_from_file(&anlz_abs) else {
            stats.skipped_no_grid += 1;
            continue;
        };
        if beats.len() < 16 {
            stats.skipped_no_grid += 1;
            continue;
        }

        let grid_stats = compute_grid_stats(&beats);
        let cues = load_cues(&conn, &id)?;
        if grid_stats.is_constant_bpm {
            stats.constant_bpm += 1;
        } else {
            stats.dynamic_bpm += 1;
        }
        if !cues.is_empty() {
            stats.with_cues += 1;
        }

        let ext_fallback = local_audio_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("unknown")
            .to_ascii_lowercase();
        let ft_name = match file_type_name(file_type) {
            "unknown" => ext_fallback,
            known => known.to_string(),
        };

        let key = cache_key(source_label, &id);
        tracks.push(CandidateTrack {
            track_id: id,
            cache_key: key,
            uuid,
            title: title.unwrap_or_default(),
            artist: artist.unwrap_or_default(),
            genre: genre.unwrap_or_default(),
            local_audio_path,
            file_type,
            file_type_name: ft_name,
            length_secs: length,
            bpm_x100: bpm,
            is_locked,
            grid_stats,
            beats,
            cues,
        });
        stats.matched += 1;
    }

    Ok((tracks, stats))
}

fn load_cues(conn: &Connection, content_id: &str) -> Result<Vec<CueEntry>> {
    let mut stmt = conn.prepare(
        "SELECT InMsec, OutMsec, Kind FROM djmdCue
         WHERE ContentID = ?1 AND (rb_local_deleted = 0 OR rb_local_deleted IS NULL)
         ORDER BY InMsec",
    )?;
    let rows = stmt.query_map(params![content_id], |r| {
        let in_ms: Option<i64> = r.get(0)?;
        let out_ms: Option<i64> = r.get(1)?;
        let kind: Option<i64> = r.get(2)?;
        Ok(in_ms.map(|ms| {
            let k = kind.unwrap_or(0);
            CueEntry {
                ms,
                end_ms: out_ms.filter(|&o| o > ms),
                kind: k,
                is_hot: k != 0,
            }
        }))
    })?;
    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?.into_iter().flatten().collect())
}

fn load_playlist_blobs(conn: &Connection) -> Result<HashMap<String, String>> {
    let mut stmt = conn.prepare(
        "SELECT ID, Name, ParentID FROM djmdPlaylist
         WHERE rb_local_deleted = 0 OR rb_local_deleted IS NULL",
    )?;
    let nodes: HashMap<String, (String, Option<String>)> = stmt
        .query_map([], |r| {
            Ok((
                r.get::<_, String>("ID")?,
                (
                    r.get::<_, Option<String>>("Name")?.unwrap_or_default(),
                    r.get::<_, Option<String>>("ParentID")?,
                ),
            ))
        })?
        .collect::<rusqlite::Result<_>>()?;

    let mut paths: HashMap<String, String> = HashMap::new();
    for id in nodes.keys() {
        let mut parts = Vec::new();
        let mut cur = id.as_str();
        for _ in 0..MAX_PLAYLIST_DEPTH {
            let Some((name, parent)) = nodes.get(cur) else {
                break;
            };
            parts.push(name.as_str());
            match parent.as_deref() {
                Some(p) if p != "root" && !p.is_empty() => cur = p,
                _ => break,
            }
        }
        parts.reverse();
        paths.insert(id.clone(), parts.join("/").to_lowercase());
    }

    let mut sp_stmt = conn.prepare(
        "SELECT ContentID, PlaylistID FROM djmdSongPlaylist
         WHERE rb_local_deleted = 0 OR rb_local_deleted IS NULL",
    )?;
    let rows = sp_stmt.query_map([], |r| {
        Ok((
            r.get::<_, Option<String>>("ContentID")?,
            r.get::<_, Option<String>>("PlaylistID")?,
        ))
    })?;

    let mut blobs: HashMap<String, String> = HashMap::new();
    for row in rows {
        let (Some(cid), Some(pid)) = row? else {
            continue;
        };
        if let Some(path) = paths.get(&pid) {
            let entry = blobs.entry(cid).or_default();
            if !entry.is_empty() {
                entry.push('\n');
            }
            entry.push_str(path);
        }
    }
    Ok(blobs)
}

pub fn read_pqtz_from_file(path: &Path) -> Result<Vec<BeatEntry>> {
    let data = fs::read(path)?;
    if data.len() < 12 || &data[0..4] != PMAI_MAGIC {
        bail!("invalid ANLZ file");
    }
    let len_header = u32::from_be_bytes(data[4..8].try_into()?) as usize;
    let len_file = (u32::from_be_bytes(data[8..12].try_into()?) as usize).min(data.len());
    if len_header < 12 || len_header > data.len() {
        bail!("invalid PMAI header");
    }
    let mut pos = len_header;
    while pos + 12 <= len_file {
        let fourcc = &data[pos..pos + 4];
        let sec_hdr = u32::from_be_bytes(data[pos + 4..pos + 8].try_into()?) as usize;
        let sec_len = u32::from_be_bytes(data[pos + 8..pos + 12].try_into()?) as usize;
        if sec_len < 12 || pos + sec_len > len_file {
            break;
        }
        if fourcc == PQTZ_FOURCC {
            if sec_hdr < 24 || sec_len < sec_hdr {
                bail!("malformed PQTZ");
            }
            let num_beats = u32::from_be_bytes(data[pos + 20..pos + 24].try_into()?) as usize;
            if sec_hdr + num_beats * 8 > sec_len {
                bail!("truncated PQTZ");
            }
            let mut out = Vec::with_capacity(num_beats);
            let mut off = pos + sec_hdr;
            for _ in 0..num_beats {
                let beat_number = u16::from_be_bytes(data[off..off + 2].try_into()?);
                let tempo_x100 = u16::from_be_bytes(data[off + 2..off + 4].try_into()?);
                let time_ms = u32::from_be_bytes(data[off + 4..off + 8].try_into()?);
                out.push(BeatEntry {
                    beat_number,
                    tempo_x100,
                    time_ms,
                });
                off += 8;
            }
            return Ok(out);
        }
        pos += sec_len;
    }
    bail!("no PQTZ section")
}

fn compute_grid_stats(beats: &[BeatEntry]) -> GridStats {
    let mut bpms: Vec<f64> = beats.iter().map(|b| b.tempo_x100 as f64 / 100.0).collect();
    let mean = bpms.iter().sum::<f64>() / bpms.len() as f64;
    let bpm_std = (bpms.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / bpms.len() as f64).sqrt();
    let num_tempo_changes = beats
        .windows(2)
        .filter(|w| w[0].tempo_x100.abs_diff(w[1].tempo_x100) > 5)
        .count();
    bpms.sort_by(|a, b| a.total_cmp(b));
    let median_bpm = bpms[bpms.len() / 2];
    let bpm_min = bpms[0];
    let bpm_max = *bpms.last().unwrap();

    let n = beats.len() as f64;
    let mean_k = (n - 1.0) / 2.0;
    let mean_t = beats.iter().map(|b| b.time_ms as f64).sum::<f64>() / n;
    let (mut num, mut den) = (0.0, 0.0);
    for (i, b) in beats.iter().enumerate() {
        let dk = i as f64 - mean_k;
        num += dk * (b.time_ms as f64 - mean_t);
        den += dk * dk;
    }
    let slope = if den > 0.0 { num / den } else { 0.0 };
    let intercept = mean_t - slope * mean_k;
    let mut sq = 0.0;
    let mut max_err = 0.0f64;
    for (i, b) in beats.iter().enumerate() {
        let err = (b.time_ms as f64 - (intercept + slope * i as f64)).abs();
        sq += err * err;
        if err > max_err {
            max_err = err;
        }
    }
    let rms_err = (sq / n).sqrt();
    GridStats {
        num_beats: beats.len(),
        is_constant_bpm: num_tempo_changes == 0 && max_err <= 15.0,
        median_bpm,
        bpm_min,
        bpm_max,
        bpm_std,
        num_tempo_changes,
        rms_phase_residual_ms: rms_err,
        max_phase_residual_ms: max_err,
        has_downbeats: beats.iter().any(|b| b.beat_number == 1),
    }
}
