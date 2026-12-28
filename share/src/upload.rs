//! Cloudflare-safe chunked tar(.gz) packaging & HTTP PUT upload to copyparty.

use std::fs::{self, File};
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use flate2::Compression;
use flate2::write::GzEncoder;
use serde::Serialize;
use sha2::{Digest, Sha256};

/// Target chunk size safely below Cloudflare's 100 MB single-request limit.
pub const DEFAULT_CHUNK_MB: usize = 64;

#[derive(Debug, Clone, Serialize)]
pub struct UploadedPart {
    pub filename: String,
    pub bytes: usize,
    pub sha256: String,
    pub items: usize,
}

#[derive(Debug, Serialize)]
pub struct DoneManifest {
    pub tool_version: String,
    pub contributor: String,
    pub session_id: String,
    pub payload_mode: String,
    pub total_tracks: usize,
    pub failed_tracks: usize,
    pub parts: Vec<UploadedPart>,
}

pub enum Destination {
    Copyparty {
        base_url: String,
        password: Option<String>,
        session_id: String,
    },
    LocalDir(PathBuf),
}

impl Destination {
    pub fn send_bytes(&self, filename: &str, data: &[u8]) -> Result<()> {
        match self {
            Destination::LocalDir(dir) => {
                fs::create_dir_all(dir)?;
                let dst = dir.join(filename);
                fs::write(&dst, data).with_context(|| format!("write {}", dst.display()))?;
                Ok(())
            }
            Destination::Copyparty {
                base_url,
                password,
                session_id,
            } => {
                let base = base_url.trim_end_matches('/');
                let url = format!("{base}/{session_id}/{filename}");
                put_with_retry(&url, password.as_deref(), data)
            }
        }
    }
}

fn put_with_retry(url: &str, password: Option<&str>, data: &[u8]) -> Result<()> {
    let mut last_err = None;
    for attempt in 1..=4 {
        let mut req = ureq::put(url).header("Content-Type", "application/octet-stream");
        if let Some(pw) = password {
            req = req.header("PW", pw);
        }
        match req.send(data) {
            Ok(resp) if resp.status().as_u16() < 300 => return Ok(()),
            Ok(resp) => {
                last_err = Some(anyhow::anyhow!(
                    "HTTP {} uploading {url}",
                    resp.status().as_u16()
                ));
            }
            Err(e) => {
                last_err = Some(anyhow::anyhow!("network error uploading {url}: {e}"));
            }
        }
        if attempt < 4 {
            let wait = Duration::from_secs(2u64.pow(attempt as u32));
            eprintln!("  retrying {url} in {}s (attempt {attempt}/4)...", wait.as_secs());
            thread::sleep(wait);
        }
    }
    Err(last_err.unwrap())
}

pub struct ChunkedArchiver<'a> {
    dest: &'a Destination,
    compress_gzip: bool,
    max_chunk_bytes: usize,
    part_idx: usize,
    cur_items: Vec<(String, Vec<u8>)>,
    cur_raw_bytes: usize,
    pub uploaded_parts: Vec<UploadedPart>,
}

impl<'a> ChunkedArchiver<'a> {
    pub fn new(dest: &'a Destination, compress_gzip: bool, chunk_mb: usize) -> Self {
        Self {
            dest,
            compress_gzip,
            max_chunk_bytes: chunk_mb.clamp(8, 85) * 1024 * 1024,
            part_idx: 0,
            cur_items: Vec::new(),
            cur_raw_bytes: 0,
            uploaded_parts: Vec::new(),
        }
    }

    pub fn add_bytes(&mut self, archive_path: String, data: Vec<u8>) -> Result<()> {
        // If a single raw audio file exceeds the chunk cap (e.g. a 10-min 24-bit WAV),
        // split it cleanly into sub-parts so Cloudflare's 100 MB limit is never hit.
        if data.len() > self.max_chunk_bytes {
            self.flush()?;
            let sub_cap = self.max_chunk_bytes.saturating_sub(2 * 1024 * 1024);
            for (i, slice) in data.chunks(sub_cap).enumerate() {
                let split_name = format!("{archive_path}.part{i:03}");
                self.cur_items.push((split_name, slice.to_vec()));
                self.cur_raw_bytes += slice.len();
                self.flush()?;
            }
            return Ok(());
        }

        if !self.cur_items.is_empty() && self.cur_raw_bytes + data.len() > self.max_chunk_bytes {
            self.flush()?;
        }
        self.cur_raw_bytes += data.len();
        self.cur_items.push((archive_path, data));
        Ok(())
    }

    pub fn add_file(&mut self, archive_path: String, disk_path: &Path) -> Result<()> {
        let mut f = File::open(disk_path)?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)?;
        self.add_bytes(archive_path, buf)
    }

    pub fn flush(&mut self) -> Result<()> {
        if self.cur_items.is_empty() {
            return Ok(());
        }
        self.part_idx += 1;
        let items = std::mem::take(&mut self.cur_items);
        self.cur_raw_bytes = 0;
        let item_count = items.len();

        let (filename, payload) = if self.compress_gzip {
            let enc = GzEncoder::new(Vec::new(), Compression::fast());
            let mut tar = tar::Builder::new(enc);
            for (path, bytes) in &items {
                append_tar_entry(&mut tar, path, bytes)?;
            }
            let enc = tar.into_inner()?;
            let gz_bytes = enc.finish()?;
            (format!("part-{:04}.tar.gz", self.part_idx), gz_bytes)
        } else {
            let mut tar = tar::Builder::new(Vec::new());
            for (path, bytes) in &items {
                append_tar_entry(&mut tar, path, bytes)?;
            }
            let raw_bytes = tar.into_inner()?;
            (format!("part-{:04}.tar", self.part_idx), raw_bytes)
        };

        let sha = sha256_hex(&payload);
        let mb = payload.len() as f64 / (1024.0 * 1024.0);
        eprintln!(
            "  uploading {filename} ({mb:.1} MB, {item_count} file(s))..."
        );
        self.dest.send_bytes(&filename, &payload)?;
        self.uploaded_parts.push(UploadedPart {
            filename,
            bytes: payload.len(),
            sha256: sha,
            items: item_count,
        });
        Ok(())
    }
}

fn append_tar_entry<W: Write>(tar: &mut tar::Builder<W>, path: &str, data: &[u8]) -> Result<()> {
    let mut header = tar::Header::new_gnu();
    header.set_size(data.len() as u64);
    header.set_mode(0o644);
    header.set_cksum();
    tar.append_data(&mut header, path, Cursor::new(data))?;
    Ok(())
}

pub fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

pub fn sanitize_handle(raw: &str) -> Result<String> {
    let clean: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' })
        .collect();
    let clean = clean.trim_matches('-').to_string();
    if clean.is_empty() {
        bail!("contributor handle must contain at least one letter or digit");
    }
    Ok(clean)
}
