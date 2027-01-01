"""Audio decoding, loudness normalization, and 2-channel multi-res 50 FPS log-mel extraction."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from phaseit.constants import (
    FMAX_HZ,
    FMIN_HZ,
    HOP_LENGTH,
    N_FFT_HARM,
    N_FFT_PERC,
    N_MELS,
    SAMPLE_RATE,
    TARGET_RMS_DB,
)


def decode_audio(
    path: str | Path,
    sr: int = SAMPLE_RATE,
    backend: str = "ffmpeg",
    offset_ms: float = 0.0,
) -> np.ndarray:
    """Decode any audio file to mono float32 at `sr` Hz.

    Supports:
    - `ffmpeg`: cross-platform, handles FLAC/WAV/AIFF/MP3/M4A/AAC/ALAC.
    - `coreaudio`: macOS `afconvert` (matches Rekordbox's CoreAudio MP3/AAC priming
      delay on macOS).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")

    if backend == "coreaudio":
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            cmd = [
                "afconvert",
                "-f", "WAVE",
                "-d", f"LEF32@{sr}",
                "-c", "1",
                str(p),
                tmp.name,
            ]
            res = subprocess.run(cmd, capture_output=True, check=False)
            if res.returncode != 0:
                raise RuntimeError(f"afconvert failed on {p}: {res.stderr.decode(errors='ignore')}")
            audio, _ = sf.read(tmp.name, dtype="float32", always_2d=False)
    elif backend == "ffmpeg":
        cmd = [
            "ffmpeg",
            "-v", "error",
            "-nostdin",
            "-i", str(p),
            "-ac", "1",
            "-ar", str(sr),
            "-f", "f32le",
            "pipe:1",
        ]
        res = subprocess.run(cmd, capture_output=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg failed on {p}: {res.stderr.decode(errors='ignore')}")
        audio = np.frombuffer(res.stdout, dtype=np.float32).copy()
    else:
        raise ValueError(f"Unknown decode backend: {backend}")

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if abs(offset_ms) > 0.1:
        shift = int(round(offset_ms * sr / 1000.0))
        if shift > 0:
            audio = np.pad(audio, (shift, 0))[: len(audio)]
        elif shift < 0:
            s = -shift
            audio = np.pad(audio[s:], (0, min(s, len(audio))))

    return audio.astype(np.float32, copy=False)


def normalize_waveform(audio: np.ndarray, target_rms_db: float = TARGET_RMS_DB) -> np.ndarray:
    """Normalize active-region RMS loudness to `target_rms_db` with gentle peak protection."""
    if audio.size == 0:
        return audio.astype(np.float32)

    # Measure RMS over non-silent frames (above -45 dB relative to peak) so long
    # silent intros/outros don't skew normalization.
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-6:
        return np.zeros_like(audio, dtype=np.float32)

    thresh = peak * 10.0 ** (-45.0 / 20.0)
    active = audio[np.abs(audio) >= thresh]
    rms = float(np.sqrt(np.mean(active.astype(np.float64) ** 2))) if active.size > 0 else peak
    target_rms = 10.0 ** (target_rms_db / 20.0)
    gain = min(target_rms / max(rms, 1e-6), 30.0)

    out = audio.astype(np.float32) * gain
    # Soft-limit extreme peaks above 0.98 without distorting normal transients
    out = np.where(np.abs(out) > 0.98, np.sign(out) * (0.98 + 0.02 * np.tanh((np.abs(out) - 0.98) / 0.02)), out)
    return out.astype(np.float32, copy=False)


def extract_multires_mel(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    hop_length: int = HOP_LENGTH,
    n_mels: int = N_MELS,
    n_fft_harm: int = N_FFT_HARM,
    n_fft_perc: int = N_FFT_PERC,
) -> np.ndarray:
    """Extract aligned 2-channel 50 FPS log-mel spectrogram `(2, n_mels, T)`.

    - Channel 0 (`n_fft=2048`): harmonic & bass frequency precision for bar/phrase phase.
    - Channel 1 (`n_fft=256`): ~5.8 ms transient precision for sub-ms beat localization.
    """
    norm = normalize_waveform(audio)
    if norm.size < n_fft_harm:
        norm = np.pad(norm, (0, n_fft_harm - norm.size))

    mel_harm = librosa.feature.melspectrogram(
        y=norm,
        sr=sr,
        n_fft=n_fft_harm,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=FMIN_HZ,
        fmax=FMAX_HZ,
        power=1.0,
        center=True,
    )
    mel_perc = librosa.feature.melspectrogram(
        y=norm,
        sr=sr,
        n_fft=n_fft_perc,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=FMIN_HZ,
        fmax=FMAX_HZ,
        power=1.0,
        center=True,
    )
    t_min = min(mel_harm.shape[1], mel_perc.shape[1])
    stacked = np.stack([mel_harm[:, :t_min], mel_perc[:, :t_min]], axis=0)
    # log1p(1000 * x) is numerically smooth near silence and preserves dynamic range
    log_mel = np.log1p(1000.0 * np.maximum(stacked, 0.0))
    return log_mel.astype(np.float32)
