"""Audio I/O and the normalization applied identically to every condition."""

from __future__ import annotations

import numpy as np
import pyloudnorm
import soundfile as sf
import torch
import torchaudio.functional as AF

TARGET_SR = 16_000
TARGET_LUFS = -23.0
PEAK_LIMIT = 0.99
EDGE_TRIM_MS = 10  # removes codec edge effects (e.g. the DAC decoder lead) from every condition alike


def load_mono(path, sr: int | None = None) -> tuple[torch.Tensor, int]:
    """Load audio as mono float32 [samples], optionally resampled to ``sr``."""
    data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = torch.from_numpy(data.mean(axis=1))
    if sr is not None and sr != file_sr:
        wav = resample(wav, file_sr, sr)
        file_sr = sr
    return wav, file_sr


def resample(wav: torch.Tensor, orig_sr: int, new_sr: int) -> torch.Tensor:
    if orig_sr == new_sr:
        return wav
    return AF.resample(wav, orig_sr, new_sr)


def loudness_normalize(wav: torch.Tensor, sr: int, target_lufs: float = TARGET_LUFS) -> torch.Tensor:
    """Normalize integrated loudness (ITU-R BS.1770) and limit peaks to avoid clipping."""
    x = wav.numpy().astype(np.float64)
    meter = pyloudnorm.Meter(sr)
    try:
        lufs = meter.integrated_loudness(x)
    except ValueError:  # shorter than one 400 ms block
        lufs = float("-inf")
    if np.isfinite(lufs):
        x = x * 10 ** ((target_lufs - lufs) / 20)
    peak = np.abs(x).max()
    if peak > PEAK_LIMIT:
        x = x * (PEAK_LIMIT / peak)
    return torch.from_numpy(x.astype(np.float32))


def to_detector_input(wav: torch.Tensor, sr: int, length: int | None = None) -> torch.Tensor:
    """The common final step for every condition: resample to 16 kHz, trim both edges, loudness-normalize.

    ``length`` (samples at 16 kHz, before trimming) crops or pads the resampled audio, so that conditions
    resampled along different paths (e.g. 48 -> 24 -> 16 kHz vs 48 -> 16 kHz) end up the same length."""
    wav = resample(wav, sr, TARGET_SR)
    if length is not None:
        wav = wav[:length] if wav.numel() >= length else torch.nn.functional.pad(wav, (0, length - wav.numel()))
    edge = TARGET_SR * EDGE_TRIM_MS // 1000
    return loudness_normalize(wav[edge:-edge], TARGET_SR)


def save(path, wav: torch.Tensor, sr: int = TARGET_SR) -> None:
    sf.write(str(path), wav.numpy(), sr, subtype="PCM_16")
