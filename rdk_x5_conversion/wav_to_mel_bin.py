"""Convert a WAV file to the AV fusion model's audio_f32.bin input.

This script avoids librosa so it can run on the RDK X5 board with numpy,
scipy, and cv2 only. It mirrors the deployment preprocessing:

wav/PCM -> mono float32 -> 16 kHz -> 2 s crop/pad -> Mel dB -> 128x128
-> normalize with training stats -> [1, 1, 128, 128] float32 bin
"""

from __future__ import annotations

import argparse
import json
from math import gcd
from pathlib import Path

import cv2
import numpy as np
from scipy import signal
from scipy.io import wavfile


DEFAULT_MEL_MEAN = -52.248773
DEFAULT_MEL_STD = 13.931017


def hz_to_mel_slaney(freqs):
    freqs = np.asanyarray(freqs)
    f_sp = 200.0 / 3
    mels = freqs / f_sp
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    if freqs.ndim:
        log_t = freqs >= min_log_hz
        mels[log_t] = min_log_mel + np.log(freqs[log_t] / min_log_hz) / logstep
    elif freqs >= min_log_hz:
        mels = min_log_mel + np.log(freqs / min_log_hz) / logstep
    return mels


def mel_to_hz_slaney(mels):
    mels = np.asanyarray(mels)
    f_sp = 200.0 / 3
    freqs = f_sp * mels
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    if mels.ndim:
        log_t = mels >= min_log_mel
        freqs[log_t] = min_log_hz * np.exp(logstep * (mels[log_t] - min_log_mel))
    elif mels >= min_log_mel:
        freqs = min_log_hz * np.exp(logstep * (mels - min_log_mel))
    return freqs


def build_mel_filterbank(sample_rate: int, n_fft: int, n_mels: int) -> np.ndarray:
    fft_freqs = np.linspace(0, sample_rate / 2, 1 + n_fft // 2)
    mel_points = np.linspace(
        hz_to_mel_slaney(0.0),
        hz_to_mel_slaney(sample_rate / 2),
        n_mels + 2,
    )
    mel_freqs = mel_to_hz_slaney(mel_points)
    fdiff = np.diff(mel_freqs)
    ramps = mel_freqs[:, np.newaxis] - fft_freqs[np.newaxis, :]
    weights = np.zeros((n_mels, len(fft_freqs)), dtype=np.float32)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_freqs[2:n_mels + 2] - mel_freqs[:n_mels])
    weights *= enorm[:, np.newaxis]
    return weights


def power_to_db_like_librosa(power: np.ndarray, top_db: float = 80.0) -> np.ndarray:
    amin = 1e-10
    power = np.maximum(amin, power)
    ref_value = max(amin, float(np.max(power)))
    log_spec = 10.0 * np.log10(power)
    log_spec -= 10.0 * np.log10(ref_value)
    if top_db is not None:
        log_spec = np.maximum(log_spec, float(np.max(log_spec)) - top_db)
    return log_spec.astype(np.float32)


def load_wav_mono(path: Path, sample_rate: int) -> tuple[np.ndarray, int]:
    sr, waveform = wavfile.read(str(path))
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    if np.issubdtype(waveform.dtype, np.integer):
        max_abs = max(abs(np.iinfo(waveform.dtype).min), np.iinfo(waveform.dtype).max)
        waveform = waveform.astype(np.float32) / float(max_abs)
    else:
        waveform = waveform.astype(np.float32)
    if sr != sample_rate:
        divisor = gcd(int(sr), int(sample_rate))
        waveform = signal.resample_poly(waveform, sample_rate // divisor, sr // divisor).astype(np.float32)
        sr = sample_rate
    return waveform, sr


def wav_to_mel_bin(
    wav_path: Path,
    output_path: Path,
    sample_rate: int,
    audio_duration: float,
    n_fft: int,
    hop_length: int,
    n_mels: int,
    mel_size: int,
    mel_mean: float,
    mel_std: float,
) -> dict:
    waveform, sr = load_wav_mono(wav_path, sample_rate=sample_rate)
    target_samples = int(sample_rate * audio_duration)
    if waveform.shape[0] > target_samples:
        waveform = waveform[:target_samples]
    elif waveform.shape[0] < target_samples:
        waveform = np.pad(waveform, (0, target_samples - waveform.shape[0]), mode="constant")

    pad = n_fft // 2
    padded = np.pad(waveform, (pad, pad), mode="constant")
    if padded.shape[0] < n_fft:
        padded = np.pad(padded, (0, n_fft - padded.shape[0]), mode="constant")

    n_frames = 1 + (padded.shape[0] - n_fft) // hop_length
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames, n_fft),
        strides=(hop_length * padded.strides[0], padded.strides[0]),
    )
    window = signal.get_window("hann", n_fft, fftbins=True).astype(np.float32)
    spectrum = np.fft.rfft(frames * window[np.newaxis, :], n=n_fft, axis=1)
    power = (np.abs(spectrum) ** 2).T.astype(np.float32)
    mel_basis = build_mel_filterbank(sample_rate=sr, n_fft=n_fft, n_mels=n_mels)
    mel_power = np.maximum(1e-10, np.dot(mel_basis, power))
    mel_db = power_to_db_like_librosa(mel_power)
    mel_resized = cv2.resize(mel_db, (mel_size, mel_size), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    mel_norm = (mel_resized - mel_mean) / (mel_std + 1e-8)
    audio = mel_norm[np.newaxis, np.newaxis, :, :].astype(np.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    audio.tofile(output_path)
    return {
        "wav_path": str(wav_path),
        "output_path": str(output_path),
        "shape": list(audio.shape),
        "bytes": output_path.stat().st_size,
        "sample_rate": sr,
        "duration_sec": audio_duration,
        "mel_mean_used": mel_mean,
        "mel_std_used": mel_std,
        "audio_min": float(audio.min()),
        "audio_max": float(audio.max()),
        "audio_mean": float(audio.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert WAV to model audio bin")
    parser.add_argument("--wav_path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--audio_duration", type=float, default=2.0)
    parser.add_argument("--n_fft", type=int, default=1024)
    parser.add_argument("--hop_length", type=int, default=256)
    parser.add_argument("--n_mels", type=int, default=128)
    parser.add_argument("--mel_size", type=int, default=128)
    parser.add_argument("--mel_mean", type=float, default=DEFAULT_MEL_MEAN)
    parser.add_argument("--mel_std", type=float, default=DEFAULT_MEL_STD)
    args = parser.parse_args()

    summary = wav_to_mel_bin(
        wav_path=args.wav_path,
        output_path=args.output,
        sample_rate=args.sample_rate,
        audio_duration=args.audio_duration,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        n_mels=args.n_mels,
        mel_size=args.mel_size,
        mel_mean=args.mel_mean,
        mel_std=args.mel_std,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


