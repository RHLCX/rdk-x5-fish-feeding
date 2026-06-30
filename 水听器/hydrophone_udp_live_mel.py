"""Create rolling Mel model inputs from the LST-DH UDP hydrophone stream.

This is the live-audio bridge for the AV fusion model:

  UDP frames -> signed 24-bit samples -> rolling 2 s window
  -> resample to 16 kHz -> Mel dB -> [1, 1, 128, 128] float32 bin

The preprocessing intentionally mirrors rdk_x5_conversion/wav_to_mel_bin.py.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
import wave
from collections import deque
from math import gcd
from pathlib import Path

import cv2
import numpy as np
from scipy import signal


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(PROJECT_ROOT))

from hydrophone_udp_to_wav import int24le_bytes, parse_frame  # noqa: E402
from rdk_x5_conversion.wav_to_mel_bin import (  # noqa: E402
    DEFAULT_MEL_MEAN,
    DEFAULT_MEL_STD,
    build_mel_filterbank,
    power_to_db_like_librosa,
)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def save_int24_wav(path: Path, samples_i32: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with wave.open(str(tmp), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(3)
        wav.setframerate(sample_rate)
        wav.writeframes(int24le_bytes(samples_i32))
    tmp.replace(path)


class RollingSampleBuffer:
    def __init__(self, max_samples: int):
        self.max_samples = int(max_samples)
        self._chunks: deque[np.ndarray] = deque()
        self._samples = 0

    @property
    def samples(self) -> int:
        return self._samples

    def append(self, chunk: np.ndarray) -> None:
        if chunk.size == 0:
            return
        self._chunks.append(chunk.astype(np.int32, copy=False))
        self._samples += int(chunk.size)
        while self._samples > self.max_samples and self._chunks:
            extra = self._samples - self.max_samples
            left = self._chunks[0]
            if left.size <= extra:
                self._samples -= int(left.size)
                self._chunks.popleft()
            else:
                self._chunks[0] = left[int(extra) :]
                self._samples -= int(extra)
                break

    def ready(self) -> bool:
        return self._samples >= self.max_samples

    def latest(self) -> np.ndarray:
        if not self._chunks:
            return np.empty((0,), dtype=np.int32)
        data = np.concatenate(list(self._chunks))
        if data.size > self.max_samples:
            data = data[-self.max_samples :]
        return data.astype(np.int32, copy=False)


def samples_to_audio_tensor(
    samples_i32: np.ndarray,
    input_sample_rate: int,
    target_sample_rate: int,
    audio_duration: float,
    n_fft: int,
    hop_length: int,
    n_mels: int,
    mel_size: int,
    mel_mean: float,
    mel_std: float,
) -> np.ndarray:
    waveform = samples_i32.astype(np.float32) / float(1 << 23)
    target_samples = int(target_sample_rate * audio_duration)

    if input_sample_rate != target_sample_rate:
        divisor = gcd(int(input_sample_rate), int(target_sample_rate))
        waveform = signal.resample_poly(
            waveform,
            target_sample_rate // divisor,
            input_sample_rate // divisor,
        ).astype(np.float32)

    if waveform.shape[0] > target_samples:
        waveform = waveform[-target_samples:]
    elif waveform.shape[0] < target_samples:
        waveform = np.pad(waveform, (target_samples - waveform.shape[0], 0), mode="constant")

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
    mel_basis = build_mel_filterbank(
        sample_rate=target_sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
    )
    mel_power = np.maximum(1e-10, np.dot(mel_basis, power))
    mel_db = power_to_db_like_librosa(mel_power)
    mel_resized = cv2.resize(
        mel_db,
        (mel_size, mel_size),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.float32)
    mel_norm = (mel_resized - mel_mean) / (mel_std + 1e-8)
    return mel_norm[np.newaxis, np.newaxis, :, :].astype(np.float32)


def make_socket(bind_ip: str, port: int, socket_buffer: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, socket_buffer)
    sock.bind((bind_ip, port))
    sock.settimeout(0.2)
    return sock


def main() -> None:
    parser = argparse.ArgumentParser(description="LST-DH live UDP to rolling Mel bin")
    parser.add_argument("--bind-ip", default="192.168.133.234", help="local adapter IP")
    parser.add_argument("--port", type=int, default=41000, help="hydrophone UDP data port")
    parser.add_argument("--input-sample-rate", type=int, default=256000)
    parser.add_argument("--target-sample-rate", type=int, default=16000)
    parser.add_argument("--window-sec", type=float, default=2.0)
    parser.add_argument("--emit-interval", type=float, default=1.0)
    parser.add_argument("--seconds", type=float, default=10.0, help="0 means run forever")
    parser.add_argument("--max-windows", type=int, default=0, help="0 means no limit")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR / "captures" / "live_audio_windows",
    )
    parser.add_argument(
        "--latest-output",
        type=Path,
        default=SCRIPT_DIR / "captures" / "live_audio_f32.bin",
    )
    parser.add_argument("--prefix", default="live_hydrophone")
    parser.add_argument("--save-window-wav", action="store_true")
    parser.add_argument("--n-fft", type=int, default=1024)
    parser.add_argument("--hop-length", type=int, default=256)
    parser.add_argument("--n-mels", type=int, default=128)
    parser.add_argument("--mel-size", type=int, default=128)
    parser.add_argument("--mel-mean", type=float, default=DEFAULT_MEL_MEAN)
    parser.add_argument("--mel-std", type=float, default=DEFAULT_MEL_STD)
    parser.add_argument("--socket-buffer", type=int, default=8 * 1024 * 1024)
    args = parser.parse_args()

    max_samples = int(args.input_sample_rate * args.window_sec)
    rolling = RollingSampleBuffer(max_samples=max_samples)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.latest_output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / f"{args.prefix}_summary.jsonl"

    sock = make_socket(args.bind_ip, args.port, args.socket_buffer)
    started = time.perf_counter()
    next_emit = started + args.window_sec
    packets = 0
    valid_frames = 0
    invalid_frames = 0
    dropped_by_index = 0
    last_frame_no: int | None = None
    window_index = 0
    source_counts: dict[str, int] = {}

    print(
        f"Listening on {args.bind_ip}:{args.port}; "
        f"window={args.window_sec:.2f}s emit_interval={args.emit_interval:.2f}s"
    )
    print(f"Latest output: {args.latest_output}")
    print(f"Window outputs: {args.output_dir}")

    try:
        while True:
            now = time.perf_counter()
            if args.seconds > 0 and now - started >= args.seconds:
                break
            if args.max_windows > 0 and window_index >= args.max_windows:
                break

            try:
                data, addr = sock.recvfrom(2048)
            except socket.timeout:
                data = None
                addr = None

            if data is not None and addr is not None:
                packets += 1
                source_key = f"{addr[0]}:{addr[1]}"
                source_counts[source_key] = source_counts.get(source_key, 0) + 1
                parsed = parse_frame(data)
                if parsed is None:
                    invalid_frames += 1
                else:
                    frame_no, samples = parsed
                    if last_frame_no is not None:
                        expected = (last_frame_no + 1) & 0xFF
                        if frame_no != expected:
                            dropped_by_index += (frame_no - expected) & 0xFF
                    last_frame_no = frame_no
                    valid_frames += 1
                    rolling.append(samples)

            now = time.perf_counter()
            if rolling.ready() and now >= next_emit:
                raw_window = rolling.latest()
                audio = samples_to_audio_tensor(
                    samples_i32=raw_window,
                    input_sample_rate=args.input_sample_rate,
                    target_sample_rate=args.target_sample_rate,
                    audio_duration=args.window_sec,
                    n_fft=args.n_fft,
                    hop_length=args.hop_length,
                    n_mels=args.n_mels,
                    mel_size=args.mel_size,
                    mel_mean=args.mel_mean,
                    mel_std=args.mel_std,
                )
                window_index += 1
                window_bin = args.output_dir / f"{args.prefix}_{window_index:04d}_audio_f32.bin"
                payload = audio.tobytes()
                atomic_write_bytes(window_bin, payload)
                atomic_write_bytes(args.latest_output, payload)

                voltage = raw_window.astype(np.float32) / float(1 << 24) * 10.0
                record = {
                    "window_index": window_index,
                    "time_sec": time.time(),
                    "window_bin": str(window_bin),
                    "latest_output": str(args.latest_output),
                    "shape": list(audio.shape),
                    "bytes": window_bin.stat().st_size,
                    "raw_samples": int(raw_window.size),
                    "raw_duration_sec": raw_window.size / args.input_sample_rate,
                    "packets": packets,
                    "valid_frames": valid_frames,
                    "invalid_frames": invalid_frames,
                    "dropped_by_index_estimate": dropped_by_index,
                    "source_counts": source_counts,
                    "voltage_rms": float(np.sqrt(np.mean(voltage * voltage))),
                    "audio_min": float(audio.min()),
                    "audio_max": float(audio.max()),
                    "audio_mean": float(audio.mean()),
                    "audio_std": float(audio.std()),
                }
                if args.save_window_wav:
                    wav_path = args.output_dir / f"{args.prefix}_{window_index:04d}.wav"
                    save_int24_wav(wav_path, raw_window, args.input_sample_rate)
                    record["window_wav"] = str(wav_path)

                with summary_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(json.dumps(record, ensure_ascii=False))
                next_emit = now + args.emit_interval
    finally:
        sock.close()

    final_summary = {
        "packets": packets,
        "valid_frames": valid_frames,
        "invalid_frames": invalid_frames,
        "dropped_by_index_estimate": dropped_by_index,
        "windows": window_index,
        "latest_output": str(args.latest_output),
        "summary_path": str(summary_path),
    }
    print(json.dumps(final_summary, ensure_ascii=False, indent=2))
    if window_index == 0:
        raise RuntimeError(
            "No rolling Mel window was emitted. Make sure the QT upper-computer "
            "is connected or the hydrophone is streaming to this adapter."
        )


if __name__ == "__main__":
    main()


