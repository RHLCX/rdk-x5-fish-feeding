"""Capture LST-DH hydrophone UDP data frames and save a 24-bit PCM WAV.

Protocol summary from the vendor document:

  data port: 41000
  data frame: 3-byte header 0x4B5344 ("KSD"), 1-byte frame index,
              1-byte command 0xC1, 960-byte payload, 1-byte checksum
  payload: 320 samples, each sample is signed 24-bit big-endian
  voltage: u = (sample / 2^24) * 10

The WAV keeps the original signed 24-bit PCM samples. That mirrors the vendor
upper-computer output and can be fed to rdk_x5_conversion/wav_to_mel_bin.py.
"""

from __future__ import annotations

import argparse
import json
import socket
import struct
import time
import wave
from pathlib import Path

import numpy as np


HEADER = b"KSD"
COMMAND_DATA = 0xC1
FRAME_LEN = 966
SAMPLES_PER_FRAME = 320
PAYLOAD_OFFSET = 5
PAYLOAD_LEN = SAMPLES_PER_FRAME * 3


def signed24_from_payload(payload: bytes) -> np.ndarray:
    """Decode big-endian signed 24-bit samples into int32."""
    if len(payload) != PAYLOAD_LEN:
        raise ValueError(f"payload length must be {PAYLOAD_LEN}, got {len(payload)}")
    raw = np.frombuffer(payload, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    values = (raw[:, 0] << 16) | (raw[:, 1] << 8) | raw[:, 2]
    values = np.where(values >= (1 << 23), values - (1 << 24), values)
    return values.astype(np.int32)


def int24le_bytes(samples: np.ndarray) -> bytes:
    """Encode int32 samples as little-endian signed 24-bit PCM bytes."""
    clipped = np.clip(samples.astype(np.int32), -(1 << 23), (1 << 23) - 1)
    unsigned = np.where(clipped < 0, clipped + (1 << 24), clipped).astype(np.uint32)
    out = np.empty((unsigned.shape[0], 3), dtype=np.uint8)
    out[:, 0] = unsigned & 0xFF
    out[:, 1] = (unsigned >> 8) & 0xFF
    out[:, 2] = (unsigned >> 16) & 0xFF
    return out.tobytes()


def parse_frame(data: bytes) -> tuple[int, np.ndarray] | None:
    if len(data) != FRAME_LEN:
        return None
    if data[:3] != HEADER or data[4] != COMMAND_DATA:
        return None
    frame_no = data[3]
    payload = data[PAYLOAD_OFFSET : PAYLOAD_OFFSET + PAYLOAD_LEN]
    return frame_no, signed24_from_payload(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture LST-DH UDP frames to WAV")
    parser.add_argument("--bind-ip", default="192.168.133.234", help="local PC adapter IP")
    parser.add_argument("--port", type=int, default=41000, help="hydrophone UDP data port")
    parser.add_argument("--seconds", type=float, default=10.0, help="capture duration")
    parser.add_argument("--sample-rate", type=int, default=256000, help="WAV sample rate")
    parser.add_argument("--output", type=Path, required=True, help="output 24-bit PCM WAV")
    parser.add_argument("--socket-buffer", type=int, default=8 * 1024 * 1024, help="UDP receive buffer")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, args.socket_buffer)
    sock.bind((args.bind_ip, args.port))
    sock.settimeout(0.5)

    packets = 0
    valid_frames = 0
    invalid_frames = 0
    dropped_by_index = 0
    last_frame_no: int | None = None
    sample_chunks: list[np.ndarray] = []
    source_counts: dict[str, int] = {}

    start = time.perf_counter()
    print(f"Capturing {args.seconds:.2f}s from {args.bind_ip}:{args.port} -> {args.output}")
    try:
        while time.perf_counter() - start < args.seconds:
            try:
                data, addr = sock.recvfrom(2048)
            except socket.timeout:
                continue
            packets += 1
            source_key = f"{addr[0]}:{addr[1]}"
            source_counts[source_key] = source_counts.get(source_key, 0) + 1
            parsed = parse_frame(data)
            if parsed is None:
                invalid_frames += 1
                continue
            frame_no, samples = parsed
            if last_frame_no is not None:
                expected = (last_frame_no + 1) & 0xFF
                if frame_no != expected:
                    dropped_by_index += (frame_no - expected) & 0xFF
            last_frame_no = frame_no
            valid_frames += 1
            sample_chunks.append(samples)
    finally:
        sock.close()

    if not sample_chunks:
        raise RuntimeError("No valid LST-DH data frames captured")

    samples_i32 = np.concatenate(sample_chunks)
    with wave.open(str(args.output), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(3)
        wav.setframerate(args.sample_rate)
        wav.writeframes(int24le_bytes(samples_i32))

    voltage = samples_i32.astype(np.float32) / float(1 << 24) * 10.0
    summary = {
        "output": str(args.output),
        "sample_rate": args.sample_rate,
        "duration_sec": samples_i32.size / args.sample_rate,
        "packets": packets,
        "valid_frames": valid_frames,
        "invalid_frames": invalid_frames,
        "dropped_by_index_estimate": dropped_by_index,
        "samples": int(samples_i32.size),
        "source_counts": source_counts,
        "voltage_min": float(voltage.min()),
        "voltage_max": float(voltage.max()),
        "voltage_mean": float(voltage.mean()),
        "voltage_rms": float(np.sqrt(np.mean(voltage * voltage))),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


