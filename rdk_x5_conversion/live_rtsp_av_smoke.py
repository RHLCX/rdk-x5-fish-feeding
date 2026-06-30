"""RDK X5 live RTSP -> AV fusion smoke test.

This board-side script verifies the first real-time input link:

RTSP camera stream -> sample 8 frames -> video_f32.bin -> hrt_model_exec

Audio is still a placeholder in this smoke test. Pass --audio_bin to reuse a
preprocessed audio tensor, or omit it to use zeros. The classification result is
therefore not a real feeding-intensity decision yet.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np


LABEL_NAMES = ["none", "weak", "medium", "strong"]


def softmax(values: list[float]) -> list[float]:
    top = max(values)
    exp_values = [math.exp(value - top) for value in values]
    total = sum(exp_values)
    return [value / total for value in exp_values]


def parse_infer_ms(output: str) -> float | None:
    match = re.search(r"Infer time:\s*([0-9.]+)\s*ms", output)
    if not match:
        return None
    return float(match.group(1))


def read_logits(path: Path) -> list[float]:
    values = [float(part) for part in path.read_text(encoding="utf-8").split()]
    if len(values) != 4:
        raise ValueError(f"Expected 4 logits in {path}, got {len(values)}")
    return values


def read_logits_bin(path: Path) -> list[float]:
    values = np.fromfile(path, dtype=np.float32).reshape(-1)
    if values.size != 4:
        raise ValueError(f"Expected 4 logits in {path}, got {values.size}")
    return [float(value) for value in values.tolist()]


def capture_rtsp_frames(
    rtsp_url: str,
    buffer_frames: int,
    timeout_sec: float,
) -> tuple[list[np.ndarray], float]:
    os.environ.setdefault(
        "OPENCV_FFMPEG_CAPTURE_OPTIONS",
        "rtsp_transport;tcp|stimeout;5000000",
    )
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError("Could not open RTSP stream")

    frames: list[np.ndarray] = []
    started = time.time()
    while len(frames) < buffer_frames and (time.time() - started) < timeout_sec:
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
        else:
            time.sleep(0.02)
    cap.release()

    elapsed = time.time() - started
    if not frames:
        raise RuntimeError("No frames were captured from RTSP stream")
    return frames, elapsed


def frames_to_video_bin(
    frames_bgr: list[np.ndarray],
    output_path: Path,
    num_frames: int,
    image_size: int,
) -> dict:
    if len(frames_bgr) < num_frames:
        indices = np.linspace(0, len(frames_bgr) - 1, num_frames, dtype=int)
    else:
        indices = np.linspace(0, len(frames_bgr) - 1, num_frames, dtype=int)

    selected = []
    for index in indices:
        frame_bgr = frames_bgr[int(index)]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb = cv2.resize(frame_rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
        selected.append(frame_rgb.astype(np.float32) / 255.0)

    video = np.stack(selected, axis=0)
    video = np.transpose(video, (0, 3, 1, 2))[np.newaxis, ...].astype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    video.tofile(output_path)
    return {
        "shape": list(video.shape),
        "dtype": str(video.dtype),
        "min": float(video.min()),
        "max": float(video.max()),
        "mean": float(video.mean()),
        "selected_indices": [int(i) for i in indices.tolist()],
    }


def prepare_audio_bin(audio_path: Path, source_audio_bin: str | None) -> dict:
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    if source_audio_bin:
        source = Path(source_audio_bin)
        shutil.copyfile(source, audio_path)
        mode = "copied"
        source_text = str(source)
    else:
        audio = np.zeros((1, 1, 128, 128), dtype=np.float32)
        audio.tofile(audio_path)
        mode = "zeros"
        source_text = None
    return {
        "mode": mode,
        "source": source_text,
        "shape": [1, 1, 128, 128],
        "bytes": audio_path.stat().st_size,
    }


def run_hrt(
    model_file: str,
    model_name: str,
    audio_bin: Path,
    video_bin: Path,
    dump_dir: Path,
    dump_format: str = "bin",
) -> tuple[list[float], float | None, str]:
    if dump_format not in {"bin", "txt"}:
        raise ValueError("dump_format must be 'bin' or 'txt'")
    if dump_dir.exists():
        shutil.rmtree(dump_dir)
    dump_dir.mkdir(parents=True)

    cmd = [
        "hrt_model_exec",
        "infer",
        "--model_file",
        model_file,
        "--model_name",
        model_name,
        "--input_file",
        f"{audio_bin},{video_bin}",
        "--enable_dump",
        "true",
        "--dump_format",
        dump_format,
        "--dump_path",
        str(dump_dir),
    ]
    completed = subprocess.run(cmd, check=True, capture_output=True, text=True)
    output = completed.stdout + completed.stderr
    if dump_format == "bin":
        logits = read_logits_bin(dump_dir / "model_infer_output_0_logits.bin")
    else:
        logits = read_logits(dump_dir / "model_infer_output_0_logits.txt")
    infer_ms = parse_infer_ms(output)

    for large_dump in list(dump_dir.glob("model_infer_input_*.txt")) + list(dump_dir.glob("model_infer_input_*.bin")):
        large_dump.unlink(missing_ok=True)

    return logits, infer_ms, output


def main() -> None:
    parser = argparse.ArgumentParser(description="RTSP camera smoke test for AV fusion bin")
    parser.add_argument("--rtsp_url", required=True)
    parser.add_argument("--model_file", default="models/av_fusion/av_cross_attention_opset11_surgery_kl_calib128.bin")
    parser.add_argument("--model_name", default="av_cross_attention_opset11_surgery_kl_calib128")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/live_rtsp_av_smoke"))
    parser.add_argument("--audio_bin", default=None, help="Optional preprocessed [1,1,128,128] float32 audio bin")
    parser.add_argument("--buffer_frames", type=int, default=32)
    parser.add_argument("--num_frames", type=int, default=8)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--timeout_sec", type=float, default=8.0)
    parser.add_argument("--hrt-dump-format", "--hrt_dump_format", choices=["bin", "txt"], default="bin")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    audio_path = args.output_dir / "audio_f32.bin"
    video_path = args.output_dir / "video_f32.bin"
    dump_dir = args.output_dir / "dump"

    frames, capture_sec = capture_rtsp_frames(
        rtsp_url=args.rtsp_url,
        buffer_frames=args.buffer_frames,
        timeout_sec=args.timeout_sec,
    )
    video_info = frames_to_video_bin(
        frames_bgr=frames,
        output_path=video_path,
        num_frames=args.num_frames,
        image_size=args.image_size,
    )
    audio_info = prepare_audio_bin(audio_path=audio_path, source_audio_bin=args.audio_bin)
    logits, infer_ms, _ = run_hrt(
        model_file=args.model_file,
        model_name=args.model_name,
        audio_bin=audio_path,
        video_bin=video_path,
        dump_dir=dump_dir,
        dump_format=args.hrt_dump_format,
    )
    probs = softmax(logits)
    pred = max(range(len(logits)), key=lambda i: logits[i])

    summary = {
        "captured_frames": len(frames),
        "capture_sec": capture_sec,
        "video": video_info,
        "audio": audio_info,
        "model_file": args.model_file,
        "model_name": args.model_name,
        "infer_ms": infer_ms,
        "logits": logits,
        "probs": probs,
        "pred": pred,
        "pred_name": LABEL_NAMES[pred],
        "confidence": probs[pred],
        "note": "Audio is placeholder unless audio.mode is copied from a live preprocessed tensor.",
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


