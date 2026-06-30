"""Run one AV fusion inference on RDK X5 and print JSON.

This script is intended to run on the board. It wraps hrt_model_exec for the
upper-computer demo:

audio_f32.bin + video_f32.bin -> calibrated .bin -> logits/probs/pred JSON
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
from pathlib import Path


LABEL_NAMES = ["none", "weak", "medium", "strong"]
DEFAULT_MODEL_FILE = (
    "models/av_fusion/av_cross_attention_opset11_surgery_kl_calib128.bin"
)
DEFAULT_MODEL_NAME = "av_cross_attention_opset11_surgery_kl_calib128"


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


def run_infer(
    model_file: str,
    model_name: str,
    audio_bin: Path,
    video_bin: Path,
    dump_dir: Path,
) -> dict:
    if not audio_bin.exists():
        raise FileNotFoundError(f"audio bin not found: {audio_bin}")
    if not video_bin.exists():
        raise FileNotFoundError(f"video bin not found: {video_bin}")

    if dump_dir.exists():
        shutil.rmtree(dump_dir)
    dump_dir.mkdir(parents=True, exist_ok=True)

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
        "txt",
        "--dump_path",
        str(dump_dir),
    ]
    completed = subprocess.run(cmd, check=True, capture_output=True, text=True)
    output = completed.stdout + completed.stderr

    logits = read_logits(dump_dir / "model_infer_output_0_logits.txt")
    probs = softmax(logits)
    pred = max(range(len(logits)), key=lambda index: logits[index])
    infer_ms = parse_infer_ms(output)

    for large_dump in dump_dir.glob("model_infer_input_*.txt"):
        large_dump.unlink(missing_ok=True)

    return {
        "model_file": model_file,
        "model_name": model_name,
        "audio_bin": str(audio_bin),
        "video_bin": str(video_bin),
        "pred": pred,
        "pred_name": LABEL_NAMES[pred],
        "confidence": probs[pred],
        "probs": probs,
        "logits": logits,
        "infer_ms": infer_ms,
        "backend": "RDK X5 BPU",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one AV fusion bin inference")
    parser.add_argument("--audio_bin", type=Path, required=True)
    parser.add_argument("--video_bin", type=Path, required=True)
    parser.add_argument("--model_file", default=DEFAULT_MODEL_FILE)
    parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--dump_dir", type=Path, default=Path("outputs/upper_computer_infer/dump"))
    args = parser.parse_args()

    result = run_infer(
        model_file=args.model_file,
        model_name=args.model_name,
        audio_bin=args.audio_bin,
        video_bin=args.video_bin,
        dump_dir=args.dump_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


