"""Run one RDK X5 inference using the latest live hydrophone audio tensor.

Two modes are supported:

1. Sample-video mode, useful when the real camera is not powered on:
   live_audio_f32.bin + local sample video_f32.bin -> RDK X5 .bin

2. RTSP mode, useful when the camera is connected to the board:
   live_audio_f32.bin + board-captured RTSP 8 frames -> RDK X5 .bin

The actual model inference still runs on the RDK X5 via hrt_model_exec.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_AUDIO_BIN = PROJECT_ROOT / "水听器" / "captures" / "live_audio_f32.bin"
DEFAULT_VIDEO_BIN = (
    PROJECT_ROOT
    / "rdk_x5_conversion"
    / "sample_inputs"
    / "2022_6_20_PM_100_medium_013327"
    / "video_f32.bin"
)
DEFAULT_RDK_SINGLE_INFER = PROJECT_ROOT / "rdk_x5_conversion" / "rdk_single_infer.py"
DEFAULT_LIVE_RTSP_SCRIPT = PROJECT_ROOT / "rdk_x5_conversion" / "live_rtsp_av_smoke.py"
DEFAULT_MODEL_BASENAME = "av_cross_attention_opset11_surgery_kl_calib128.bin"
DEFAULT_MODEL_NAME = "av_cross_attention_opset11_surgery_kl_calib128"


def load_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("\"'")
    return values


def run_command(cmd: list[str], timeout: int) -> str:
    completed = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    output = completed.stdout + completed.stderr
    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed ({completed.returncode}): {' '.join(cmd)}\n{output}"
        )
    return output


def extract_json_object(text: str) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"No JSON object found in output:\n{text}")
    return json.loads(text[start : end + 1])


def ssh(target: str, remote_command: str, timeout: int = 60) -> str:
    return run_command(["ssh", target, remote_command], timeout=timeout)


def scp_to(target: str, local_paths: list[Path], remote_dir: str, timeout: int = 60) -> None:
    cmd = ["scp", "-q"] + [str(path) for path in local_paths] + [f"{target}:{remote_dir}/"]
    run_command(cmd, timeout=timeout)


def validate_bin(path: Path, expected_bytes: int, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    actual = path.stat().st_size
    if actual != expected_bytes:
        raise ValueError(f"{label} must be {expected_bytes} bytes, got {actual}: {path}")


def main() -> None:
    env = load_env(PROJECT_ROOT / ".env")
    default_host = env.get("RDK_X5_SSH_TARGET", "rdkx5")
    default_user = env.get("RDK_X5_USER", "sunrise")
    if default_host != "rdkx5" and "@" not in default_host:
        default_target = f"{default_user}@{default_host}"
    else:
        default_target = default_host
    default_project_dir = env.get("RDK_X5_PROJECT_DIR", "/home/sunrise/rdk_x5_fish_feeding")
    model_dir = env.get("RDK_X5_MODEL_DIR", "models/av_fusion").rstrip("/")
    default_model_file = f"{model_dir}/{DEFAULT_MODEL_BASENAME}"

    parser = argparse.ArgumentParser(description="Live hydrophone audio -> RDK X5 inference")
    parser.add_argument("--target", default=default_target, help="SSH target, e.g. rdkx5")
    parser.add_argument("--project-dir", default=default_project_dir)
    parser.add_argument("--audio-bin", type=Path, default=DEFAULT_AUDIO_BIN)
    parser.add_argument("--video-bin", type=Path, default=DEFAULT_VIDEO_BIN)
    parser.add_argument("--rtsp-url", default=None, help="If set, board captures live camera frames")
    parser.add_argument("--model-file", default=default_model_file)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--remote-subdir", default="outputs/live_hydrophone_rdk_infer")
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()

    validate_bin(args.audio_bin, 1 * 1 * 128 * 128 * 4, "audio bin")
    if not args.rtsp_url:
        validate_bin(args.video_bin, 1 * 8 * 3 * 224 * 224 * 4, "video bin")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    project_dir = args.project_dir.rstrip("/")
    remote_run_dir = f"{project_dir}/{args.remote_subdir.strip('/')}/{run_id}"
    print(f"SSH target: {args.target}")
    print(f"Remote run dir: {remote_run_dir}")
    print(f"Audio bin: {args.audio_bin}")
    if args.rtsp_url:
        print("Mode: RTSP live video")
    else:
        print(f"Mode: sample video bin: {args.video_bin}")

    ssh(args.target, f"mkdir -p {shlex.quote(remote_run_dir)}", timeout=20)

    if args.rtsp_url:
        scp_to(args.target, [args.audio_bin, DEFAULT_LIVE_RTSP_SCRIPT], remote_run_dir, timeout=60)
        remote_audio = f"{remote_run_dir}/{args.audio_bin.name}"
        remote_script = f"{remote_run_dir}/{DEFAULT_LIVE_RTSP_SCRIPT.name}"
        remote_command = " ".join(
            [
                "cd",
                shlex.quote(project_dir),
                "&&",
                "python3",
                shlex.quote(remote_script),
                "--rtsp_url",
                shlex.quote(args.rtsp_url),
                "--audio_bin",
                shlex.quote(remote_audio),
                "--output_dir",
                shlex.quote(remote_run_dir),
                "--model_file",
                shlex.quote(args.model_file),
                "--model_name",
                shlex.quote(args.model_name),
            ]
        )
    else:
        scp_to(
            args.target,
            [args.audio_bin, args.video_bin, DEFAULT_RDK_SINGLE_INFER],
            remote_run_dir,
            timeout=60,
        )
        remote_audio = f"{remote_run_dir}/{args.audio_bin.name}"
        remote_video = f"{remote_run_dir}/{args.video_bin.name}"
        remote_script = f"{remote_run_dir}/{DEFAULT_RDK_SINGLE_INFER.name}"
        remote_command = " ".join(
            [
                "cd",
                shlex.quote(project_dir),
                "&&",
                "python3",
                shlex.quote(remote_script),
                "--audio_bin",
                shlex.quote(remote_audio),
                "--video_bin",
                shlex.quote(remote_video),
                "--model_file",
                shlex.quote(args.model_file),
                "--model_name",
                shlex.quote(args.model_name),
                "--dump_dir",
                shlex.quote(f"{remote_run_dir}/dump"),
            ]
        )

    output = ssh(args.target, remote_command, timeout=args.timeout)
    result = extract_json_object(output)
    result["remote_run_dir"] = remote_run_dir
    result["local_audio_bin"] = str(args.audio_bin)
    if not args.rtsp_url:
        result["local_video_bin"] = str(args.video_bin)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


