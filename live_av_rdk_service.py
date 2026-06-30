"""Continuous-ish live AV inference controller for the current lab setup.

Current hardware topology:

  hydrophone -> Windows Ethernet adapter
  camera     -> RDK X5 Ethernet
  inference  -> RDK X5 calibrated .bin

This controller keeps one Windows UDP receiver thread alive for the LST-DH
hydrophone. Each inference cycle takes the latest 2 s audio window, uploads it
to RDK X5, lets the board capture RTSP frames, runs hrt_model_exec, and logs the
result as JSONL.

It is still not the final board-resident service, but it removes the repeated
hydrophone subprocess from live_av_rdk_loop.py and is the cleaner bridge toward
a real continuous system.
"""

from __future__ import annotations

import argparse
import json
import shlex
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
HYDROPHONE_DIR = PROJECT_ROOT / "水听器"
RDK_DIR = PROJECT_ROOT / "rdk_x5_conversion"
sys.path.insert(0, str(HYDROPHONE_DIR))
sys.path.insert(0, str(PROJECT_ROOT))

from hydrophone_udp_to_wav import parse_frame  # noqa: E402
from hydrophone_udp_live_mel import RollingSampleBuffer, atomic_write_bytes, samples_to_audio_tensor  # noqa: E402
from rdk_x5_conversion.wav_to_mel_bin import DEFAULT_MEL_MEAN, DEFAULT_MEL_STD  # noqa: E402


DEFAULT_LIVE_RTSP_SCRIPT = RDK_DIR / "live_rtsp_av_smoke.py"
DEFAULT_AUDIO_BIN = HYDROPHONE_DIR / "captures" / "live_audio_f32.bin"
DEFAULT_LOG_DIR = PROJECT_ROOT / "outputs" / "live_av_rdk_service"
DEFAULT_MODEL_FILE = "/home/sunrise/rdk_x5_fish_feeding/models/av_fusion/av_cross_attention_opset11_surgery_kl_calib128.bin"
DEFAULT_MODEL_NAME = "av_cross_attention_opset11_surgery_kl_calib128"
LABEL_NAMES = ["none", "weak", "medium", "strong"]


def run_command(cmd: list[str], timeout: int) -> str:
    completed = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    output = completed.stdout + completed.stderr
    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed ({completed.returncode}): {' '.join(cmd)}\n{output}"
        )
    return output


def extract_json_object(text: str, required_key: str | None = None) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    last: dict[str, Any] | None = None
    last_with_key: dict[str, Any] | None = None
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            last = obj
            if required_key is not None and required_key in obj:
                last_with_key = obj
    if required_key is not None and last_with_key is not None:
        return last_with_key
    if last is not None:
        return last
    raise ValueError(f"No complete JSON object found in output:\n{text}")


def ssh(target: str, remote_command: str, timeout: int) -> str:
    return run_command(["ssh", target, remote_command], timeout=timeout)


def scp_to(target: str, local_paths: list[Path], remote_dir: str, timeout: int) -> None:
    cmd = ["scp", "-q"] + [str(path) for path in local_paths] + [f"{target}:{remote_dir}/"]
    run_command(cmd, timeout=timeout)


def remote_path(project_dir: str, path: str) -> str:
    if path.startswith("/"):
        return path.rstrip("/")
    return f"{project_dir.rstrip('/')}/{path.strip('/')}"


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def make_dashboard_payload(record: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    inference = record.get("inference", {})
    audio = record.get("audio", {})
    pred = inference.get("pred")
    pred_name = inference.get("pred_name")
    probs = inference.get("probs")
    confidence = inference.get("confidence")
    return {
        "status": "Live",
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "run_id": record.get("run_id"),
        "cycle": record.get("cycle"),
        "elapsed_sec": record.get("elapsed_sec"),
        "labels": LABEL_NAMES,
        "pred": pred,
        "pred_name": pred_name,
        "confidence": confidence,
        "probs": probs,
        "logits": inference.get("logits"),
        "infer_ms": inference.get("infer_ms"),
        "capture_sec": inference.get("capture_sec"),
        "captured_frames": inference.get("captured_frames"),
        "model_file": inference.get("model_file") or args.model_file,
        "model_name": inference.get("model_name") or args.model_name,
        "rtsp_url": args.rtsp_url,
        "audio": {
            "valid_frames": audio.get("valid_frames"),
            "invalid_frames": audio.get("invalid_frames"),
            "dropped_by_index_estimate": audio.get("dropped_by_index_estimate"),
            "packets": audio.get("packets"),
            "rolling_samples": audio.get("rolling_samples"),
            "raw_duration_sec": audio.get("raw_duration_sec"),
            "voltage_rms": audio.get("voltage_rms"),
            "audio_min": audio.get("audio_min"),
            "audio_max": audio.get("audio_max"),
            "audio_mean": audio.get("audio_mean"),
            "audio_std": audio.get("audio_std"),
            "source_counts": audio.get("source_counts"),
        },
        "inference": inference,
    }


class HydrophoneReceiver:
    def __init__(
        self,
        bind_ip: str,
        port: int,
        input_sample_rate: int,
        window_sec: float,
        socket_buffer: int,
    ):
        self.bind_ip = bind_ip
        self.port = port
        self.input_sample_rate = input_sample_rate
        self.window_sec = window_sec
        self.max_samples = int(input_sample_rate * window_sec)
        self.rolling = RollingSampleBuffer(max_samples=self.max_samples)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.socket_buffer = socket_buffer
        self.packets = 0
        self.valid_frames = 0
        self.invalid_frames = 0
        self.dropped_by_index = 0
        self.last_frame_no: int | None = None
        self.source_counts: dict[str, int] = {}
        self.last_packet_time: float | None = None
        self.started_time: float | None = None

    def start(self) -> None:
        if self.thread and self.thread.is_alive():
            return
        self.started_time = time.time()
        self.thread = threading.Thread(target=self._run, name="hydrophone-udp", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=2.0)

    def _run(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self.socket_buffer)
        sock.bind((self.bind_ip, self.port))
        sock.settimeout(0.2)
        try:
            while not self.stop_event.is_set():
                try:
                    data, addr = sock.recvfrom(2048)
                except socket.timeout:
                    continue
                parsed = parse_frame(data)
                source_key = f"{addr[0]}:{addr[1]}"
                with self.lock:
                    self.packets += 1
                    self.source_counts[source_key] = self.source_counts.get(source_key, 0) + 1
                    self.last_packet_time = time.time()
                    if parsed is None:
                        self.invalid_frames += 1
                        continue
                    frame_no, samples = parsed
                    if self.last_frame_no is not None:
                        expected = (self.last_frame_no + 1) & 0xFF
                        if frame_no != expected:
                            self.dropped_by_index += (frame_no - expected) & 0xFF
                    self.last_frame_no = frame_no
                    self.valid_frames += 1
                    self.rolling.append(samples)
        finally:
            sock.close()

    def ready(self) -> bool:
        with self.lock:
            return self.rolling.ready()

    def wait_ready(self, timeout_sec: float) -> None:
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            if self.ready():
                return
            time.sleep(0.05)
        raise TimeoutError("Hydrophone rolling buffer did not become ready")

    def snapshot(self) -> tuple[np.ndarray, dict[str, Any]]:
        with self.lock:
            raw = self.rolling.latest()
            stats = {
                "packets": self.packets,
                "valid_frames": self.valid_frames,
                "invalid_frames": self.invalid_frames,
                "dropped_by_index_estimate": self.dropped_by_index,
                "source_counts": dict(self.source_counts),
                "rolling_samples": self.rolling.samples,
                "last_packet_time": self.last_packet_time,
            }
        return raw, stats


def make_audio_tensor(raw_samples: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    return samples_to_audio_tensor(
        samples_i32=raw_samples,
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


def run_remote_rtsp_inference(
    target: str,
    project_dir: str,
    remote_script: str,
    remote_audio: str,
    remote_output_dir: str,
    rtsp_url: str,
    model_file: str,
    model_name: str,
    timeout: int,
) -> dict[str, Any]:
    remote_command = " ".join(
        [
            "cd",
            shlex.quote(project_dir),
            "&&",
            "python3",
            shlex.quote(remote_script),
            "--rtsp_url",
            shlex.quote(rtsp_url),
            "--audio_bin",
            shlex.quote(remote_audio),
            "--output_dir",
            shlex.quote(remote_output_dir),
            "--model_file",
            shlex.quote(model_file),
            "--model_name",
            shlex.quote(model_name),
        ]
    )
    output = ssh(target, remote_command, timeout=timeout)
    return extract_json_object(output, required_key="pred_name")


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuous live hydrophone + RTSP RDK inference")
    parser.add_argument("--target", default="rdkx5")
    parser.add_argument("--project-dir", default="/home/sunrise/rdk_x5_fish_feeding")
    parser.add_argument("--rtsp-url", default="rtsp://192.168.1.168:554/stream_1")
    parser.add_argument("--bind-ip", default="192.168.133.234")
    parser.add_argument("--port", type=int, default=41000)
    parser.add_argument("--cycles", type=int, default=3, help="0 means run until Ctrl+C")
    parser.add_argument("--interval-sec", type=float, default=1.0)
    parser.add_argument("--warmup-sec", type=float, default=4.0)
    parser.add_argument("--input-sample-rate", type=int, default=256000)
    parser.add_argument("--target-sample-rate", type=int, default=16000)
    parser.add_argument("--window-sec", type=float, default=2.0)
    parser.add_argument("--latest-audio-bin", type=Path, default=DEFAULT_AUDIO_BIN)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--model-file", default=DEFAULT_MODEL_FILE)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--remote-subdir", default="outputs/live_av_rdk_service")
    parser.add_argument("--publish-dashboard", action="store_true")
    parser.add_argument("--dashboard-remote-dir", default="outputs/hdmi_dashboard")
    parser.add_argument("--dashboard-state-name", default="latest.json")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--socket-buffer", type=int, default=8 * 1024 * 1024)
    parser.add_argument("--n-fft", type=int, default=1024)
    parser.add_argument("--hop-length", type=int, default=256)
    parser.add_argument("--n-mels", type=int, default=128)
    parser.add_argument("--mel-size", type=int, default=128)
    parser.add_argument("--mel-mean", type=float, default=DEFAULT_MEL_MEAN)
    parser.add_argument("--mel-std", type=float, default=DEFAULT_MEL_STD)
    args = parser.parse_args()

    if args.cycles < 0:
        raise ValueError("--cycles must be >= 0")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    local_run_dir = args.log_dir / run_id
    local_run_dir.mkdir(parents=True, exist_ok=True)
    log_path = local_run_dir / "live_av_rdk_service.jsonl"

    project_dir = args.project_dir.rstrip("/")
    remote_root = f"{project_dir}/{args.remote_subdir.strip('/')}/{run_id}"
    remote_dashboard_dir = remote_path(project_dir, args.dashboard_remote_dir)
    remote_script = f"{remote_root}/{DEFAULT_LIVE_RTSP_SCRIPT.name}"
    print(f"Starting hydrophone receiver on {args.bind_ip}:{args.port}")
    receiver = HydrophoneReceiver(
        bind_ip=args.bind_ip,
        port=args.port,
        input_sample_rate=args.input_sample_rate,
        window_sec=args.window_sec,
        socket_buffer=args.socket_buffer,
    )

    try:
        receiver.start()
        receiver.wait_ready(timeout_sec=args.warmup_sec)
        print(f"Hydrophone ready. Log: {log_path}")
        print(f"Preparing remote dir: {remote_root}")
        ssh(args.target, f"mkdir -p {shlex.quote(remote_root)}", timeout=20)
        scp_to(args.target, [DEFAULT_LIVE_RTSP_SCRIPT], remote_root, timeout=60)
        if args.publish_dashboard:
            ssh(args.target, f"mkdir -p {shlex.quote(remote_dashboard_dir)}", timeout=20)
            print(f"Dashboard publishing enabled: {remote_dashboard_dir}/{args.dashboard_state_name}")

        cycle = 0
        while args.cycles == 0 or cycle < args.cycles:
            cycle += 1
            cycle_started = time.perf_counter()
            raw_samples, audio_stats = receiver.snapshot()
            if raw_samples.size < int(args.input_sample_rate * args.window_sec):
                print(f"cycle {cycle}: audio window not ready, skipping")
                time.sleep(0.1)
                continue

            audio = make_audio_tensor(raw_samples, args)
            audio_payload = audio.tobytes()
            local_audio = local_run_dir / f"cycle_{cycle:04d}_audio_f32.bin"
            atomic_write_bytes(local_audio, audio_payload)
            atomic_write_bytes(args.latest_audio_bin, audio_payload)
            remote_cycle_dir = f"{remote_root}/cycle_{cycle:04d}"
            ssh(args.target, f"mkdir -p {shlex.quote(remote_cycle_dir)}", timeout=20)
            scp_to(args.target, [local_audio], remote_cycle_dir, timeout=60)
            remote_audio = f"{remote_cycle_dir}/{local_audio.name}"

            inference = run_remote_rtsp_inference(
                target=args.target,
                project_dir=project_dir,
                remote_script=remote_script,
                remote_audio=remote_audio,
                remote_output_dir=remote_cycle_dir,
                rtsp_url=args.rtsp_url,
                model_file=args.model_file,
                model_name=args.model_name,
                timeout=args.timeout,
            )

            voltage = raw_samples.astype(np.float32) / float(1 << 24) * 10.0
            record = {
                "cycle": cycle,
                "run_id": run_id,
                "elapsed_sec": time.perf_counter() - cycle_started,
                "audio": {
                    **audio_stats,
                    "raw_samples": int(raw_samples.size),
                    "raw_duration_sec": raw_samples.size / args.input_sample_rate,
                    "local_audio_bin": str(local_audio),
                    "latest_audio_bin": str(args.latest_audio_bin),
                    "remote_audio_bin": remote_audio,
                    "shape": list(audio.shape),
                    "bytes": local_audio.stat().st_size,
                    "voltage_rms": float(np.sqrt(np.mean(voltage * voltage))),
                    "audio_min": float(audio.min()),
                    "audio_max": float(audio.max()),
                    "audio_mean": float(audio.mean()),
                    "audio_std": float(audio.std()),
                },
                "inference": inference,
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

            if args.publish_dashboard:
                dashboard_payload = make_dashboard_payload(record, args)
                local_dashboard = local_run_dir / args.dashboard_state_name
                write_json_atomic(local_dashboard, dashboard_payload)
                try:
                    scp_to(args.target, [local_dashboard], remote_dashboard_dir, timeout=20)
                except Exception as exc:
                    print(f"cycle {cycle}: dashboard publish warning: {exc}")

            print(
                f"cycle {cycle}: pred={inference.get('pred_name')} "
                f"confidence={inference.get('confidence')} "
                f"infer_ms={inference.get('infer_ms')} "
                f"capture_sec={inference.get('capture_sec')} "
                f"valid_frames={audio_stats['valid_frames']} "
                f"drops={audio_stats['dropped_by_index_estimate']}"
            )

            sleep_time = args.interval_sec - (time.perf_counter() - cycle_started)
            if sleep_time > 0:
                time.sleep(sleep_time)
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        receiver.stop()
        print(f"Stopped. Log: {log_path}")


if __name__ == "__main__":
    main()


