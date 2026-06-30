"""RDK-local live AV inference loop.

This is the next step after the Windows bridge:

  RDK USB Ethernet hydrophone UDP -> rolling 2 s Mel tensor
  RDK eth0 RTSP camera            -> timestamp-aligned 8-frame video tensor
  resident hbDNN calibrated .bin  -> feeding intensity
  optional HDMI dashboard state   -> outputs/hdmi_dashboard/latest.json

The hydrophone and RTSP readers stay alive across cycles. The default backend
keeps the model loaded in a small C++ hbDNN helper process and sends tensors
through an in-memory pipe. The old hrt_model_exec path remains available with
--backend hrt for fallback tests.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RDK_DIR = PROJECT_ROOT / "rdk_x5_conversion"
HYDROPHONE_DIR = PROJECT_ROOT / "hydrophone"
if not HYDROPHONE_DIR.exists():
    HYDROPHONE_DIR = PROJECT_ROOT / "水听器"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(RDK_DIR))
sys.path.insert(0, str(HYDROPHONE_DIR))

from hydrophone_udp_to_wav import parse_frame  # noqa: E402
from hydrophone_udp_live_mel import atomic_write_bytes, samples_to_audio_tensor  # noqa: E402

# The hydrophone helper adjusts sys.path internally. Put this directory back at
# the front so we import the maintained conversion copy, not an older root copy.
try:
    sys.path.remove(str(RDK_DIR))
except ValueError:
    pass
sys.path.insert(0, str(RDK_DIR))

from live_rtsp_av_smoke import capture_rtsp_frames, frames_to_video_bin, run_hrt, softmax  # noqa: E402
from wav_to_mel_bin import DEFAULT_MEL_MEAN, DEFAULT_MEL_STD  # noqa: E402


LABEL_NAMES = ["none", "weak", "medium", "strong"]
LABEL_NAMES_ZH = ["强度：无", "强度：弱", "强度：中等", "强度：强"]
ACTION_NAMES = ["停止投喂", "低速投喂", "中速投喂", "高速投喂"]
DEFAULT_MODEL_FILE = "models/av_fusion/av_cross_attention_opset11_surgery_kl_calib128.bin"
DEFAULT_MODEL_NAME = "av_cross_attention_opset11_surgery_kl_calib128"


class TimestampedRollingSampleBuffer:
    def __init__(self, max_samples: int, sample_rate: int):
        self.max_samples = int(max_samples)
        self.sample_rate = int(sample_rate)
        self._chunks: deque[tuple[np.ndarray, float, float]] = deque()
        self._samples = 0

    @property
    def samples(self) -> int:
        return self._samples

    def append(self, chunk: np.ndarray, end_time: float) -> None:
        if chunk.size == 0:
            return
        chunk = chunk.astype(np.int32, copy=False)
        duration = chunk.size / self.sample_rate
        start_time = end_time - duration
        self._chunks.append((chunk, start_time, end_time))
        self._samples += int(chunk.size)

        while self._samples > self.max_samples and self._chunks:
            extra = self._samples - self.max_samples
            left, left_start, left_end = self._chunks[0]
            if left.size <= extra:
                self._samples -= int(left.size)
                self._chunks.popleft()
            else:
                trim = int(extra)
                kept = left[trim:]
                new_start = left_start + trim / self.sample_rate
                self._chunks[0] = (kept, new_start, left_end)
                self._samples -= trim
                break

    def ready(self) -> bool:
        return self._samples >= self.max_samples

    def latest(self) -> tuple[np.ndarray, float | None, float | None]:
        if not self._chunks:
            return np.empty((0,), dtype=np.int32), None, None
        chunks = list(self._chunks)
        data = np.concatenate([chunk for chunk, _, _ in chunks])
        start_time = chunks[0][1]
        end_time = chunks[-1][2]
        if data.size > self.max_samples:
            extra = data.size - self.max_samples
            data = data[extra:]
            start_time += extra / self.sample_rate
        return data.astype(np.int32, copy=False), start_time, end_time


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
        self.rolling = TimestampedRollingSampleBuffer(
            max_samples=self.max_samples,
            sample_rate=input_sample_rate,
        )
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

    def start(self) -> None:
        if self.thread and self.thread.is_alive():
            return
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
                    packet_time = time.time()
                    self.last_packet_time = packet_time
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
                    self.rolling.append(samples, end_time=packet_time)
        finally:
            sock.close()

    def wait_ready(self, timeout_sec: float) -> None:
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            with self.lock:
                ready = self.rolling.ready()
            if ready:
                return
            time.sleep(0.05)
        raise TimeoutError("Hydrophone rolling buffer did not become ready")

    def snapshot(self) -> tuple[np.ndarray, dict[str, Any]]:
        with self.lock:
            raw, start_time, end_time = self.rolling.latest()
            center_time = (start_time + end_time) / 2.0 if start_time is not None and end_time is not None else None
            stats = {
                "packets": self.packets,
                "valid_frames": self.valid_frames,
                "invalid_frames": self.invalid_frames,
                "dropped_by_index_estimate": self.dropped_by_index,
                "source_counts": dict(self.source_counts),
                "rolling_samples": self.rolling.samples,
                "last_packet_time": self.last_packet_time,
                "audio_start_time": start_time,
                "audio_end_time": end_time,
                "audio_center_time": center_time,
                "audio_window_span_sec": (end_time - start_time) if start_time is not None and end_time is not None else None,
                "latest_audio_age_sec": (time.time() - end_time) if end_time is not None else None,
            }
        return raw, stats


class RtspFrameReader:
    def __init__(
        self,
        rtsp_url: str,
        max_frames: int,
        reconnect_delay_sec: float,
        preview_frame_file: Path | None = None,
        preview_fps: float = 20.0,
        preview_width: int = 640,
    ):
        self.rtsp_url = rtsp_url
        self.max_frames = max_frames
        self.reconnect_delay_sec = reconnect_delay_sec
        self.preview_frame_file = preview_frame_file
        self.preview_interval_sec = 1.0 / max(0.1, float(preview_fps))
        self.preview_width = int(preview_width)
        self.latest_preview_frame: np.ndarray | None = None
        self.latest_preview_frame_time: float | None = None
        self.preview_lock = threading.Lock()
        self.preview_thread: threading.Thread | None = None
        self.frames: deque[tuple[float, np.ndarray]] = deque(maxlen=max_frames)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.open_count = 0
        self.reopen_count = 0
        self.failed_opens = 0
        self.read_attempts = 0
        self.valid_frames = 0
        self.failed_reads = 0
        self.last_frame_time: float | None = None
        self.last_error: str | None = None

    def start(self) -> None:
        if self.thread and self.thread.is_alive():
            return
        if self.preview_frame_file is not None:
            self.preview_frame_file.parent.mkdir(parents=True, exist_ok=True)
            self.preview_thread = threading.Thread(target=self._preview_loop, name="rtsp-preview", daemon=True)
            self.preview_thread.start()
        self.thread = threading.Thread(target=self._run, name="rtsp-reader", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=2.0)
        if self.preview_thread:
            self.preview_thread.join(timeout=2.0)

    def _run(self) -> None:
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")
        first_open = True
        while not self.stop_event.is_set():
            cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                with self.lock:
                    self.failed_opens += 1
                    self.last_error = "Could not open RTSP stream"
                cap.release()
                time.sleep(self.reconnect_delay_sec)
                continue

            with self.lock:
                self.open_count += 1
                if not first_open:
                    self.reopen_count += 1
                first_open = False
                self.last_error = None

            consecutive_failures = 0
            try:
                while not self.stop_event.is_set():
                    ok, frame = cap.read()
                    now = time.time()
                    with self.lock:
                        self.read_attempts += 1
                    if ok and frame is not None:
                        consecutive_failures = 0
                        with self.lock:
                            self.frames.append((now, frame))
                            self.valid_frames += 1
                            self.last_frame_time = now
                            self.last_error = None
                        self._update_preview_frame(frame, now)
                    else:
                        consecutive_failures += 1
                        with self.lock:
                            self.failed_reads += 1
                            self.last_error = "RTSP read failed"
                        if consecutive_failures >= 25:
                            break
                        time.sleep(0.02)
            finally:
                cap.release()
            if not self.stop_event.is_set():
                time.sleep(self.reconnect_delay_sec)

    def _update_preview_frame(self, frame_bgr: np.ndarray, now: float) -> None:
        if self.preview_frame_file is None:
            return
        with self.preview_lock:
            self.latest_preview_frame = frame_bgr
            self.latest_preview_frame_time = now

    def _preview_loop(self) -> None:
        last_encoded_time: float | None = None
        while not self.stop_event.is_set():
            with self.preview_lock:
                frame_time = self.latest_preview_frame_time
                frame = self.latest_preview_frame
            if frame is None or frame_time is None or frame_time == last_encoded_time:
                time.sleep(0.01)
                continue
            self._write_preview_frame(frame)
            last_encoded_time = frame_time
            time.sleep(self.preview_interval_sec)

    def _write_preview_frame(self, frame_bgr: np.ndarray) -> None:
        if self.preview_frame_file is None:
            return
        frame = frame_bgr
        height, width = frame.shape[:2]
        if self.preview_width > 0 and width > self.preview_width:
            scale = self.preview_width / float(width)
            frame = cv2.resize(
                frame,
                (self.preview_width, max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        if not ok:
            return
        tmp = self.preview_frame_file.with_suffix(self.preview_frame_file.suffix + ".tmp")
        tmp.write_bytes(encoded.tobytes())
        tmp.replace(self.preview_frame_file)

    def wait_ready(self, min_frames: int, timeout_sec: float, min_span_sec: float = 0.0) -> None:
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            with self.lock:
                items = list(self.frames)
                span = items[-1][0] - items[0][0] if len(items) >= 2 else 0.0
                ready = len(items) >= min_frames and span >= min_span_sec
                last_error = self.last_error
            if ready:
                return
            time.sleep(0.05)
        raise TimeoutError(
            f"RTSP frame buffer did not reach {min_frames} frames "
            f"and {min_span_sec:.3f}s span; last_error={last_error}"
        )

    def snapshot(
        self,
        window_frames: int,
        min_frames: int,
        target_times: list[float] | None = None,
    ) -> tuple[list[np.ndarray], dict[str, Any]]:
        with self.lock:
            items = list(self.frames)
            stats = {
                "mode": "resident_rtsp",
                "rtsp_url": self.rtsp_url,
                "buffered_frames": len(items),
                "max_frames": self.max_frames,
                "open_count": self.open_count,
                "reopen_count": self.reopen_count,
                "failed_opens": self.failed_opens,
                "read_attempts": self.read_attempts,
                "valid_frames": self.valid_frames,
                "failed_reads": self.failed_reads,
                "last_frame_time": self.last_frame_time,
                "last_error": self.last_error,
            }
        if len(items) < min_frames:
            raise RuntimeError(f"RTSP buffer has {len(items)} frames, need at least {min_frames}")
        buffer_times = [item[0] for item in items]
        stats["buffer_start_time"] = buffer_times[0]
        stats["buffer_end_time"] = buffer_times[-1]
        stats["buffer_span_sec"] = float(buffer_times[-1] - buffer_times[0]) if len(buffer_times) >= 2 else 0.0
        stats["latest_frame_age_sec"] = float(time.time() - buffer_times[-1])

        if target_times:
            selected: list[tuple[float, np.ndarray]] = []
            offsets = []
            selected_indices = []
            for target in target_times:
                best_index, best_item = min(
                    enumerate(items),
                    key=lambda pair: abs(pair[1][0] - target),
                )
                selected.append(best_item)
                selected_indices.append(int(best_index))
                offsets.append(float(best_item[0] - target))
            timestamps = [item[0] for item in selected]
            abs_offsets = [abs(value) for value in offsets]
            stats["selection_mode"] = "audio_timestamp_nearest"
            stats["target_times"] = [float(value) for value in target_times]
            stats["selected_frame_times"] = [float(value) for value in timestamps]
            stats["selected_buffer_indices"] = selected_indices
            stats["selected_offsets_sec"] = offsets
            stats["max_abs_offset_sec"] = max(abs_offsets) if abs_offsets else None
            stats["mean_abs_offset_sec"] = float(np.mean(abs_offsets)) if abs_offsets else None
            stats["window_frames"] = len(selected)
            stats["window_span_sec"] = float(timestamps[-1] - timestamps[0]) if len(timestamps) >= 2 else 0.0
            return [item[1] for item in selected], stats

        window = items[-min(window_frames, len(items)) :]
        timestamps = [item[0] for item in window]
        stats["selection_mode"] = "latest_window"
        stats["window_frames"] = len(window)
        stats["window_span_sec"] = float(timestamps[-1] - timestamps[0]) if len(timestamps) >= 2 else 0.0
        stats["selected_frame_times"] = [float(value) for value in timestamps]
        return [item[1] for item in window], stats


class DecisionSmoother:
    def __init__(
        self,
        alpha: float,
        confirm_cycles: int,
        switch_margin: float,
        enabled: bool,
    ):
        self.alpha = float(alpha)
        self.confirm_cycles = max(1, int(confirm_cycles))
        self.switch_margin = float(switch_margin)
        self.enabled = enabled
        self.ema_probs: np.ndarray | None = None
        self.stable_pred: int | None = None
        self.candidate_pred: int | None = None
        self.candidate_count = 0

    def update(self, probs: list[float]) -> dict[str, Any]:
        raw = np.asarray(probs, dtype=np.float32)
        raw_pred = int(np.argmax(raw))
        raw_confidence = float(raw[raw_pred])
        if not self.enabled:
            return {
                "enabled": False,
                "raw_pred": raw_pred,
                "raw_pred_name": LABEL_NAMES[raw_pred],
                "raw_confidence": raw_confidence,
                "ema_probs": [float(value) for value in raw.tolist()],
                "ema_pred": raw_pred,
                "ema_pred_name": LABEL_NAMES[raw_pred],
                "stable_pred": raw_pred,
                "stable_pred_name": LABEL_NAMES[raw_pred],
                "stable_confidence": raw_confidence,
                "action": ACTION_NAMES[raw_pred],
                "candidate_pred": None,
                "candidate_count": 0,
            }

        if self.ema_probs is None:
            self.ema_probs = raw.copy()
        else:
            self.ema_probs = self.alpha * raw + (1.0 - self.alpha) * self.ema_probs

        ema_pred = int(np.argmax(self.ema_probs))
        if self.stable_pred is None:
            self.stable_pred = ema_pred
        elif ema_pred == self.stable_pred:
            self.candidate_pred = None
            self.candidate_count = 0
        else:
            if self.candidate_pred == ema_pred:
                self.candidate_count += 1
            else:
                self.candidate_pred = ema_pred
                self.candidate_count = 1
            margin = float(self.ema_probs[ema_pred] - self.ema_probs[self.stable_pred])
            if self.candidate_count >= self.confirm_cycles or margin >= self.switch_margin:
                self.stable_pred = ema_pred
                self.candidate_pred = None
                self.candidate_count = 0

        stable_pred = int(self.stable_pred)
        ema_pred = int(np.argmax(self.ema_probs))
        return {
            "enabled": True,
            "alpha": self.alpha,
            "confirm_cycles": self.confirm_cycles,
            "switch_margin": self.switch_margin,
            "raw_pred": raw_pred,
            "raw_pred_name": LABEL_NAMES[raw_pred],
            "raw_confidence": raw_confidence,
            "ema_probs": [float(value) for value in self.ema_probs.tolist()],
            "ema_pred": ema_pred,
            "ema_pred_name": LABEL_NAMES[ema_pred],
            "stable_pred": stable_pred,
            "stable_pred_name": LABEL_NAMES[stable_pred],
            "stable_confidence": float(self.ema_probs[stable_pred]),
            "action": ACTION_NAMES[stable_pred],
            "candidate_pred": self.candidate_pred,
            "candidate_pred_name": LABEL_NAMES[self.candidate_pred] if self.candidate_pred is not None else None,
            "candidate_count": self.candidate_count,
        }


class AsyncDashboardPublisher:
    def __init__(self, state_file: Path):
        self.state_file = state_file
        self.queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="dashboard-publisher", daemon=True)
        self.errors = 0

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=2.0)

    def publish(self, payload: dict[str, Any]) -> None:
        try:
            self.queue.put_nowait(payload)
        except queue.Full:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.queue.put_nowait(payload)
            except queue.Full:
                pass

    def _run(self) -> None:
        while not self.stop_event.is_set() or not self.queue.empty():
            try:
                payload = self.queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                write_json_atomic(self.state_file, payload)
            except Exception as exc:  # pragma: no cover - keep inference alive.
                self.errors += 1
                print(f"Dashboard publish error: {exc}", file=sys.stderr)


class ResidentHBDNNClient:
    def __init__(
        self,
        executable: str,
        model_file: str,
        model_name: str,
        timeout_sec: float,
    ):
        self.executable = executable
        self.model_file = model_file
        self.model_name = model_name
        self.timeout_sec = timeout_sec
        self.stdout_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self.stderr_queue: queue.Queue[str] = queue.Queue()
        self.proc: subprocess.Popen[bytes] | None = None
        self.stdout_thread: threading.Thread | None = None
        self.stderr_thread: threading.Thread | None = None

    def start(self) -> None:
        if self.proc and self.proc.poll() is None:
            return
        cmd = [
            self.executable,
            "--server",
            "--model-file",
            self.model_file,
            "--model-name",
            self.model_name,
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self.stdout_thread = threading.Thread(target=self._read_stdout, name="hbdnn-stdout", daemon=True)
        self.stderr_thread = threading.Thread(target=self._read_stderr, name="hbdnn-stderr", daemon=True)
        self.stdout_thread.start()
        self.stderr_thread.start()

    def stop(self) -> None:
        if not self.proc:
            return
        if self.proc.stdin:
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass
        try:
            self.proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def _read_stdout(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for raw in self.proc.stdout:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("RESULT "):
                continue
            try:
                self.stdout_queue.put(json.loads(line[len("RESULT ") :]))
            except json.JSONDecodeError as exc:
                self.stderr_queue.put(f"bad RESULT json: {exc}: {line}")

    def _read_stderr(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        for raw in self.proc.stderr:
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                self.stderr_queue.put(line)

    def infer(self, audio: np.ndarray, video: np.ndarray) -> tuple[list[float], list[float], int, float, float]:
        if self.proc is None or self.proc.poll() is not None or self.proc.stdin is None:
            raise RuntimeError("resident hbDNN process is not running")
        audio_bytes = np.ascontiguousarray(audio.astype(np.float32, copy=False)).tobytes()
        video_bytes = np.ascontiguousarray(video.astype(np.float32, copy=False)).tobytes()
        started = time.perf_counter()
        try:
            self.proc.stdin.write(audio_bytes)
            self.proc.stdin.write(video_bytes)
            self.proc.stdin.flush()
        except BrokenPipeError as exc:
            raise RuntimeError("resident hbDNN process pipe is closed") from exc
        try:
            result = self.stdout_queue.get(timeout=self.timeout_sec)
        except queue.Empty as exc:
            tail: list[str] = []
            while not self.stderr_queue.empty() and len(tail) < 8:
                tail.append(self.stderr_queue.get_nowait())
            raise TimeoutError(f"resident hbDNN infer timed out; stderr_tail={tail}") from exc
        wall_ms = (time.perf_counter() - started) * 1000.0
        logits = [float(value) for value in result["logits"]]
        probs = [float(value) for value in result["probs"]]
        pred = int(result["pred"])
        model_wall_ms = float(result["wall_ms"])
        return logits, probs, pred, model_wall_ms, wall_ms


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


def class_display_name(index: Any) -> str | None:
    if isinstance(index, int) and 0 <= index < len(LABEL_NAMES_ZH):
        return LABEL_NAMES_ZH[index]
    return None


def make_feeding_payload(pred: Any, action: Any) -> dict[str, Any]:
    should_feed = isinstance(pred, int) and pred > 0
    action_text = str(action) if action else (ACTION_NAMES[pred] if isinstance(pred, int) and 0 <= pred < len(ACTION_NAMES) else "--")
    return {
        "should_feed": should_feed,
        "text": "此时建议投喂" if should_feed else "此时不建议投喂",
        "action": action_text,
    }


def make_waveform_preview(voltage: np.ndarray, points: int = 240) -> dict[str, Any]:
    if voltage.size == 0:
        return {}
    voltage = np.asarray(voltage, dtype=np.float32)
    if voltage.size > points:
        indices = np.linspace(0, voltage.size - 1, points, dtype=np.int64)
        sampled = voltage[indices]
    else:
        sampled = voltage
    max_abs = float(np.max(np.abs(sampled))) if sampled.size else 0.0
    if max_abs <= 1e-12:
        normalized = np.zeros_like(sampled, dtype=np.float32)
    else:
        normalized = np.clip(sampled / max_abs, -1.0, 1.0)
    return {
        "points": [round(float(value), 4) for value in normalized.tolist()],
        "sample_count": int(voltage.size),
        "point_count": int(normalized.size),
        "max_abs_voltage": max_abs,
    }


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def make_dashboard_payload(record: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    inference = record.get("inference", {})
    decision = record.get("decision", {})
    pred = decision.get("stable_pred", inference.get("pred"))
    pred_name = decision.get("stable_pred_name", inference.get("pred_name"))
    probs = decision.get("ema_probs") or inference.get("probs") or []
    confidence = decision.get("stable_confidence", inference.get("confidence"))
    if confidence is None and isinstance(pred, int) and 0 <= pred < len(probs):
        confidence = probs[pred]
    raw_pred = inference.get("pred")
    feeding = make_feeding_payload(pred, decision.get("action"))
    return {
        "status": "RDK_LOCAL_AV_SERVICE",
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "run_id": record.get("run_id"),
        "cycle": record.get("cycle"),
        "elapsed_sec": record.get("elapsed_sec"),
        "labels": LABEL_NAMES,
        "labels_zh": LABEL_NAMES_ZH,
        "pred": pred,
        "pred_name": pred_name,
        "pred_display": class_display_name(pred),
        "confidence": confidence,
        "probs": probs,
        "raw_pred": raw_pred,
        "raw_pred_name": inference.get("pred_name"),
        "raw_pred_display": class_display_name(raw_pred),
        "raw_confidence": inference.get("confidence"),
        "logits": inference.get("logits"),
        "infer_ms": inference.get("infer_ms"),
        "backend": inference.get("backend"),
        "backend_wall_ms": inference.get("backend_wall_ms"),
        "hrt_wall_ms": inference.get("hrt_wall_ms"),
        "resident_model_ms": inference.get("resident_model_ms"),
        "resident_roundtrip_ms": inference.get("resident_roundtrip_ms"),
        "capture_sec": inference.get("capture_sec"),
        "captured_frames": inference.get("captured_frames"),
        "model_file": args.model_file,
        "model_name": args.model_name,
        "audio": record.get("audio", {}),
        "media": record.get("media", {}),
        "av_alignment": record.get("av_alignment", {}),
        "inference": inference,
        "decision": decision,
        "feeding": feeding,
    }


def frames_to_video_tensor(
    frames_bgr: list[np.ndarray],
    num_frames: int,
    image_size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    if not frames_bgr:
        raise RuntimeError("No frames available for video tensor")
    indices = np.linspace(0, len(frames_bgr) - 1, num_frames, dtype=int)
    selected = []
    for index in indices:
        frame_bgr = frames_bgr[int(index)]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb = cv2.resize(frame_rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
        selected.append(frame_rgb.astype(np.float32) / 255.0)

    video = np.stack(selected, axis=0)
    video = np.transpose(video, (0, 3, 1, 2))[np.newaxis, ...].astype(np.float32)
    return video, {
        "shape": list(video.shape),
        "dtype": str(video.dtype),
        "min": float(video.min()),
        "max": float(video.max()),
        "mean": float(video.mean()),
        "selected_indices": [int(i) for i in indices.tolist()],
    }


def run_cycle(
    cycle: int,
    run_dir: Path,
    receiver: HydrophoneReceiver,
    camera_reader: RtspFrameReader | None,
    hbdnn_client: ResidentHBDNNClient | None,
    args: argparse.Namespace,
) -> dict[str, Any]:
    started = time.perf_counter()
    cycle_dir = run_dir / f"cycle_{cycle:04d}"
    cycle_dir.mkdir(parents=True, exist_ok=True)

    raw_samples, audio_stats = receiver.snapshot()
    audio = make_audio_tensor(raw_samples, args)
    audio_path = cycle_dir / "audio_f32.bin"
    video_path = cycle_dir / "video_f32.bin"
    dump_dir = cycle_dir / "dump"
    if args.backend == "hrt":
        atomic_write_bytes(audio_path, audio.tobytes())
    if args.latest_audio:
        atomic_write_bytes(args.latest_audio, audio.tobytes())

    if camera_reader is not None:
        capture_started = time.perf_counter()
        target_times = None
        if args.enable_timestamp_alignment:
            audio_start = audio_stats.get("audio_start_time")
            audio_end = audio_stats.get("audio_end_time")
            if audio_start is not None and audio_end is not None:
                target_times = [
                    float(value)
                    for value in np.linspace(float(audio_start), float(audio_end), args.num_frames).tolist()
                ]
        frames, camera_stats = camera_reader.snapshot(
            window_frames=args.buffer_frames,
            min_frames=args.num_frames,
            target_times=target_times,
        )
        capture_sec = time.perf_counter() - capture_started
        if (
            args.strict_av_alignment
            and camera_stats.get("max_abs_offset_sec") is not None
            and camera_stats["max_abs_offset_sec"] > args.max_av_offset_sec
        ):
            raise RuntimeError(
                "AV alignment offset too large: "
                f"{camera_stats['max_abs_offset_sec']:.3f}s > {args.max_av_offset_sec:.3f}s"
            )
    else:
        frames, capture_sec = capture_rtsp_frames(
            rtsp_url=args.rtsp_url,
            buffer_frames=args.buffer_frames,
            timeout_sec=args.capture_timeout_sec,
        )
        camera_stats = {
            "mode": "open_per_cycle",
            "rtsp_url": args.rtsp_url,
            "window_frames": len(frames),
            "window_span_sec": capture_sec,
            "selection_mode": "open_per_cycle",
        }

    video, video_info = frames_to_video_tensor(
        frames_bgr=frames,
        num_frames=args.num_frames,
        image_size=args.image_size,
    )
    video_info["source"] = camera_stats
    if args.backend == "hbdnn":
        if hbdnn_client is None:
            raise RuntimeError("hbdnn backend selected but resident client is not available")
        logits, probs, pred, resident_model_ms, resident_roundtrip_ms = hbdnn_client.infer(audio, video)
        infer_ms = resident_model_ms
        backend_wall_ms = resident_roundtrip_ms
        backend_info = {
            "backend": "hbdnn_resident",
            "resident_model_ms": resident_model_ms,
            "resident_roundtrip_ms": resident_roundtrip_ms,
            "hbdnn_executable": args.hbdnn_executable,
        }
    else:
        atomic_write_bytes(video_path, video.tobytes())
        hrt_started = time.perf_counter()
        logits, infer_ms, _ = run_hrt(
            model_file=args.model_file,
            model_name=args.model_name,
            audio_bin=audio_path,
            video_bin=video_path,
            dump_dir=dump_dir,
            dump_format=args.hrt_dump_format,
        )
        backend_wall_ms = (time.perf_counter() - hrt_started) * 1000.0
        probs = softmax(logits)
        pred = max(range(len(logits)), key=lambda index: logits[index])
        backend_info = {
            "backend": "hrt_model_exec",
            "hrt_wall_ms": backend_wall_ms,
            "hrt_dump_format": args.hrt_dump_format,
        }

    voltage = raw_samples.astype(np.float32) / float(1 << 24) * 10.0
    media = {
        "video_stream": {
            "url": "/api/video.mjpg",
            "frame_file": str(args.dashboard_frame_file),
            "target_fps": args.dashboard_video_fps,
        },
        "audio_waveform": make_waveform_preview(voltage),
    }
    av_alignment = {
        "enabled": bool(args.enable_timestamp_alignment and camera_reader is not None),
        "selection_mode": camera_stats.get("selection_mode"),
        "audio_start_time": audio_stats.get("audio_start_time"),
        "audio_end_time": audio_stats.get("audio_end_time"),
        "audio_center_time": audio_stats.get("audio_center_time"),
        "audio_window_span_sec": audio_stats.get("audio_window_span_sec"),
        "video_window_span_sec": camera_stats.get("window_span_sec"),
        "video_buffer_span_sec": camera_stats.get("buffer_span_sec"),
        "latest_audio_age_sec": audio_stats.get("latest_audio_age_sec"),
        "latest_frame_age_sec": camera_stats.get("latest_frame_age_sec"),
        "max_abs_offset_sec": camera_stats.get("max_abs_offset_sec"),
        "mean_abs_offset_sec": camera_stats.get("mean_abs_offset_sec"),
        "selected_offsets_sec": camera_stats.get("selected_offsets_sec"),
    }
    return {
        "cycle": cycle,
        "run_id": args.run_id,
        "elapsed_sec": time.perf_counter() - started,
        "av_alignment": av_alignment,
        "media": media,
        "audio": {
            **audio_stats,
            "raw_samples": int(raw_samples.size),
            "raw_duration_sec": raw_samples.size / args.input_sample_rate,
            "local_audio_bin": str(audio_path) if args.backend == "hrt" else None,
            "latest_audio_bin": str(args.latest_audio) if args.latest_audio else None,
            "shape": list(audio.shape),
            "bytes": int(audio.nbytes),
            "voltage_rms": float(np.sqrt(np.mean(voltage * voltage))),
            "audio_min": float(audio.min()),
            "audio_max": float(audio.max()),
            "audio_mean": float(audio.mean()),
            "audio_std": float(audio.std()),
        },
        "inference": {
            "captured_frames": len(frames),
            "capture_sec": capture_sec,
            "video": video_info,
            "model_file": args.model_file,
            "model_name": args.model_name,
            "infer_ms": infer_ms,
            "backend_wall_ms": backend_wall_ms,
            **backend_info,
            "logits": logits,
            "probs": probs,
            "pred": pred,
            "pred_name": LABEL_NAMES[pred],
            "confidence": probs[pred],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RDK-local hydrophone + RTSP AV inference service")
    parser.add_argument("--bind-ip", default="192.168.133.234")
    parser.add_argument("--port", type=int, default=41000)
    parser.add_argument("--rtsp-url", default="rtsp://192.168.1.168:554/stream_1")
    parser.add_argument("--cycles", type=int, default=3, help="0 means run until Ctrl+C")
    parser.add_argument("--interval-sec", type=float, default=1.0)
    parser.add_argument("--warmup-sec", type=float, default=4.0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/rdk_local_av_service"))
    parser.add_argument("--latest-audio", type=Path, default=None)
    parser.add_argument("--publish-dashboard", action="store_true")
    parser.add_argument("--dashboard-state-file", type=Path, default=Path("outputs/hdmi_dashboard/latest.json"))
    parser.add_argument("--dashboard-frame-file", type=Path, default=Path("outputs/hdmi_dashboard/latest_frame.jpg"))
    parser.add_argument("--dashboard-video-fps", type=float, default=20.0)
    parser.add_argument("--dashboard-video-width", type=int, default=640)
    parser.add_argument("--model-file", default=DEFAULT_MODEL_FILE)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--backend", choices=["hbdnn", "hrt"], default="hbdnn")
    parser.add_argument("--hbdnn-executable", default="build/resident_hbdnn_infer")
    parser.add_argument("--hbdnn-timeout-sec", type=float, default=5.0)
    parser.add_argument("--hrt-dump-format", choices=["bin", "txt"], default="bin")
    parser.add_argument("--buffer-frames", type=int, default=32)
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--capture-timeout-sec", type=float, default=8.0)
    parser.add_argument("--disable-resident-rtsp", action="store_true")
    parser.add_argument("--camera-buffer-frames", type=int, default=96)
    parser.add_argument("--camera-ready-timeout-sec", type=float, default=8.0)
    parser.add_argument("--camera-reconnect-delay-sec", type=float, default=1.0)
    parser.add_argument("--disable-timestamp-alignment", dest="enable_timestamp_alignment", action="store_false")
    parser.set_defaults(enable_timestamp_alignment=True)
    parser.add_argument("--max-av-offset-sec", type=float, default=0.25)
    parser.add_argument("--strict-av-alignment", action="store_true")
    parser.add_argument("--input-sample-rate", type=int, default=256000)
    parser.add_argument("--target-sample-rate", type=int, default=16000)
    parser.add_argument("--window-sec", type=float, default=2.0)
    parser.add_argument("--socket-buffer", type=int, default=8 * 1024 * 1024)
    parser.add_argument("--n-fft", type=int, default=1024)
    parser.add_argument("--hop-length", type=int, default=256)
    parser.add_argument("--n-mels", type=int, default=128)
    parser.add_argument("--mel-size", type=int, default=128)
    parser.add_argument("--mel-mean", type=float, default=DEFAULT_MEL_MEAN)
    parser.add_argument("--mel-std", type=float, default=DEFAULT_MEL_STD)
    parser.add_argument("--disable-smoothing", action="store_true")
    parser.add_argument("--smooth-alpha", type=float, default=0.4)
    parser.add_argument("--smooth-confirm-cycles", type=int, default=2)
    parser.add_argument("--smooth-switch-margin", type=float, default=0.12)
    parser.add_argument("--run-id", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    args = parser.parse_args()

    if args.cycles < 0:
        raise ValueError("--cycles must be >= 0")
    if args.backend == "hbdnn" and not Path(args.hbdnn_executable).exists():
        raise FileNotFoundError(
            f"resident hbDNN executable not found: {args.hbdnn_executable}; "
            "build it or use --backend hrt"
        )

    run_dir = args.output_dir / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "rdk_local_av_service.jsonl"

    print(f"Starting RDK-local hydrophone receiver on {args.bind_ip}:{args.port}")
    receiver = HydrophoneReceiver(
        bind_ip=args.bind_ip,
        port=args.port,
        input_sample_rate=args.input_sample_rate,
        window_sec=args.window_sec,
        socket_buffer=args.socket_buffer,
    )
    camera_reader: RtspFrameReader | None = None
    if not args.disable_resident_rtsp:
        camera_reader = RtspFrameReader(
            rtsp_url=args.rtsp_url,
            max_frames=max(args.camera_buffer_frames, args.buffer_frames, args.num_frames),
            reconnect_delay_sec=args.camera_reconnect_delay_sec,
            preview_frame_file=args.dashboard_frame_file if args.publish_dashboard else None,
            preview_fps=args.dashboard_video_fps,
            preview_width=args.dashboard_video_width,
        )
    smoother = DecisionSmoother(
        alpha=args.smooth_alpha,
        confirm_cycles=args.smooth_confirm_cycles,
        switch_margin=args.smooth_switch_margin,
        enabled=not args.disable_smoothing,
    )
    dashboard: AsyncDashboardPublisher | None = None
    if args.publish_dashboard:
        dashboard = AsyncDashboardPublisher(args.dashboard_state_file)
    hbdnn_client: ResidentHBDNNClient | None = None
    if args.backend == "hbdnn":
        hbdnn_client = ResidentHBDNNClient(
            executable=args.hbdnn_executable,
            model_file=args.model_file,
            model_name=args.model_name,
            timeout_sec=args.hbdnn_timeout_sec,
        )
    try:
        if hbdnn_client is not None:
            print(f"Starting resident hbDNN model server: {args.hbdnn_executable}")
            hbdnn_client.start()
        receiver.start()
        if camera_reader is not None:
            print(f"Starting resident RTSP reader: {args.rtsp_url}")
            camera_reader.start()
        if dashboard is not None:
            dashboard.start()
        receiver.wait_ready(timeout_sec=args.warmup_sec)
        if camera_reader is not None:
            camera_reader.wait_ready(
                min_frames=args.num_frames,
                timeout_sec=args.camera_ready_timeout_sec,
                min_span_sec=args.window_sec if args.enable_timestamp_alignment else 0.0,
            )
        print(f"Hydrophone ready. Log: {log_path}")
        cycle = 0
        while args.cycles == 0 or cycle < args.cycles:
            cycle += 1
            record = run_cycle(
                cycle=cycle,
                run_dir=run_dir,
                receiver=receiver,
                camera_reader=camera_reader,
                hbdnn_client=hbdnn_client,
                args=args,
            )
            record["decision"] = smoother.update(record["inference"]["probs"])
            with log_path.open("a", encoding="utf-8") as f:
                log_record = dict(record)
                log_record.pop("media", None)
                f.write(json.dumps(log_record, ensure_ascii=False) + "\n")
            if dashboard is not None:
                dashboard.publish(make_dashboard_payload(record, args))

            inference = record["inference"]
            audio = record["audio"]
            decision = record["decision"]
            alignment = record.get("av_alignment", {})
            offset = alignment.get("max_abs_offset_sec")
            offset_text = f"{offset:.3f}" if isinstance(offset, (int, float)) else "na"
            print(
                f"cycle {cycle}: raw={inference['pred_name']} "
                f"raw_conf={inference['confidence']} "
                f"stable={decision['stable_pred_name']} "
                f"stable_conf={decision['stable_confidence']} "
                f"action={decision['action']} "
                f"backend={inference['backend']} "
                f"infer_ms={inference['infer_ms']} "
                f"backend_wall_ms={inference['backend_wall_ms']:.1f} "
                f"av_max_offset_sec={offset_text} "
                f"capture_sec={inference['capture_sec']} "
                f"elapsed_sec={record['elapsed_sec']:.3f} "
                f"valid_frames={audio['valid_frames']} "
                f"drops={audio['dropped_by_index_estimate']}"
            )

            sleep_time = args.interval_sec - record["elapsed_sec"]
            if sleep_time > 0:
                time.sleep(sleep_time)
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        receiver.stop()
        if camera_reader is not None:
            camera_reader.stop()
        if dashboard is not None:
            dashboard.stop()
        if hbdnn_client is not None:
            hbdnn_client.stop()
        print(f"Stopped. Log: {log_path}")


if __name__ == "__main__":
    main()


