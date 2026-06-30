"""Windows upper-computer demo for RDK X5 AV-fusion inference.

Default mode launches a Tkinter GUI:

    python upper_computer_rdk_demo.py

Headless smoke test:

    python upper_computer_rdk_demo.py --headless --video_path demo.mp4 --audio_path demo.wav
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from inference_paper_fusion import (
    DEFAULT_DATA_ROOT,
    LABEL_NAME_TO_INT,
    LABEL_NAMES,
    load_json,
    read_audio_to_tensor,
    read_video_to_tensor,
)


PROJECT_ROOT = Path(__file__).resolve().parent
try:
    RESAMPLE_LANCZOS = Image.Resampling.LANCZOS
except AttributeError:
    RESAMPLE_LANCZOS = Image.LANCZOS
DEFAULT_RAW_DATA_ROOT = Path(r"<RAW_AUDIO_VIDEO_DATASET_ROOT>")
DEFAULT_LOCAL_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "upper_computer_rdk_demo"
DEFAULT_BOARD_SCRIPT = PROJECT_ROOT / "rdk_x5_conversion" / "rdk_single_infer.py"
DEFAULT_MODEL_BASENAME = "av_cross_attention_opset11_surgery_kl_calib128.bin"
DEFAULT_MODEL_NAME = "av_cross_attention_opset11_surgery_kl_calib128"
FEEDING_ACTIONS = {
    "none": "停止投喂",
    "weak": "低速投喂",
    "medium": "中速投喂",
    "strong": "高速/持续投喂",
}
MANUAL_ACTIONS = ["停止投喂", "低速投喂", "中速投喂", "高速/持续投喂"]


@dataclass(frozen=True)
class RawSample:
    sample_id: str
    video_path: Path
    audio_path: Path
    label_name: str
    label: int
    date: str
    scene: str


@dataclass
class RDKConfig:
    host: str = "172.16.28.10"
    user: str = "sunrise"
    project_dir: str = "/home/sunrise/rdk_x5_fish_feeding"
    model_file: str = f"models/av_fusion/{DEFAULT_MODEL_BASENAME}"
    model_name: str = DEFAULT_MODEL_NAME
    board_script: Path = DEFAULT_BOARD_SCRIPT
    batch_mode: bool = True


def load_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("\"'")
    return values


def build_default_rdk_config() -> RDKConfig:
    env = load_env_file(PROJECT_ROOT / ".env")
    model_dir = env.get("RDK_X5_MODEL_DIR", "models/av_fusion").rstrip("/")
    model_file = f"{model_dir}/{DEFAULT_MODEL_BASENAME}"
    return RDKConfig(
        host=env.get("RDK_X5_HOST", "172.16.28.10"),
        user=env.get("RDK_X5_USER", "sunrise"),
        project_dir=env.get("RDK_X5_PROJECT_DIR", "/home/sunrise/rdk_x5_fish_feeding"),
        model_file=model_file,
    )


def safe_run_id(sample_id: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", sample_id).strip("_")[:80]
    return f"{stamp}_{slug}"


def scan_raw_samples(raw_root: Path) -> list[RawSample]:
    video_root = raw_root / "video_dataset"
    audio_root = raw_root / "audio_dataset"
    if not video_root.exists() or not audio_root.exists():
        return []

    samples: list[RawSample] = []
    for video_path in video_root.rglob("*.mp4"):
        rel = video_path.relative_to(video_root)
        if len(rel.parts) < 4:
            continue
        label_name = video_path.parent.name.lower()
        if label_name not in LABEL_NAME_TO_INT:
            continue
        audio_name = video_path.name.replace("_video_", "_audio_")
        audio_name = str(Path(audio_name).with_suffix(".wav"))
        audio_path = audio_root / rel.parent / audio_name
        if not audio_path.exists():
            continue

        date = rel.parts[0]
        scene = rel.parts[1]
        sample_core = video_path.stem.replace("_video_", "_")
        sample_id = f"{date}_{scene}_{label_name}_{sample_core}"
        samples.append(
            RawSample(
                sample_id=sample_id,
                video_path=video_path,
                audio_path=audio_path,
                label_name=label_name,
                label=LABEL_NAME_TO_INT[label_name],
                date=date,
                scene=scene,
            )
        )
    samples.sort(key=lambda item: (item.date, item.scene, item.label, item.video_path.name))
    return samples


def prepare_rdk_inputs(
    sample_id: str,
    video_path: Path,
    audio_path: Path,
    output_root: Path,
    audio_duration: float = 2.0,
    num_frames: int = 8,
) -> dict[str, Any]:
    stats = load_json(DEFAULT_DATA_ROOT / "stats.json")
    run_dir = output_root / safe_run_id(sample_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    video_tensor = read_video_to_tensor(video_path, num_frames=num_frames, image_size=224)
    audio_tensor = read_audio_to_tensor(
        audio_path,
        mel_mean=float(stats["mel_mean"]),
        mel_std=float(stats["mel_std"]),
        audio_duration=audio_duration,
    )

    video = video_tensor.unsqueeze(0).contiguous().cpu().numpy().astype(np.float32)
    audio = audio_tensor.unsqueeze(0).contiguous().cpu().numpy().astype(np.float32)

    video_bin = run_dir / "video_f32.bin"
    audio_bin = run_dir / "audio_f32.bin"
    video.tofile(video_bin)
    audio.tofile(audio_bin)

    return {
        "run_dir": run_dir,
        "sample_id": sample_id,
        "video_path": str(video_path),
        "audio_path": str(audio_path),
        "video_bin": video_bin,
        "audio_bin": audio_bin,
        "video_shape": list(video.shape),
        "audio_shape": list(audio.shape),
        "video_bytes": video_bin.stat().st_size,
        "audio_bytes": audio_bin.stat().st_size,
    }


def feeding_action(pred_name: str) -> str:
    return FEEDING_ACTIONS.get(pred_name, "保持当前状态")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def extract_json_object(text: str) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"RDK output does not contain JSON:\n{text}")
    return json.loads(text[start : end + 1])


class RDKRemoteClient:
    def __init__(self, config: RDKConfig):
        self.config = config
        self._script_uploaded = False

    @property
    def target(self) -> str:
        return f"{self.config.user}@{self.config.host}"

    def _ssh_base(self) -> list[str]:
        args = ["ssh", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=5"]
        if self.config.batch_mode:
            args.extend(["-o", "BatchMode=yes"])
        return args

    def _scp_base(self) -> list[str]:
        args = ["scp", "-q", "-o", "ConnectTimeout=10"]
        if self.config.batch_mode:
            args.extend(["-o", "BatchMode=yes"])
        return args

    def ssh(self, remote_command: str, timeout: int = 60) -> str:
        cmd = self._ssh_base() + [self.target, remote_command]
        completed = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if completed.returncode != 0:
            raise RuntimeError((completed.stdout + completed.stderr).strip())
        return completed.stdout + completed.stderr

    def scp_to(self, local_paths: list[Path], remote_dir: str, timeout: int = 60) -> None:
        cmd = self._scp_base() + [str(path) for path in local_paths]
        cmd.append(f"{self.target}:{remote_dir}/")
        completed = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if completed.returncode != 0:
            raise RuntimeError((completed.stdout + completed.stderr).strip())

    def ensure_ready(self) -> None:
        project_dir = self.config.project_dir.rstrip("/")
        self.ssh(f"mkdir -p {project_dir}/outputs/upper_computer_infer", timeout=20)
        if not self._script_uploaded:
            self.scp_to([self.config.board_script], project_dir, timeout=30)
            self._script_uploaded = True

    def run_inference(self, prepared: dict[str, Any]) -> dict[str, Any]:
        self.ensure_ready()
        run_dir = Path(prepared["run_dir"])
        remote_run_dir = (
            f"{self.config.project_dir.rstrip('/')}/outputs/upper_computer_infer/"
            f"{run_dir.name}"
        )
        self.ssh(f"mkdir -p {remote_run_dir}", timeout=20)
        self.scp_to(
            [Path(prepared["audio_bin"]), Path(prepared["video_bin"])],
            remote_run_dir,
            timeout=60,
        )
        remote_cmd = " ".join(
            [
                f"cd {self.config.project_dir.rstrip('/')} &&",
                "python3 rdk_single_infer.py",
                f"--audio_bin {remote_run_dir}/audio_f32.bin",
                f"--video_bin {remote_run_dir}/video_f32.bin",
                f"--model_file {self.config.model_file}",
                f"--model_name {self.config.model_name}",
                f"--dump_dir {remote_run_dir}/dump",
            ]
        )
        output = self.ssh(remote_cmd, timeout=120)
        result = extract_json_object(output)
        result["remote_run_dir"] = remote_run_dir
        return result


class UpperComputerApp:
    def __init__(self, root: tk.Tk, args: argparse.Namespace):
        self.root = root
        self.args = args
        self.raw_root = Path(args.data_root)
        self.output_root = Path(args.local_output_root)
        self.log_path = self.output_root / "feeding_decisions.jsonl"
        self.config = build_default_rdk_config()
        if args.ssh_host:
            self.config.host = args.ssh_host
        if args.ssh_user:
            self.config.user = args.ssh_user
        if args.remote_project_dir:
            self.config.project_dir = args.remote_project_dir
        if args.remote_model_file:
            self.config.model_file = args.remote_model_file
        self.rdk_client = RDKRemoteClient(self.config)

        self.samples: list[RawSample] = []
        self.filtered_samples: list[RawSample] = []
        self.selected_sample: RawSample | None = None
        self.cap: cv2.VideoCapture | None = None
        self.playing = False
        self.video_after_id: str | None = None
        self.current_image: ImageTk.PhotoImage | None = None
        self.last_result: dict[str, Any] | None = None

        self.root.title("RDK X5 水下鱼群摄食识别与投喂上位机")
        self.root.geometry("1180x760")
        self.root.minsize(980, 650)
        self._build_ui()
        self.scan_samples()

    def _build_ui(self) -> None:
        self.status_var = tk.StringVar(value="RDK X5 BPU 推理")
        self.sample_count_var = tk.StringVar(value="样本 0")
        self.true_label_var = tk.StringVar(value="-")
        self.pred_var = tk.StringVar(value="-")
        self.conf_var = tk.StringVar(value="-")
        self.infer_ms_var = tk.StringVar(value="-")
        self.decision_var = tk.StringVar(value="-")

        top = ttk.Frame(self.root, padding=10)
        top.pack(fill=tk.BOTH, expand=True)
        top.columnconfigure(0, weight=1, minsize=360)
        top.columnconfigure(1, weight=2, minsize=520)
        top.columnconfigure(2, weight=1, minsize=300)
        top.rowconfigure(1, weight=1)

        header = ttk.Frame(top)
        header.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 8))
        ttk.Label(header, text="基于 RDK X5 的水下鱼群摄食行为识别与精准投喂系统", font=("Microsoft YaHei UI", 16, "bold")).pack(side=tk.LEFT)
        ttk.Label(header, textvariable=self.status_var, font=("Microsoft YaHei UI", 10)).pack(side=tk.RIGHT)

        left = ttk.Frame(top)
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 8))
        left.rowconfigure(3, weight=1)
        ttk.Label(left, text="原始样本").grid(row=0, column=0, sticky="w")
        control = ttk.Frame(left)
        control.grid(row=1, column=0, sticky="ew", pady=4)
        ttk.Button(control, text="扫描", command=self.scan_samples).pack(side=tk.LEFT)
        self.filter_var = tk.StringVar(value="all")
        label_filter = ttk.Combobox(
            control,
            textvariable=self.filter_var,
            values=["all", *LABEL_NAMES],
            state="readonly",
            width=10,
        )
        label_filter.pack(side=tk.LEFT, padx=6)
        label_filter.bind("<<ComboboxSelected>>", lambda _event: self.apply_filter())
        ttk.Label(left, textvariable=self.sample_count_var).grid(row=2, column=0, sticky="w")

        self.tree = ttk.Treeview(left, columns=("label", "date", "scene", "file"), show="headings", height=20)
        for col, width in [("label", 70), ("date", 90), ("scene", 80), ("file", 160)]:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=width, anchor=tk.W)
        self.tree.grid(row=3, column=0, sticky="nsew")
        self.tree.bind("<<TreeviewSelect>>", self.on_sample_selected)
        left_scroll = ttk.Scrollbar(left, orient=tk.VERTICAL, command=self.tree.yview)
        left_scroll.grid(row=3, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=left_scroll.set)

        center = ttk.Frame(top)
        center.grid(row=1, column=1, sticky="nsew", padx=4)
        center.rowconfigure(0, weight=1)
        self.video_label = ttk.Label(center, anchor=tk.CENTER, background="#111111")
        self.video_label.grid(row=0, column=0, sticky="nsew")
        video_controls = ttk.Frame(center)
        video_controls.grid(row=1, column=0, sticky="ew", pady=8)
        ttk.Button(video_controls, text="播放/暂停", command=self.toggle_playback).pack(side=tk.LEFT)
        self.infer_button = ttk.Button(video_controls, text="RDK X5 推理", command=self.start_rdk_infer)
        self.infer_button.pack(side=tk.LEFT, padx=6)
        ttk.Label(video_controls, text="模型后端: RDK X5 BPU").pack(side=tk.RIGHT)

        right = ttk.Frame(top)
        right.grid(row=1, column=2, sticky="nsew", padx=(8, 0))
        result_grid = ttk.Frame(right)
        result_grid.pack(fill=tk.X)
        rows = [
            ("真实标签", self.true_label_var),
            ("预测等级", self.pred_var),
            ("置信度", self.conf_var),
            ("RDK耗时", self.infer_ms_var),
            ("投喂决策", self.decision_var),
        ]
        for row, (name, var) in enumerate(rows):
            ttk.Label(result_grid, text=name).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Label(result_grid, textvariable=var, font=("Microsoft YaHei UI", 10, "bold")).grid(row=row, column=1, sticky="w", pady=3)

        ttk.Separator(right).pack(fill=tk.X, pady=8)
        self.prob_vars: dict[str, tk.DoubleVar] = {}
        for name in LABEL_NAMES:
            ttk.Label(right, text=name).pack(anchor=tk.W)
            var = tk.DoubleVar(value=0.0)
            self.prob_vars[name] = var
            ttk.Progressbar(right, variable=var, maximum=100.0).pack(fill=tk.X, pady=(0, 5))

        ttk.Separator(right).pack(fill=tk.X, pady=8)
        ttk.Label(right, text="手动投喂").pack(anchor=tk.W)
        manual_frame = ttk.Frame(right)
        manual_frame.pack(fill=tk.X, pady=4)
        for action in MANUAL_ACTIONS:
            ttk.Button(
                manual_frame,
                text=action,
                command=lambda value=action: self.manual_override(value),
            ).pack(fill=tk.X, pady=2)

        ttk.Separator(right).pack(fill=tk.X, pady=8)
        metrics = (
            "板端验证: 80样本准确率 91.25%\n"
            "相邻等级准确率 98.75%\n"
            "平均推理 40.52 ms"
        )
        ttk.Label(right, text=metrics, justify=tk.LEFT).pack(anchor=tk.W)

        log_frame = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        log_frame.pack(fill=tk.BOTH, expand=False)
        ttk.Label(log_frame, text="运行日志").pack(anchor=tk.W)
        self.log_text = ScrolledText(log_frame, height=7, font=("Consolas", 9))
        self.log_text.pack(fill=tk.BOTH, expand=True)

    def log(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{stamp}] {message}\n")
        self.log_text.see(tk.END)
        self.root.update_idletasks()

    def scan_samples(self) -> None:
        self.log(f"扫描数据集: {self.raw_root}")
        self.samples = scan_raw_samples(self.raw_root)
        self.apply_filter()
        self.log(f"找到可配对样本: {len(self.samples)}")

    def apply_filter(self) -> None:
        label = self.filter_var.get()
        if label == "all":
            self.filtered_samples = list(self.samples)
        else:
            self.filtered_samples = [sample for sample in self.samples if sample.label_name == label]
        self.tree.delete(*self.tree.get_children())
        for index, sample in enumerate(self.filtered_samples):
            self.tree.insert(
                "",
                tk.END,
                iid=str(index),
                values=(sample.label_name, sample.date, sample.scene, sample.video_path.name),
            )
        self.sample_count_var.set(f"样本 {len(self.filtered_samples)} / {len(self.samples)}")
        if self.filtered_samples:
            first = self.tree.get_children()[0]
            self.tree.selection_set(first)
            self.tree.focus(first)
            self.on_sample_selected(None)

    def on_sample_selected(self, _event: object | None) -> None:
        selected = self.tree.selection()
        if not selected:
            return
        index = int(selected[0])
        if index >= len(self.filtered_samples):
            return
        self.selected_sample = self.filtered_samples[index]
        self.true_label_var.set(f"{self.selected_sample.label} ({self.selected_sample.label_name})")
        self.pred_var.set("-")
        self.conf_var.set("-")
        self.infer_ms_var.set("-")
        self.decision_var.set("-")
        for var in self.prob_vars.values():
            var.set(0.0)
        self.open_video(self.selected_sample.video_path)

    def open_video(self, path: Path) -> None:
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(str(path))
        self.playing = False
        self.show_video_frame(first_frame=True)

    def show_video_frame(self, first_frame: bool = False) -> None:
        if self.cap is None:
            return
        if first_frame:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
            if not ok or frame is None:
                return

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame_rgb)
        image.thumbnail((560, 420), RESAMPLE_LANCZOS)
        canvas = Image.new("RGB", (560, 420), (17, 17, 17))
        left = (560 - image.width) // 2
        top = (420 - image.height) // 2
        canvas.paste(image, (left, top))
        self.current_image = ImageTk.PhotoImage(canvas)
        self.video_label.configure(image=self.current_image)

        if self.playing:
            self.video_after_id = self.root.after(33, self.show_video_frame)

    def toggle_playback(self) -> None:
        if self.cap is None:
            return
        self.playing = not self.playing
        if self.playing:
            self.show_video_frame()
        elif self.video_after_id is not None:
            self.root.after_cancel(self.video_after_id)
            self.video_after_id = None

    def start_rdk_infer(self) -> None:
        if self.selected_sample is None:
            messagebox.showwarning("未选择样本", "请先选择一个样本。")
            return
        self.infer_button.configure(state=tk.DISABLED)
        self.status_var.set("正在进行 RDK X5 BPU 推理")
        self.log(f"开始推理: {self.selected_sample.sample_id}")
        thread = threading.Thread(target=self._infer_worker, args=(self.selected_sample,), daemon=True)
        thread.start()

    def _infer_worker(self, sample: RawSample) -> None:
        try:
            prepared = prepare_rdk_inputs(
                sample_id=sample.sample_id,
                video_path=sample.video_path,
                audio_path=sample.audio_path,
                output_root=self.output_root,
                audio_duration=float(self.args.audio_duration),
            )
            self.root.after(0, lambda: self.log("本地预处理完成，上传 audio/video tensor 到 RDK X5"))
            result = self.rdk_client.run_inference(prepared)
            action = feeding_action(result["pred_name"])
            record = {
                "time": datetime.now().isoformat(timespec="seconds"),
                "sample_id": sample.sample_id,
                "label": sample.label,
                "label_name": sample.label_name,
                "auto_action": action,
                "manual_action": None,
                **result,
            }
            append_jsonl(self.log_path, record)
            self.root.after(0, lambda: self.apply_infer_result(record))
        except Exception as exc:
            self.root.after(0, lambda error=exc: self.infer_failed(error))

    def apply_infer_result(self, result: dict[str, Any]) -> None:
        self.last_result = result
        self.pred_var.set(f"{result['pred']} ({result['pred_name']})")
        self.conf_var.set(f"{float(result['confidence']):.4f}")
        infer_ms = result.get("infer_ms")
        self.infer_ms_var.set("-" if infer_ms is None else f"{float(infer_ms):.3f} ms")
        self.decision_var.set(result["auto_action"])
        for index, name in enumerate(LABEL_NAMES):
            self.prob_vars[name].set(float(result["probs"][index]) * 100.0)
        self.status_var.set("RDK X5 BPU 推理")
        self.infer_button.configure(state=tk.NORMAL)
        self.log(
            f"RDK返回: pred={result['pred_name']} "
            f"conf={float(result['confidence']):.4f} action={result['auto_action']}"
        )
        self.log(f"日志已写入: {self.log_path}")

    def infer_failed(self, error: Exception) -> None:
        self.status_var.set("RDK X5 推理失败")
        self.infer_button.configure(state=tk.NORMAL)
        self.log(f"推理失败: {error}")
        messagebox.showerror("RDK X5 推理失败", str(error))

    def manual_override(self, action: str) -> None:
        sample_id = self.selected_sample.sample_id if self.selected_sample else None
        record = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "sample_id": sample_id,
            "manual_action": action,
            "last_pred": self.last_result.get("pred_name") if self.last_result else None,
        }
        append_jsonl(self.log_path, record)
        self.decision_var.set(f"手动: {action}")
        self.log(f"手动投喂: {action}")


def run_headless(args: argparse.Namespace) -> None:
    if not args.video_path or not args.audio_path:
        raise ValueError("--headless 需要同时提供 --video_path 和 --audio_path")
    video_path = Path(args.video_path)
    audio_path = Path(args.audio_path)
    sample_id = args.sample_id or video_path.stem.replace("_video_", "_")
    prepared = prepare_rdk_inputs(
        sample_id=sample_id,
        video_path=video_path,
        audio_path=audio_path,
        output_root=Path(args.local_output_root),
        audio_duration=float(args.audio_duration),
    )
    summary: dict[str, Any] = {
        "sample_id": sample_id,
        "prepared": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in prepared.items()
        },
    }
    if args.prepare_only:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    config = build_default_rdk_config()
    if args.ssh_host:
        config.host = args.ssh_host
    if args.ssh_user:
        config.user = args.ssh_user
    if args.remote_project_dir:
        config.project_dir = args.remote_project_dir
    if args.remote_model_file:
        config.model_file = args.remote_model_file

    started = time.time()
    result = RDKRemoteClient(config).run_inference(prepared)
    result["end_to_end_sec"] = time.time() - started
    result["auto_action"] = feeding_action(result["pred_name"])
    summary["result"] = result
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upper-computer demo for RDK X5 AV fusion")
    parser.add_argument("--headless", action="store_true", help="run one sample without GUI")
    parser.add_argument("--prepare_only", action="store_true", help="only generate audio/video bin files")
    parser.add_argument("--data_root", type=str, default=str(DEFAULT_RAW_DATA_ROOT))
    parser.add_argument("--local_output_root", type=str, default=str(DEFAULT_LOCAL_OUTPUT_ROOT))
    parser.add_argument("--video_path", type=str, default=None)
    parser.add_argument("--audio_path", type=str, default=None)
    parser.add_argument("--sample_id", type=str, default=None)
    parser.add_argument("--audio_duration", type=float, default=2.0)
    parser.add_argument("--ssh_host", type=str, default=None)
    parser.add_argument("--ssh_user", type=str, default=None)
    parser.add_argument("--remote_project_dir", type=str, default=None)
    parser.add_argument("--remote_model_file", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.headless:
        run_headless(args)
        return
    root = tk.Tk()
    UpperComputerApp(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()


