"""
论文风格音视频融合模型推理脚本

支持两种推理方式:
1. 已预处理数据集样本:
   python inference_paper_fusion.py
   python inference_paper_fusion.py --sample_id 2022_6_20_PM_100_none_013380
   python inference_paper_fusion.py --num_samples 8 --use_checkpoint_val_dates

2. 原始音视频文件:
   python inference_paper_fusion.py --video_path demo.mp4 --audio_path demo.wav

模型输入:
    video: [1, 8, 3, 224, 224]
    audio: [1, 1, 128, 128]

模型输出:
    none / weak / medium / strong 四分类概率
"""

import argparse
import json
import os
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import AVDataset
from models import create_model


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_ROOT / "datasets"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "av_cross_attention_modality_dropout_best.pth"

LABEL_NAMES = ["none", "weak", "medium", "strong"]
LABEL_NAME_TO_INT = {name: idx for idx, name in enumerate(LABEL_NAMES)}


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_device(device_name: str) -> torch.device:
    if device_name == "cuda" and not torch.cuda.is_available():
        print("[提示] 当前没有可用 CUDA，自动切换到 CPU。")
        return torch.device("cpu")
    return torch.device(device_name)


def format_float(value, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def load_model_from_checkpoint(checkpoint_path: Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {})

    model_name = ckpt.get("model_name", ckpt_args.get("model_name", "av_cross_attention"))
    num_frames = int(ckpt_args.get("num_frames", 8))

    model = create_model(
        model_name=model_name,
        num_classes=4,
        num_frames=num_frames,
        embed_dim=int(ckpt_args.get("embed_dim", 256)),
        num_heads=int(ckpt_args.get("num_heads", 4)),
        dropout=float(ckpt_args.get("dropout", 0.3)),
        use_modality_dropout=bool(ckpt_args.get("modality_dropout", False)),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    return model, ckpt, model_name, num_frames


def forward_model(model, model_name: str, video: torch.Tensor, audio: torch.Tensor, debug_shape: bool):
    if model_name == "audio_only":
        return model(audio)
    if model_name == "video_only":
        return model(video)
    return model(video, audio, debug_shape=debug_shape)


@torch.no_grad()
def predict_one(
    model,
    model_name: str,
    video: torch.Tensor,
    audio: torch.Tensor,
    device: torch.device,
    use_amp: bool = False,
    debug_shape: bool = False,
) -> Dict:
    if video.dim() == 4:
        video = video.unsqueeze(0)
    if audio.dim() == 3:
        audio = audio.unsqueeze(0)

    video = video.to(device)
    audio = audio.to(device)

    autocast_context = (
        torch.amp.autocast("cuda")
        if use_amp and device.type == "cuda"
        else nullcontext()
    )
    with autocast_context:
        logits = forward_model(model, model_name, video, audio, debug_shape=debug_shape)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu()

    pred = int(torch.argmax(probs).item())
    return {
        "pred": pred,
        "pred_name": LABEL_NAMES[pred],
        "confidence": float(probs[pred].item()),
        "probs": [float(x) for x in probs.tolist()],
    }


def print_prediction(result: Dict, sample_id: Optional[str] = None, label: Optional[int] = None):
    if sample_id:
        print(f"\n样本 ID: {sample_id}")

    if label is not None:
        print(f"真实标签: {label} ({LABEL_NAMES[label]})")

    print(f"预测等级: {result['pred']} ({result['pred_name']})")
    print(f"置信度:   {result['confidence']:.4f}")
    print("各类别概率:")
    for idx, name in enumerate(LABEL_NAMES):
        prob = result["probs"][idx]
        bar = "=" * int(prob * 30)
        print(f"  [{idx}] {name:8s}: {prob:.4f} {bar}")

    if label is not None:
        exact = result["pred"] == label
        adjacent = abs(result["pred"] - label) <= 1
        print(f"结果判断: {'完全正确' if exact else '不完全一致'}，相邻等级: {'是' if adjacent else '否'}")


def parse_label_filter(label_filter: Optional[str]) -> Optional[int]:
    if not label_filter:
        return None
    if label_filter.isdigit():
        label = int(label_filter)
        if label in range(len(LABEL_NAMES)):
            return label
    label_filter = label_filter.lower()
    if label_filter in LABEL_NAME_TO_INT:
        return LABEL_NAME_TO_INT[label_filter]
    raise ValueError(f"未知标签: {label_filter}，可选 0/1/2/3 或 none/weak/medium/strong")


def choose_dataset_ids(
    all_samples: List[Dict],
    ckpt: Dict,
    sample_id: Optional[str],
    num_samples: int,
    seed: int,
    use_checkpoint_val_dates: bool,
    label_filter: Optional[int],
) -> List[str]:
    sample_map = {s["sample_id"]: s for s in all_samples}

    if sample_id:
        sample_ids = [sid.strip() for sid in sample_id.split(",") if sid.strip()]
        missing = [sid for sid in sample_ids if sid not in sample_map]
        if missing:
            raise ValueError(f"未找到 sample_id: {missing}")
        return sample_ids

    candidates = list(all_samples)

    if use_checkpoint_val_dates:
        val_dates = set(ckpt.get("val_dates") or [])
        if val_dates:
            candidates = [s for s in candidates if s.get("date") in val_dates]
        else:
            print("[提示] checkpoint 中没有 val_dates，改为从全部样本中抽取。")

    if label_filter is not None:
        candidates = [s for s in candidates if int(s["label"]) == label_filter]

    if not candidates:
        raise ValueError("没有可用于推理的候选样本，请检查筛选条件。")

    rng = random.Random(seed)
    num = min(max(1, num_samples), len(candidates))
    return [s["sample_id"] for s in rng.sample(candidates, num)]


def run_dataset_inference(args, model, ckpt, model_name: str, device: torch.device) -> List[Dict]:
    data_root = Path(args.data_root)
    samples_path = data_root / "samples.json"
    stats_path = data_root / "stats.json"

    if not samples_path.exists():
        raise FileNotFoundError(f"samples.json 不存在: {samples_path}")
    if not stats_path.exists():
        raise FileNotFoundError(f"stats.json 不存在: {stats_path}")

    all_samples = load_json(samples_path)
    stats = load_json(stats_path)
    sample_map = {s["sample_id"]: s for s in all_samples}

    label_filter = parse_label_filter(args.filter_label)
    sample_ids = choose_dataset_ids(
        all_samples=all_samples,
        ckpt=ckpt,
        sample_id=args.sample_id,
        num_samples=args.num_samples,
        seed=args.seed,
        use_checkpoint_val_dates=args.use_checkpoint_val_dates,
        label_filter=label_filter,
    )

    dataset = AVDataset(
        data_root=str(data_root),
        split="val",
        val_ids=sample_ids,
        mel_mean=float(stats["mel_mean"]),
        mel_std=float(stats["mel_std"]),
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    print(f"\n数据目录: {data_root}")
    print(f"推理样本数: {len(dataset)}")
    print(f"Mel 标准化: mean={float(stats['mel_mean']):.6f}, std={float(stats['mel_std']):.6f}")

    records = []
    exact_correct = 0
    adjacent_correct = 0

    for batch in loader:
        sid = batch["sample_id"][0]
        label = int(batch["label"].item())
        result = predict_one(
            model=model,
            model_name=model_name,
            video=batch["video"],
            audio=batch["audio"],
            device=device,
            use_amp=args.amp,
            debug_shape=args.debug_shape,
        )
        print_prediction(result, sample_id=sid, label=label)

        result_record = {
            "sample_id": sid,
            "label": label,
            "label_name": LABEL_NAMES[label],
            **result,
        }
        records.append(result_record)
        exact_correct += int(result["pred"] == label)
        adjacent_correct += int(abs(result["pred"] - label) <= 1)

        sample = sample_map[sid]
        print(f"原始视频: {sample.get('original_video_path', 'N/A')}")
        print(f"原始音频: {sample.get('original_audio_path', 'N/A')}")

    if records:
        print("\n" + "=" * 60)
        print("批量推理汇总")
        print("=" * 60)
        print(f"完全准确率:   {exact_correct}/{len(records)} = {exact_correct / len(records):.4f}")
        print(f"相邻等级准确率: {adjacent_correct}/{len(records)} = {adjacent_correct / len(records):.4f}")

    return records


def read_video_to_tensor(video_path: Path, num_frames: int = 8, image_size: int = 224) -> torch.Tensor:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("需要安装 opencv-python 才能读取原始视频。") from exc

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"视频没有可读取帧: {video_path}")

    frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = []
    last_valid_frame = None

    for frame_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = cap.read()

        if ok and frame is not None:
            frame = frame[:, :, ::-1]
            frame = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
            last_valid_frame = frame
        else:
            frame = last_valid_frame

        if frame is None:
            cap.release()
            raise RuntimeError(f"视频首帧附近读取失败: {video_path}")

        frames.append(frame.astype(np.float32) / 255.0)

    cap.release()

    video_np = np.stack(frames, axis=0)
    return torch.from_numpy(video_np).permute(0, 3, 1, 2).float()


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
    mel_min = hz_to_mel_slaney(0.0)
    mel_max = hz_to_mel_slaney(sample_rate / 2)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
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


def load_wav_with_scipy(audio_path: Path, sample_rate: int) -> Tuple[np.ndarray, int]:
    from math import gcd
    from scipy import signal
    from scipy.io import wavfile

    sr, waveform = wavfile.read(str(audio_path))

    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    if np.issubdtype(waveform.dtype, np.integer):
        max_abs = max(abs(np.iinfo(waveform.dtype).min), np.iinfo(waveform.dtype).max)
        waveform = waveform.astype(np.float32) / float(max_abs)
    else:
        waveform = waveform.astype(np.float32)

    if sr != sample_rate:
        divisor = gcd(int(sr), int(sample_rate))
        up = sample_rate // divisor
        down = sr // divisor
        waveform = signal.resample_poly(waveform, up, down).astype(np.float32)
        sr = sample_rate

    return waveform, sr


def mel_spectrogram_db_with_scipy(
    waveform: np.ndarray,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    n_mels: int,
) -> np.ndarray:
    from scipy import signal

    pad = n_fft // 2
    padded = np.pad(waveform, (pad, pad), mode="constant")

    if padded.shape[0] < n_fft:
        padded = np.pad(padded, (0, n_fft - padded.shape[0]), mode="constant")

    n_frames = 1 + (padded.shape[0] - n_fft) // hop_length
    shape = (n_frames, n_fft)
    strides = (hop_length * padded.strides[0], padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(padded, shape=shape, strides=strides)

    window = signal.get_window("hann", n_fft, fftbins=True).astype(np.float32)
    spectrum = np.fft.rfft(frames * window[np.newaxis, :], n=n_fft, axis=1)
    power = (np.abs(spectrum) ** 2).T.astype(np.float32)

    mel_basis = build_mel_filterbank(sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels)
    mel_power = np.maximum(1e-10, np.dot(mel_basis, power))
    return power_to_db_like_librosa(mel_power)


def read_audio_to_tensor(
    audio_path: Path,
    mel_mean: float,
    mel_std: float,
    sample_rate: int = 16000,
    audio_duration: float = 2.0,
    mel_size: int = 128,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 128,
) -> torch.Tensor:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("需要安装 opencv-python 才能 resize Mel 频谱。") from exc

    try:
        import librosa
    except ImportError:
        librosa = None
        waveform, sr = load_wav_with_scipy(audio_path, sample_rate=sample_rate)
    else:
        waveform, sr = librosa.load(str(audio_path), sr=sample_rate, mono=True)

    if waveform.size == 0:
        raise RuntimeError(f"音频为空: {audio_path}")

    target_samples = int(sample_rate * audio_duration)
    if waveform.shape[0] > target_samples:
        waveform = waveform[:target_samples]
    elif waveform.shape[0] < target_samples:
        waveform = np.pad(waveform, (0, target_samples - waveform.shape[0]), mode="constant")

    if librosa is not None:
        mel_spec = librosa.feature.melspectrogram(
            y=waveform,
            sr=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    else:
        mel_spec_db = mel_spectrogram_db_with_scipy(
            waveform=waveform,
            sample_rate=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        )

    mel_resized = cv2.resize(mel_spec_db, (mel_size, mel_size), interpolation=cv2.INTER_LINEAR)
    mel_resized = mel_resized.astype(np.float32)
    mel_norm = (mel_resized - mel_mean) / (mel_std + 1e-8)

    return torch.from_numpy(mel_norm).unsqueeze(0).float()


def run_raw_file_inference(args, model, model_name: str, num_frames: int, device: torch.device) -> List[Dict]:
    if not args.video_path or not args.audio_path:
        raise ValueError("原始文件推理需要同时提供 --video_path 和 --audio_path。")

    video_path = Path(args.video_path)
    audio_path = Path(args.audio_path)
    data_root = Path(args.data_root)
    stats = load_json(data_root / "stats.json")

    if not video_path.exists():
        raise FileNotFoundError(f"视频文件不存在: {video_path}")
    if not audio_path.exists():
        raise FileNotFoundError(f"音频文件不存在: {audio_path}")

    print(f"\n原始视频: {video_path}")
    print(f"原始音频: {audio_path}")
    print(f"前处理: {num_frames} 帧, 224x224, 音频 16kHz/{args.audio_duration:.2f}s, Mel 128x128")

    video = read_video_to_tensor(video_path, num_frames=num_frames, image_size=224)
    audio = read_audio_to_tensor(
        audio_path,
        mel_mean=float(stats["mel_mean"]),
        mel_std=float(stats["mel_std"]),
        audio_duration=float(args.audio_duration),
    )

    result = predict_one(
        model=model,
        model_name=model_name,
        video=video,
        audio=audio,
        device=device,
        use_amp=args.amp,
        debug_shape=args.debug_shape,
    )
    print_prediction(result)

    return [{
        "video_path": str(video_path),
        "audio_path": str(audio_path),
        **result,
    }]


def save_records(path: Path, records: List[Dict], ckpt: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint": {
            "epoch": ckpt.get("epoch"),
            "model_name": ckpt.get("model_name"),
            "val_acc": float(ckpt["val_acc"]) if "val_acc" in ckpt else None,
            "adjacent_acc": float(ckpt["adjacent_acc"]) if "adjacent_acc" in ckpt else None,
        },
        "label_names": LABEL_NAMES,
        "records": records,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n已保存推理结果: {path}")


def main():
    parser = argparse.ArgumentParser(description="论文风格音视频融合模型推理")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT), help="checkpoint 路径")
    parser.add_argument("--data_root", type=str, default=str(DEFAULT_DATA_ROOT), help="datasets 根目录")
    parser.add_argument("--sample_id", type=str, default=None, help="指定 sample_id；多个可用英文逗号分隔")
    parser.add_argument("--num_samples", type=int, default=1, help="未指定 sample_id 时随机抽取样本数")
    parser.add_argument("--use_checkpoint_val_dates", action="store_true", help="只从 checkpoint 记录的验证日期中抽样")
    parser.add_argument("--filter_label", type=str, default=None, help="按标签筛选: 0/1/2/3 或 none/weak/medium/strong")
    parser.add_argument("--video_path", type=str, default=None, help="原始 mp4 视频路径")
    parser.add_argument("--audio_path", type=str, default=None, help="原始 wav 音频路径")
    parser.add_argument("--audio_duration", type=float, default=2.0, help="原始音频推理时截取/补齐的时长，默认 2 秒")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="推理设备")
    parser.add_argument("--amp", action="store_true", help="CUDA 推理时启用 AMP")
    parser.add_argument("--debug_shape", action="store_true", help="打印模型内部 shape")
    parser.add_argument("--seed", type=int, default=42, help="随机抽样种子")
    parser.add_argument("--save_json", type=str, default=None, help="保存推理结果 JSON")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint 不存在: {checkpoint_path}")

    device = resolve_device(args.device)
    model, ckpt, model_name, num_frames = load_model_from_checkpoint(checkpoint_path, device)

    print("=" * 60)
    print("论文风格音视频融合模型推理")
    print("=" * 60)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Model:      {model_name}")
    print(f"Epoch:      {ckpt.get('epoch', 'N/A')}")
    print(f"Val acc:    {format_float(ckpt.get('val_acc'))}")
    print(f"Adj acc:    {format_float(ckpt.get('adjacent_acc'))}")
    print(f"Device:     {device}")
    print("=" * 60)

    raw_mode = bool(args.video_path or args.audio_path)
    if raw_mode:
        records = run_raw_file_inference(args, model, model_name, num_frames, device)
    else:
        records = run_dataset_inference(args, model, ckpt, model_name, device)

    if args.save_json:
        save_records(Path(args.save_json), records, ckpt)

    print("\n推理完成。")


if __name__ == "__main__":
    main()


