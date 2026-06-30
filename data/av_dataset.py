"""
音视频双模态 Dataset
RDK X5 边缘部署轻量化训练流程配套 Dataset

数据源: datasets/
- samples.json       样本元数据列表
- stats.json         Mel 频谱统计 (mel_mean, mel_std)
- label_map.json     标签映射
- samples/           原始数据文件夹

每个样本包含:
- 8 张 RGB 图像: frame_00.jpg ~ frame_07.jpg
- 1 个 Mel 频谱图: mel.npy

返回格式:
{
    "video":   torch.Tensor [8, 3, 224, 224]  归一化到 [0,1]
    "audio":   torch.Tensor [1, 128, 128]     标准化 (mel - mean) / std
    "label":   torch.Tensor int64             类别标签 0~3
    "sample_id": str                          样本 ID
}
"""

import argparse
import json
import random
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset
from PIL import Image


LABEL_NAMES = ["none", "weak", "medium", "strong"]


# ----------------------------------------------------------------------
# 轻量数据增强函数
# ----------------------------------------------------------------------

def _apply_video_augment(video_np: np.ndarray) -> np.ndarray:
    """
    对视频帧进行轻量增强，8 帧使用一致的随机策略。

    Args:
        video_np: numpy array, shape [8, 224, 224, 3], dtype float32, range [0, 1]

    Returns:
        增强后的 numpy array, shape [8, 224, 224, 3], dtype float32, range [0, 1]
    """
    T, H, W, C = video_np.shape

    # --- 随机水平翻转（所有帧一致）---
    if random.random() < 0.5:
        video_np = video_np[:, :, ::-1, :].copy()

    # --- 随机亮度 ±15%（所有帧一致）---
    brightness_delta = random.uniform(-0.15, 0.15)
    video_np = np.clip(video_np + brightness_delta, 0.0, 1.0)

    # --- 随机对比度 ±15%（所有帧一致）---
    contrast_factor = random.uniform(0.85, 1.15)
    mean_val = video_np.mean()
    video_np = np.clip((video_np - mean_val) * contrast_factor + mean_val, 0.0, 1.0)

    # --- 小概率 Gaussian blur（所有帧一致，卷积核 3x3）---
    if random.random() < 0.1:
        kernel = np.array([
            [1, 2, 1],
            [2, 4, 2],
            [1, 2, 1]
        ], dtype=np.float32) / 16.0
        for t in range(T):
            frame = video_np[t]
            blurred = np.zeros_like(frame)
            for ch in range(C):
                channel = frame[:, :, ch]
                padded = np.pad(channel, 1, mode="edge")
                for i in range(H):
                    for j in range(W):
                        blurred[i, j, ch] = (
                            kernel[0, 0] * padded[i,     j    ] +
                            kernel[0, 1] * padded[i,     j + 1] +
                            kernel[0, 2] * padded[i,     j + 2] +
                            kernel[1, 0] * padded[i + 1, j    ] +
                            kernel[1, 1] * padded[i + 1, j + 1] +
                            kernel[1, 2] * padded[i + 1, j + 2] +
                            kernel[2, 0] * padded[i + 2, j    ] +
                            kernel[2, 1] * padded[i + 2, j + 1] +
                            kernel[2, 2] * padded[i + 2, j + 2]
                        )
            video_np[t] = np.clip(blurred, 0.0, 1.0)

    # --- 小概率高斯噪声（所有帧一致）---
    if random.random() < 0.1:
        noise = np.random.normal(0.0, 0.02, video_np.shape).astype(np.float32)
        video_np = np.clip(video_np + noise, 0.0, 1.0)

    return video_np


def _apply_audio_augment(mel: np.ndarray, mel_std: float) -> np.ndarray:
    """
    对 Mel 频谱图进行轻量增强。

    Args:
        mel: numpy array, shape [128, 128], dtype float32，已标准化 (mel - mean) / std
        mel_std: 用于将增强后的信号还原到线性尺度再计算 dB 增益

    Returns:
        增强后的 numpy array, shape [128, 128], dtype float32
    """
    # --- 随机增益 ±3 dB（所有帧一致）---
    gain_db = random.uniform(-3.0, 3.0)
    gain_linear = 10.0 ** (gain_db / 20.0)
    mel = mel * gain_linear

    # --- 轻微随机噪声（所有帧一致）---
    noise = np.random.normal(0.0, 0.05, mel.shape).astype(np.float32)
    mel = mel + noise

    # --- SpecAugment：随机时间轴遮挡（宽度 ≤ 12，最多 1 次）---
    if random.random() < 0.5:
        t_width = random.randint(1, 12)
        t_start = random.randint(0, 128 - t_width)
        mel[t_start:t_start + t_width, :] = 0.0

    # --- SpecAugment：随机频率轴遮挡（宽度 ≤ 8，最多 1 次）---
    if random.random() < 0.5:
        f_width = random.randint(1, 8)
        f_start = random.randint(0, 128 - f_width)
        mel[:, f_start:f_start + f_width] = 0.0

    return mel


# ----------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------

class AVDataset(Dataset):
    """
    音视频双模态数据集

    参数:
        data_root:  datasets 的根目录
                    例如: ./datasets
        split:      "train" 或 "val"，用于划分训练/验证集
        train_ids:  训练集 sample_id 列表
        val_ids:    验证集 sample_id 列表
        transform:   可选，视频帧的额外变换 (当前简单除 255)
        mel_mean:   Mel 频谱均值，用于标准化
        mel_std:    Mel 频谱标准差，用于标准化
        use_augment: 是否对训练集启用数据增强（验证集始终不启用）
    """

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        train_ids: Optional[List[str]] = None,
        val_ids: Optional[List[str]] = None,
        transform=None,
        mel_mean: float = 0.0,
        mel_std: float = 1.0,
        use_augment: bool = False,
    ):
        self.data_root = Path(data_root)
        self.split = split
        self.transform = transform
        self.mel_mean = mel_mean
        self.mel_std = mel_std
        self.use_augment = use_augment and (split == "train")

        samples_json_path = self.data_root / "samples.json"
        with open(samples_json_path, "r", encoding="utf-8") as f:
            all_samples = json.load(f)

        all_ids = set(s["sample_id"] for s in all_samples)

        if train_ids is not None:
            self.sample_ids = [sid for sid in train_ids if sid in all_ids]
        elif val_ids is not None:
            self.sample_ids = [sid for sid in val_ids if sid in all_ids]
        else:
            self.sample_ids = [s["sample_id"] for s in all_samples]

        self.samples_map = {s["sample_id"]: s for s in all_samples}

    def __len__(self) -> int:
        return len(self.sample_ids)

    def _load_video_frames(self, sample: Dict) -> np.ndarray:
        frames_dir = self.data_root / sample["frames_dir"]
        frames = []

        for frame_name in sample["frame_files"]:
            frame_path = frames_dir / frame_name
            img = Image.open(frame_path).convert("RGB")

            if img.size != (224, 224):
                img = img.resize((224, 224), Image.BILINEAR)

            img_np = np.array(img, dtype=np.float32) / 255.0
            frames.append(img_np)

        video_np = np.stack(frames, axis=0)
        return video_np

    def _load_audio_mel(self, sample: Dict) -> np.ndarray:
        mel_path = self.data_root / sample["mel_path"]
        mel = np.load(mel_path)
        mel = (mel - self.mel_mean) / (self.mel_std + 1e-8)
        return mel.astype(np.float32)

    def __getitem__(self, idx: int) -> Dict:
        sample_id = self.sample_ids[idx]
        sample = self.samples_map[sample_id]

        video_np = self._load_video_frames(sample)
        mel_np = self._load_audio_mel(sample)

        if self.use_augment:
            video_np = _apply_video_augment(video_np)
            mel_np = _apply_audio_augment(mel_np, self.mel_std)

        video = torch.from_numpy(video_np).permute(0, 3, 1, 2)
        audio = torch.from_numpy(mel_np).unsqueeze(0)
        label = sample["label"]

        return {
            "video": video,
            "audio": audio,
            "label": torch.tensor(label, dtype=torch.long),
            "sample_id": sample_id,
        }


def check_all_dataset(data_root: str) -> None:
    """
    完整检查数据集完整性并打印报告

    检查项:
    1. samples.json 是否存在
    2. stats.json 是否存在
    3. 每个样本的 frames_dir 是否存在
    4. frame_00.jpg ~ frame_07.jpg 是否全部存在
    5. 每张图片是否能用 PIL 正常打开并转 RGB
    6. mel.npy 是否存在
    7. mel.npy 是否能 np.load
    8. mel.npy shape 是否等于 (128, 128)
    9. label 是否在 0, 1, 2, 3

    打印:
    - 总样本数
    - 坏样本数
    - 每类样本数
    - 前 20 个坏样本及原因
    """
    data_root = Path(data_root)

    if not data_root.exists():
        print(f"[错误] 数据根目录不存在: {data_root}")
        return

    samples_json_path = data_root / "samples.json"
    stats_json_path = data_root / "stats.json"

    if not samples_json_path.exists():
        print(f"[错误] samples.json 不存在: {samples_json_path}")
        return
    print(f"[通过] samples.json 存在")

    if not stats_json_path.exists():
        print(f"[错误] stats.json 不存在: {stats_json_path}")
        return
    print(f"[通过] stats.json 存在")

    with open(samples_json_path, "r", encoding="utf-8") as f:
        all_samples = json.load(f)

    print(f"\n{'='*60}")
    print(f"数据集完整性检查报告: {data_root}")
    print(f"{'='*60}")

    total = len(all_samples)
    bad_samples = []
    label_counts = {0: 0, 1: 0, 2: 0, 3: 0}

    for idx, sample in enumerate(all_samples):
        sid = sample["sample_id"]
        label = sample.get("label")
        reasons = []

        if label in label_counts:
            label_counts[label] += 1
        else:
            reasons.append(f"label={label} 不在 [0,1,2,3] 中")

        frames_dir = data_root / sample["frames_dir"]
        if not frames_dir.exists():
            reasons.append("frames_dir 不存在")
        else:
            for frame_name in sample["frame_files"]:
                frame_path = frames_dir / frame_name
                if not frame_path.exists():
                    reasons.append(f"帧文件缺失: {frame_name}")
                    break
                try:
                    img = Image.open(frame_path)
                    img.verify()
                    img = Image.open(frame_path).convert("RGB")
                except Exception:
                    reasons.append(f"帧无法打开/RGB转换: {frame_name}")
                    break

        mel_path = data_root / sample["mel_path"]
        if not mel_path.exists():
            reasons.append("mel.npy 不存在")
        else:
            try:
                mel = np.load(mel_path)
            except Exception:
                reasons.append("mel.npy 无法加载")
            else:
                if mel.shape != (128, 128):
                    reasons.append(f"mel.shape={mel.shape}，期望 (128,128)")

        if reasons:
            bad_samples.append((sid, "; ".join(reasons)))

        if (idx + 1) % 1000 == 0:
            print(f"  已检查 {idx+1}/{total} 样本 ...")

    bad_count = len(bad_samples)
    good_count = total - bad_count

    print(f"\n{'='*60}")
    print(f"检查完成")
    print(f"总样本数: {total}")
    print(f"好样本数: {good_count}")
    print(f"坏样本数: {bad_count}")
    print(f"\n每类样本数:")
    for lid, name in enumerate(LABEL_NAMES):
        print(f"  [{lid}] {name:8s}: {label_counts[lid]}")

    if bad_samples:
        print(f"\n前 20 个坏样本:")
        for i, (sid, reason) in enumerate(bad_samples[:20]):
            print(f"  [{i+1}] {sid}")
            print(f"       原因: {reason}")
        if len(bad_samples) > 20:
            print(f"  ... 还有 {len(bad_samples) - 20} 个坏样本未列出")
    else:
        print(f"\n所有样本检查通过，无坏样本!")

    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AVDataset 工具")
    parser.add_argument(
        "--data_root",
        type=str,
        default=str(Path(__file__).parent.parent / "datasets"),
        help="datasets 根目录"
    )
    parser.add_argument(
        "--check_all",
        action="store_true",
        help="完整检查数据集完整性"
    )
    args = parser.parse_args()

    if args.check_all:
        check_all_dataset(args.data_root)
    else:
        data_root = Path(args.data_root)

        stats_path = data_root / "stats.json"
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
        mel_mean = stats["mel_mean"]
        mel_std = stats["mel_std"]

        samples_path = data_root / "samples.json"
        with open(samples_path, "r", encoding="utf-8") as f:
            all_samples = json.load(f)

        all_ids = [s["sample_id"] for s in all_samples]
        train_ids = all_ids[:15]
        val_ids = all_ids[15:17]

        print(f"数据根目录: {data_root}")
        print(f"Mel mean: {mel_mean:.4f}, Mel std: {mel_std:.4f}")
        print(f"训练样本数: {len(train_ids)}, 验证样本数: {len(val_ids)}")

        train_dataset = AVDataset(
            data_root=str(data_root),
            split="train",
            train_ids=train_ids,
            mel_mean=mel_mean,
            mel_std=mel_std,
        )

        val_dataset = AVDataset(
            data_root=str(data_root),
            split="val",
            val_ids=val_ids,
            mel_mean=mel_mean,
            mel_std=mel_std,
        )

        print(f"\n训练集大小: {len(train_dataset)}")
        print(f"验证集大小: {len(val_dataset)}")

        print("\n测试加载第一个训练样本:")
        item = train_dataset[0]
        print(f"  video shape: {list(item['video'].shape)}")
        print(f"  audio shape: {list(item['audio'].shape)}")
        print(f"  label: {item['label'].item()}")
        print(f"  sample_id: {item['sample_id']}")
        print(f"  video dtype: {item['video'].dtype}, range: [{item['video'].min():.3f}, {item['video'].max():.3f}]")
        print(f"  audio dtype: {item['audio'].dtype}, range: [{item['audio'].min():.3f}, {item['audio'].max():.3f}]")

        print("\n" + "=" * 60)
        print("Dataset 测试通过")
        print("=" * 60)


