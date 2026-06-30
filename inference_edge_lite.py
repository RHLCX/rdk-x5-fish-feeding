"""
AVEdgeLiteNet 推理脚本
加载 best_edge_lite.pth，对 samples.json 中指定样本或随机样本进行推理

用法:
    python inference_edge_lite.py
    python inference_edge_lite.py --checkpoint checkpoints/best_edge_lite.pth
    python inference_edge_lite.py --checkpoint checkpoints/best_edge_lite.pth --sample_id "2022_6_13_AM_100_none_000001"
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models import create_model
from data import AVDataset


LABEL_NAMES = ["none", "weak", "medium", "strong"]


def main():
    parser = argparse.ArgumentParser(description="AVEdgeLiteNet 推理")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(Path(__file__).resolve().parent / "checkpoints" / "best_edge_lite.pth"),
        help="模型 checkpoint 路径"
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=str(Path(__file__).resolve().parent / "datasets"),
        help="datasets 根目录"
    )
    parser.add_argument(
        "--sample_id",
        type=str,
        default=None,
        help="指定样本 ID 推理，若不指定则随机选一个"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="推理设备"
    )
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Checkpoint 不存在: {checkpoint_path}")
        print("请先运行训练脚本生成 checkpoint")
        return

    data_root = Path(args.data_root)

    samples_path = data_root / "samples.json"
    stats_path = data_root / "stats.json"

    with open(samples_path, "r", encoding="utf-8") as f:
        all_samples = json.load(f)
    with open(stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)

    mel_mean = stats["mel_mean"]
    mel_std = stats["mel_std"]

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print("AVEdgeLiteNet 推理")
    print("=" * 60)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"数据目录: {data_root}")
    print(f"设备: {device}")
    print("=" * 60)

    model = create_model().to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"\nCheckpoint 元信息:")
    print(f"  Epoch: {ckpt.get('epoch', 'N/A')}")
    print(f"  Val acc: {ckpt.get('val_acc', 'N/A'):.4f}" if isinstance(ckpt.get("val_acc"), float) else f"  Val acc: {ckpt.get('val_acc', 'N/A')}")

    if args.sample_id:
        target_id = args.sample_id
    else:
        import random
        target_id = random.choice(all_samples)["sample_id"]

    sample = next((s for s in all_samples if s["sample_id"] == target_id), None)
    if sample is None:
        print(f"未找到样本: {target_id}")
        return

    dataset = AVDataset(
        data_root=str(data_root),
        split="val",
        val_ids=[target_id],
        mel_mean=mel_mean,
        mel_std=mel_std,
    )

    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    for batch in loader:
        video = batch["video"].to(device)
        audio = batch["audio"].to(device)
        label = batch["label"].item()
        sid = batch["sample_id"][0]

        with torch.no_grad():
            logits = model(video, audio)
            probs = torch.softmax(logits, dim=1)

        pred = logits.argmax(dim=1).item()
        prob = probs[0]

        print(f"\n样本 ID: {sid}")
        print(f"真实标签: {label} ({LABEL_NAMES[label]})")
        print(f"预测类别: {pred} ({LABEL_NAMES[pred]})")
        print(f"\n各类别概率:")
        for i, name in enumerate(LABEL_NAMES):
            bar = "=" * int(prob[i].item() * 30)
            print(f"  [{i}] {name:8s}: {prob[i].item():.4f} {bar}")

        print(f"\n预测{'正确' if pred == label else '错误'}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()


