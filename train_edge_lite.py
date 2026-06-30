"""
AVEdgeLiteNet 轻量化训练脚本
RDK X5 边缘部署音视频双模态四分类

功能:
1. 按 date 分组划分 train/val，避免同一天数据同时进入训练和验证
2. 创建 AVEdgeLiteNet 模型
3. CrossEntropyLoss + AdamW + CosineAnnealingLR
4. 支持 AMP 混合精度训练
5. 保存 best/last checkpoint 和训练日志 CSV
6. 每类 val accuracy 和混淆矩阵统计
7. Early Stopping 防止过拟合
8. 轻量数据增强（视频 + 音频 Mel）

用法:
    python train_edge_lite.py --epochs 50 --batch_size 32 --num_workers 4 --amp
"""

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models import create_model, count_parameters
from data import AVDataset


LABEL_NAMES = ["none", "weak", "medium", "strong"]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_by_date(samples, val_ratio=0.2):
    """
    按 date 分组划分训练/验证集

    返回:
        train_ids: List[str]
        val_ids:   List[str]
        train_dates: List[str]
        val_dates:  List[str]
    """
    date_to_samples = defaultdict(list)
    for s in samples:
        date_to_samples[s["date"]].append(s["sample_id"])

    dates = list(date_to_samples.keys())

    if len(dates) >= 2:
        random.shuffle(dates)
        n_val = max(1, int(len(dates) * val_ratio))
        val_dates_set = set(dates[:n_val])

        train_ids = []
        val_ids = []
        train_dates = []
        val_dates = []
        for date, ids in date_to_samples.items():
            if date in val_dates_set:
                val_ids.extend(ids)
                val_dates.append(date)
            else:
                train_ids.extend(ids)
                train_dates.append(date)
    else:
        all_ids = [s["sample_id"] for s in samples]
        random.shuffle(all_ids)
        split_idx = int(len(all_ids) * (1 - val_ratio))
        train_ids = all_ids[:split_idx]
        val_ids = all_ids[split_idx:]
        train_dates = dates[:]
        val_dates = []

    return train_ids, val_ids, train_dates, val_dates


def count_per_label(sample_ids, samples_map):
    counts = {i: 0 for i in range(4)}
    for sid in sample_ids:
        label = samples_map[sid]["label"]
        if label in counts:
            counts[label] += 1
    return counts


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, batch in enumerate(loader):
        video = batch["video"].to(device)
        audio = batch["audio"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()

        if scaler is not None:
            with torch.amp.autocast("cuda"):
                logits = model(video, audio)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(video, audio)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * video.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += video.size(0)

        if (batch_idx + 1) % 5 == 0:
            print(f"    Batch [{batch_idx+1}/{len(loader)}]  "
                  f"loss={loss.item():.4f}  acc={correct/total:.4f}")

    avg_loss = total_loss / total
    acc = correct / total
    return avg_loss, acc


@torch.no_grad()
def validate(model, loader, criterion, device):
    """
    验证并返回整体指标 + 每类 accuracy + 混淆矩阵
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    num_classes = 4
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    for batch in loader:
        video = batch["video"].to(device)
        audio = batch["audio"].to(device)
        labels = batch["label"].to(device)

        if torch.cuda.is_available():
            with torch.amp.autocast("cuda"):
                logits = model(video, audio)
                loss = criterion(logits, labels)
        else:
            logits = model(video, audio)
            loss = criterion(logits, labels)

        total_loss += loss.item() * video.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += video.size(0)

        for gt, pd in zip(labels.cpu().numpy(), preds.cpu().numpy()):
            confusion[gt][pd] += 1

    avg_loss = total_loss / total
    overall_acc = correct / total

    per_class_acc = {}
    for c in range(num_classes):
        total_c = confusion[c].sum()
        if total_c > 0:
            per_class_acc[c] = confusion[c][c] / total_c
        else:
            per_class_acc[c] = 0.0

    return avg_loss, overall_acc, per_class_acc, confusion


def print_confusion_matrix(confusion, class_names):
    """
    在终端打印整齐的混淆矩阵表格。

    Args:
        confusion: shape [4,4] 的 numpy array，行=GT，列=Pred
        class_names: 类别名称列表，顺序固定为 ["none", "weak", "medium", "strong"]
    """
    n = len(class_names)
    col_width = 12

    header = "Confusion Matrix (rows=GT, cols=Pred):"
    print(f"\n{header}")
    print(" " * (col_width + 2) + "  ".join(f"{'pred_' + name:>{col_width}}".rstrip() for name in class_names))
    for i, name in enumerate(class_names):
        row_vals = "  ".join(f"{confusion[i][j]:>{col_width}}" for j in range(n))
        print(f"gt_{name:>{col_width - 3}}  {row_vals}")


def save_confusion_matrix_csv(confusion, class_names, save_path):
    """
    将混淆矩阵保存为 CSV 文件。

    Args:
        confusion: shape [4,4] 的 numpy array，行=GT，列=Pred
        class_names: 类别名称列表
        save_path: pathlib.Path，保存路径
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["gt/pred"] + [f"pred_{n}" for n in class_names])
        for i, name in enumerate(class_names):
            writer.writerow([f"gt_{name}"] + [int(confusion[i][j]) for j in range(len(class_names))])


def main():
    parser = argparse.ArgumentParser(description="AVEdgeLiteNet 轻量化训练")
    parser.add_argument("--data_root", type=str,
                        default=str(Path(__file__).resolve().parent / "datasets"),
                        help="datasets 根目录")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--amp", action="store_true", help="启用 AMP 混合精度训练")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.2,
                        help="按 date 划分时，验证集占总 date 数的比例")
    parser.add_argument("--early_stop_patience", type=int, default=5,
                        help="连续多少个 epoch 没有提升就停止训练")
    parser.add_argument("--use_augment", action="store_true",
                        help="启用训练集数据增强（视频 + 音频 Mel）")
    args = parser.parse_args()

    set_seed(args.seed)

    data_root = Path(args.data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"数据目录不存在: {data_root}")

    samples_path = data_root / "samples.json"
    stats_path = data_root / "stats.json"

    with open(samples_path, "r", encoding="utf-8") as f:
        all_samples = json.load(f)
    with open(stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)

    mel_mean = stats["mel_mean"]
    mel_std = stats["mel_std"]

    samples_map = {s["sample_id"]: s for s in all_samples}

    print("=" * 60)
    print("AVEdgeLiteNet 轻量化训练")
    print("=" * 60)
    print(f"数据目录: {data_root}")
    print(f"总样本数: {len(all_samples)}")
    print(f"Mel 标准化: mean={mel_mean:.4f}, std={mel_std:.4f}")
    print(f"Batch size: {args.batch_size}, Epochs: {args.epochs}, LR: {args.lr}")
    print(f"AMP 混合精度: {'启用' if args.amp else '禁用'}")
    print(f"数据增强: {'启用' if args.use_augment else '禁用'}")
    print("=" * 60)

    train_ids, val_ids, train_dates, val_dates = split_by_date(all_samples, val_ratio=args.val_ratio)

    train_per_label = count_per_label(train_ids, samples_map)
    val_per_label = count_per_label(val_ids, samples_map)

    print(f"\n划分结果:")
    print(f"  训练日期: {train_dates}")
    print(f"  验证日期: {val_dates}")
    print(f"  训练集 {len(train_ids)} 样本, 验证集 {len(val_ids)} 样本")
    print(f"  训练集每类: { {LABEL_NAMES[k]: v for k, v in train_per_label.items()} }")
    print(f"  验证集每类: { {LABEL_NAMES[k]: v for k, v in val_per_label.items()} }")

    train_dataset = AVDataset(
        data_root=str(data_root),
        split="train",
        train_ids=train_ids,
        mel_mean=mel_mean,
        mel_std=mel_std,
        use_augment=args.use_augment,
    )
    val_dataset = AVDataset(
        data_root=str(data_root),
        split="val",
        val_ids=val_ids,
        mel_mean=mel_mean,
        mel_std=mel_std,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"\n使用设备: {device}")

    model = create_model().to(device)
    total_params = count_parameters(model)
    print(f"模型参数量: {total_params:,} ({total_params * 4 / 1024 / 1024:.2f} MB)")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    scaler = torch.amp.GradScaler("cuda") if (args.amp and device.type == "cuda") else None

    proj_root = data_root.parent
    ckpt_dir = proj_root / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    log_dir = proj_root / "logs"
    log_dir.mkdir(exist_ok=True)

    log_csv = log_dir / "train_edge_lite_log.csv"
    write_header = not log_csv.exists()

    best_val_acc = 0.0
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        print(f"\nEpoch [{epoch}/{args.epochs}]")
        print("-" * 40)

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch
        )

        val_loss, val_overall_acc, per_class_acc, confusion = validate(
            model, val_loader, criterion, device
        )

        print_confusion_matrix(confusion, LABEL_NAMES)

        epoch_cm_path = log_dir / f"confusion_epoch_{epoch:03d}.csv"
        save_confusion_matrix_csv(confusion, LABEL_NAMES, epoch_cm_path)

        scheduler.step()
        epoch_time = time.time() - epoch_start

        print(f"\n  train_loss={train_loss:.4f}  train_acc={train_acc:.4f}")
        print(f"  val_loss={val_loss:.4f}  val_overall_acc={val_overall_acc:.4f}")
        print(f"  每类 val accuracy:")
        for c, name in enumerate(LABEL_NAMES):
            print(f"    [{c}] {name:8s}: {per_class_acc[c]:.4f}")
        print(f"  epoch_time={epoch_time:.1f}s  lr={scheduler.get_last_lr()[0]:.6f}")

        with open(log_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow([
                    "epoch", "train_loss", "train_acc",
                    "val_loss", "val_overall_acc",
                    "val_acc_none", "val_acc_weak", "val_acc_medium", "val_acc_strong",
                    "lr", "epoch_time_s"
                ])
                write_header = False
            writer.writerow([
                epoch,
                f"{train_loss:.6f}",
                f"{train_acc:.6f}",
                f"{val_loss:.6f}",
                f"{val_overall_acc:.6f}",
                f"{per_class_acc[0]:.6f}",
                f"{per_class_acc[1]:.6f}",
                f"{per_class_acc[2]:.6f}",
                f"{per_class_acc[3]:.6f}",
                f"{scheduler.get_last_lr()[0]:.8f}",
                f"{epoch_time:.2f}",
            ])

        ckpt = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_overall_acc": val_overall_acc,
            "per_class_acc": per_class_acc,
            "confusion": confusion,
            "train_dates": train_dates,
            "val_dates": val_dates,
            "args": vars(args),
        }

        torch.save(ckpt, ckpt_dir / "last_edge_lite.pth")

        if val_overall_acc > best_val_acc:
            best_val_acc = val_overall_acc
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(ckpt, ckpt_dir / "best_edge_lite.pth")
            best_cm_path = log_dir / "best_confusion_matrix.csv"
            save_confusion_matrix_csv(confusion, LABEL_NAMES, best_cm_path)
            print(f"  [保存] best_edge_lite.pth (val_overall_acc={val_overall_acc:.4f})")
            print(f"  [保存] best_confusion_matrix.csv")
        else:
            epochs_without_improvement += 1

        print(f"  best_epoch={best_epoch}  epochs_without_improvement={epochs_without_improvement}/{args.early_stop_patience}")

        if epochs_without_improvement >= args.early_stop_patience:
            print(f"\n  [Early Stopping] 连续 {epochs_without_improvement} 个 epoch 没有提升，停止训练。")
            break

    print("\n" + "=" * 60)
    print(f"训练完成! 最佳验证准确率: {best_val_acc:.4f} (Epoch {best_epoch})")
    print(f"Best checkpoint: {ckpt_dir / 'best_edge_lite.pth'}")
    print(f"Last checkpoint: {ckpt_dir / 'last_edge_lite.pth'}")
    print(f"训练日志: {log_csv}")
    print(f"Best confusion matrix: {log_dir / 'best_confusion_matrix.csv'}")
    print("=" * 60)


if __name__ == "__main__":
    main()


