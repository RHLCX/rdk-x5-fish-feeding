"""
音视频双模态数据预处理脚本
鱼群摄食强度四分类 - 水下摄像头 + 水听器

功能：
1. 扫描 audio_dataset 中的所有 wav 文件，匹配对应的 mp4 视频
2. 视频处理：均匀抽取 8 帧，resize 到 224x224，保存为 jpg
3. 音频处理：2 秒音频生成 Mel 频谱图，resize 到 128x128，保存为 npy
4. 支持断点续跑（严格完整性检查）
5. 支持多进程并行处理
6. 生成 samples.json、stats.json、failed_samples.json、label_map.json
"""

import argparse
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool, cpu_count
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np

warnings.filterwarnings("ignore")


# ============================================================
# 标签映射
# ============================================================
LABEL_NAME_TO_INT = {
    "none": 0,
    "weak": 1,
    "medium": 2,
    "strong": 3,
}


# ============================================================
# 默认参数
# ============================================================
DEFAULT_RAW_ROOT = Path(
    r"<RAW_AUDIO_VIDEO_DATASET_ROOT>"
)
DEFAULT_OUTPUT_ROOT = Path(
    r"datasets"
)

DEFAULT_NUM_FRAMES = 8
DEFAULT_IMAGE_SIZE = 224
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_AUDIO_DURATION = 2.0
DEFAULT_MEL_SIZE = 128


# ============================================================
# Step 1: 扫描音频-视频对
# ============================================================
def scan_pairs(raw_root: Path):
    """
    扫描 audio_dataset 中的所有 wav 文件，匹配 video_dataset 中的 mp4。

    返回: list of dict，含 audio_path, video_path, date, time_slot, label_name, audio_stem
    """
    audio_root = raw_root / "audio_dataset"
    video_root = raw_root / "video_dataset"

    if not audio_root.exists():
        raise FileNotFoundError(f"Audio root not found: {audio_root}")
    if not video_root.exists():
        raise FileNotFoundError(f"Video root not found: {video_root}")

    pairs = []

    # 遍历 audio_dataset/date/time_slot/label/*.wav
    for date_dir in sorted(audio_root.iterdir()):
        if not date_dir.is_dir():
            continue
        date_name = date_dir.name  # e.g. "2022_6_13"

        for time_slot_dir in sorted(date_dir.iterdir()):
            if not time_slot_dir.is_dir():
                continue
            time_slot_name = time_slot_dir.name  # e.g. "AM_100"

            for label_dir in sorted(time_slot_dir.iterdir()):
                if not label_dir.is_dir():
                    continue
                label_name = label_dir.name  # e.g. "none"

                if label_name not in LABEL_NAME_TO_INT:
                    print(f"  [WARN] Unknown label '{label_name}' in {label_dir}, skipping.")
                    continue

                for wav_path in sorted(label_dir.glob("*.wav")):
                    audio_stem = wav_path.stem  # e.g. "14_audio_72"

                    # 构建视频路径：取 audio 相对路径，拼到 video_dataset 下
                    # audio_path: audio_root / date / time_slot / label / xxx_audio_y.wav
                    # 视频在: video_root / date / time_slot / label / xxx_video_y.mp4
                    rel_path = wav_path.relative_to(audio_root)  # e.g. 2022_6_13/AM_100/none/13_audio_1.wav
                    video_rel = rel_path.parent / f"{audio_stem.replace('audio', 'video')}.mp4"
                    mp4_path = video_root / video_rel

                    pairs.append({
                        "audio_path": wav_path,
                        "video_path": mp4_path,
                        "date": date_name,
                        "time_slot": time_slot_name,
                        "label_name": label_name,
                        "audio_stem": audio_stem,
                    })

    return pairs


# ============================================================
# Step 2: 生成 sample_id
# ============================================================
def make_sample_id(date: str, time_slot: str, label_name: str, index: int) -> str:
    """
    生成稳定、唯一、可读性好的 sample_id。
    格式: {date}_{time_slot}_{label_name}_{index:06d}
    示例: 2022_6_14_AM_70_medium_000072
    """
    return f"{date}_{time_slot}_{label_name}_{index:06d}"


# ============================================================
# Step 3: 视频处理
# ============================================================
def process_video(
    video_path: Path,
    frames_dir: Path,
    num_frames: int = 8,
    image_size: int = 224,
) -> dict:
    """
    读取 mp4，均匀抽取 num_frames 帧，resize 到 image_size，保存为 jpg。

    返回:
        success: bool
        message: str
        frame_files: list of str (on success) or None
    """
    frames_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"success": False, "message": "cannot_open_video", "frame_files": None}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return {"success": False, "message": "video_no_frames", "frame_files": None}

    # 计算均匀抽帧的帧索引
    frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

    saved_files = []
    last_valid_frame = None

    for i, frame_idx in enumerate(frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()

        if ret and frame is not None:
            # BGR -> RGB
            frame = frame[:, :, ::-1]
            # Resize
            frame = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
            last_valid_frame = frame
        else:
            # 抽帧失败，尝试读取附近帧
            found = False
            for offset in range(1, 5):
                for delta in [offset, -offset]:
                    target = frame_idx + delta
                    if 0 <= target < total_frames:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                        ret2, frame2 = cap.read()
                        if ret2 and frame2 is not None:
                            frame = frame2[:, :, ::-1]
                            frame = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
                            last_valid_frame = frame
                            found = True
                            break
                if found:
                    break

            if not found:
                # 无法读取该帧，使用上一帧替代
                if last_valid_frame is not None:
                    frame = last_valid_frame
                else:
                    cap.release()
                    return {"success": False, "message": "cannot_read_any_frame", "frame_files": None}

        frame_filename = f"frame_{i:02d}.jpg"
        frame_path = frames_dir / frame_filename

        # 用 PIL 保存 RGB jpg（PIL 写 RGB 比 cv2 写 BGR 更直观）
        try:
            from PIL import Image
            pil_img = Image.fromarray(frame)
            pil_img.save(frame_path, format="JPEG", quality=95)
        except Exception:
            # fallback: 用 cv2 保存（BGR）
            try:
                cv2.imwrite(str(frame_path), frame[:, :, ::-1])
            except Exception:
                cap.release()
                return {"success": False, "message": "save_frame_failed", "frame_files": None}

        saved_files.append(frame_filename)

    cap.release()

    if len(saved_files) != num_frames:
        return {"success": False, "message": "frame_count_mismatch", "frame_files": None}

    return {"success": True, "message": "ok", "frame_files": saved_files}


# ============================================================
# Step 4: 音频处理
# ============================================================
def process_audio(
    audio_path: Path,
    output_path: Path,
    sample_rate: int = 16000,
    audio_duration: float = 2.0,
    mel_size: int = 128,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 128,
) -> dict:
    """
    读取 wav，转单声道，重采样到 sample_rate，固定 audio_duration 秒，
    生成 Mel Spectrogram，resize 到 mel_size x mel_size，保存为 npy。

    返回:
        success: bool
        message: str
        mel_shape: tuple (on success) or None
    """
    try:
        import librosa
    except ImportError:
        return {"success": False, "message": "librosa_not_installed", "mel_shape": None}

    target_samples = int(sample_rate * audio_duration)

    try:
        # librosa.load 自动重采样到 sr，转单声道
        waveform, sr = librosa.load(str(audio_path), sr=sample_rate, mono=True)
    except Exception as e:
        return {"success": False, "message": f"load_audio_error: {e}", "mel_shape": None}

    if waveform.size == 0:
        return {"success": False, "message": "empty_audio", "mel_shape": None}

    # 固定长度
    if waveform.shape[0] > target_samples:
        waveform = waveform[:target_samples]
    elif waveform.shape[0] < target_samples:
        waveform = np.pad(waveform, (0, target_samples - waveform.shape[0]), mode="constant")

    try:
        mel_spec = librosa.feature.melspectrogram(
            y=waveform,
            sr=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        )
    except Exception as e:
        return {"success": False, "message": f"mel_error: {e}", "mel_shape": None}

    # 转 dB
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    # Resize 到 mel_size x mel_size (H, W) = (n_mels, time)
    mel_resized = cv2.resize(
        mel_spec_db, (mel_size, mel_size), interpolation=cv2.INTER_LINEAR
    )
    mel_resized = mel_resized.astype(np.float32)

    try:
        np.save(output_path, mel_resized)
    except Exception as e:
        return {"success": False, "message": f"save_mel_error: {e}", "mel_shape": None}

    # 验证 shape
    try:
        loaded = np.load(output_path)
        if loaded.shape != (mel_size, mel_size):
            return {
                "success": False,
                "message": f"mel_shape_mismatch_expected_{mel_size}x{mel_size}_got_{loaded.shape}",
                "mel_shape": None,
            }
    except Exception as e:
        return {"success": False, "message": f"verify_mel_error: {e}", "mel_shape": None}

    return {
        "success": True,
        "message": "ok",
        "mel_shape": tuple(loaded.shape),
    }


# ============================================================
# Step 5: 完整性检查
# ============================================================
def is_sample_complete(sample_dir: Path, num_frames: int = 8, mel_size: int = 128) -> bool:
    """
    严格检查样本是否完整处理。
    必须同时满足：
    1. frames/frame_00.jpg ~ frame_07.jpg 全部存在且可读
    2. mel.npy 存在
    3. mel.npy 可 np.load
    4. mel.npy shape == (mel_size, mel_size)
    5. meta.json 存在
    """
    frames_dir = sample_dir / "frames"
    mel_path = sample_dir / "mel.npy"
    meta_path = sample_dir / "meta.json"

    # 1. 检查所有帧
    for i in range(num_frames):
        frame_path = frames_dir / f"frame_{i:02d}.jpg"
        if not frame_path.exists():
            return False
        try:
            from PIL import Image
            img = Image.open(frame_path)
            img.verify()
        except Exception:
            return False

    # 2-4. 检查 mel.npy
    if not mel_path.exists():
        return False
    try:
        mel = np.load(mel_path)
        if mel.shape != (mel_size, mel_size):
            return False
    except Exception:
        return False

    # 5. 检查 meta.json
    if not meta_path.exists():
        return False
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            json.load(f)
    except Exception:
        return False

    return True


# ============================================================
# Step 6: 处理单个样本
# ============================================================
def process_one_sample(args) -> dict:
    """
    处理一对音频+视频样本。
    args 为 tuple，包含所有参数。
    返回: dict
    """
    (
        audio_path,
        video_path,
        sample_id,
        label_name,
        label,
        date,
        time_slot,
        sample_dir,
        frames_dir,
        mel_path,
        meta_path,
        num_frames,
        image_size,
        sample_rate,
        audio_duration,
        mel_size,
        n_fft,
        hop_length,
        n_mels,
    ) = args

    import shutil

    result = {
        "sample_id": sample_id,
        "label": label,
        "label_name": label_name,
        "date": date,
        "time_slot": time_slot,
        "original_audio_path": str(audio_path),
        "original_video_path": str(video_path),
        "success": False,
        "reason": "",
        "frame_files": None,
        "mel_path": str(mel_path),
        "meta_path": str(meta_path),
    }

    # -- 完整性检查 --
    if is_sample_complete(sample_dir, num_frames, mel_size):
        result["success"] = True
        result["reason"] = "skipped_existing"
        result["frame_files"] = [f"frame_{i:02d}.jpg" for i in range(num_frames)]
        return result

    # -- 清理旧的不完整残留 --
    if sample_dir.exists():
        shutil.rmtree(sample_dir)

    sample_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    # -- 视频处理 --
    video_result = process_video(
        video_path=video_path,
        frames_dir=frames_dir,
        num_frames=num_frames,
        image_size=image_size,
    )

    if not video_result["success"]:
        result["reason"] = f"video: {video_result['message']}"
        if sample_dir.exists():
            shutil.rmtree(sample_dir)
        return result

    frame_files = video_result["frame_files"]

    # -- 音频处理 --
    audio_result = process_audio(
        audio_path=audio_path,
        output_path=mel_path,
        sample_rate=sample_rate,
        audio_duration=audio_duration,
        mel_size=mel_size,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    )

    if not audio_result["success"]:
        result["reason"] = f"audio: {audio_result['message']}"
        if sample_dir.exists():
            shutil.rmtree(sample_dir)
        return result

    # -- 写入 meta.json --
    meta = {
        "sample_id": sample_id,
        "label": label,
        "label_name": label_name,
        "date": date,
        "time_slot": time_slot,
        "audio_path": str(audio_path),
        "video_path": str(video_path),
        "num_frames": num_frames,
        "image_size": image_size,
        "mel_shape": list(audio_result["mel_shape"]),
        "audio_sample_rate": sample_rate,
        "audio_duration_sec": audio_duration,
    }

    try:
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
    except Exception as e:
        result["reason"] = f"meta_write_error: {e}"
        if sample_dir.exists():
            shutil.rmtree(sample_dir)
        return result

    # -- 再次完整性验证 --
    if not is_sample_complete(sample_dir, num_frames, mel_size):
        result["reason"] = "post_check_failed"
        if sample_dir.exists():
            shutil.rmtree(sample_dir)
        return result

    result["success"] = True
    result["reason"] = "ok"
    result["frame_files"] = frame_files
    return result


# ============================================================
# Step 7: 构建任务参数
# ============================================================
def build_task_args(pairs, output_root, args):
    """构建所有任务的参数列表。"""
    tasks = []
    for idx, pair in enumerate(pairs):
        audio_path = pair["audio_path"]
        video_path = pair["video_path"]
        date = pair["date"]
        time_slot = pair["time_slot"]
        label_name = pair["label_name"]

        sample_id = make_sample_id(date, time_slot, label_name, idx + 1)

        sample_dir = output_root / "samples" / sample_id
        frames_dir = sample_dir / "frames"
        mel_path = sample_dir / "mel.npy"
        meta_path = sample_dir / "meta.json"

        tasks.append((
            audio_path,
            video_path,
            sample_id,
            label_name,
            LABEL_NAME_TO_INT[label_name],
            date,
            time_slot,
            sample_dir,
            frames_dir,
            mel_path,
            meta_path,
            args.num_frames,
            args.image_size,
            args.sample_rate,
            args.audio_duration,
            args.mel_size,
            1024,   # n_fft
            256,   # hop_length
            128,   # n_mels
        ))
    return tasks


# ============================================================
# Step 8: 计算统计信息
# ============================================================
def compute_stats(samples_list, output_root, mel_size):
    """计算 Mel 频谱图的 mean 和 std。"""
    print("\n[Stats] Computing mel statistics...")

    mel_values = []
    for entry in samples_list:
        mel_path = output_root / entry["mel_path"]
        if mel_path.exists():
            try:
                mel = np.load(mel_path)
                mel_values.append(mel.flatten())
            except Exception:
                pass

    if mel_values:
        all_mel = np.concatenate(mel_values).astype(np.float64)
        mel_mean = float(np.mean(all_mel))
        mel_std = float(np.std(all_mel))
    else:
        mel_mean = 0.0
        mel_std = 1.0

    # 每类成功样本数
    label_counts = defaultdict(int)
    for entry in samples_list:
        label_counts[entry["label_name"]] += 1

    # 每天成功样本数
    date_counts = defaultdict(int)
    for entry in samples_list:
        date_counts[entry["date"]] += 1

    stats = {
        "total_pairs_scanned": 0,
        "success_count": len(samples_list),
        "failure_count": 0,
        "per_label_success": dict(label_counts),
        "per_date_success": dict(sorted(date_counts.items())),
        "mel_mean": round(mel_mean, 6),
        "mel_std": round(mel_std, 6),
    }

    return stats


# ============================================================
# Step 9: 主函数
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="音视频双模态数据预处理")
    parser.add_argument(
        "--raw_root",
        type=str,
        default=str(DEFAULT_RAW_ROOT),
        help="原始数据集根目录",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default=str(DEFAULT_OUTPUT_ROOT),
        help="输出根目录",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=DEFAULT_NUM_FRAMES,
        help="每样本抽取帧数",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help="帧图像 resize 尺寸",
    )
    parser.add_argument(
        "--sample_rate",
        type=int,
        default=DEFAULT_SAMPLE_RATE,
        help="音频重采样率",
    )
    parser.add_argument(
        "--audio_duration",
        type=float,
        default=DEFAULT_AUDIO_DURATION,
        help="音频固定时长（秒）",
    )
    parser.add_argument(
        "--mel_size",
        type=int,
        default=DEFAULT_MEL_SIZE,
        help="Mel 频谱图 resize 尺寸",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, cpu_count() - 2),
        help="并行进程数",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="强制重新处理所有样本，忽略断点续跑",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="仅处理前 N 个样本（用于测试）",
    )
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    output_root = Path(args.output_root)

    print("=" * 60)
    print("  音视频双模态数据预处理脚本")
    print("=" * 60)
    print(f"  Raw Root:    {raw_root}")
    print(f"  Output Root: {output_root}")
    print(f"  Num Frames:  {args.num_frames}")
    print(f"  Image Size:  {args.image_size}x{args.image_size}")
    print(f"  Sample Rate: {args.sample_rate} Hz")
    print(f"  Audio Dur:   {args.audio_duration} s")
    print(f"  Mel Size:    {args.mel_size}x{args.mel_size}")
    print(f"  Workers:     {args.workers}")
    print(f"  Force:       {args.force}")
    print(f"  Limit:       {args.limit}")
    print("=" * 60)

    # -- Step 1: 扫描 --
    print("\n[Step 1] 扫描音频-视频对...")
    try:
        pairs = scan_pairs(raw_root)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    total_pairs = len(pairs)
    print(f"[Scan] 共扫描到 {total_pairs} 对音频-视频样本")

    if total_pairs == 0:
        print("[WARN] 未找到任何样本，请检查路径是否正确。")
        sys.exit(0)

    # 标签分布
    label_dist = defaultdict(int)
    for p in pairs:
        label_dist[p["label_name"]] += 1
    print("[Scan] 标签分布:")
    for name in ["none", "weak", "medium", "strong"]:
        print(f"       {name}: {label_dist[name]}")

    # limit
    if args.limit is not None:
        pairs = pairs[: args.limit]
        print(f"\n[Limit] 仅处理前 {len(pairs)} 个样本")

    # force: 清理所有样本
    if args.force:
        samples_dir = output_root / "samples"
        if samples_dir.exists():
            import shutil
            print(f"\n[Force] 删除已有样本目录: {samples_dir}")
            shutil.rmtree(samples_dir)

    # 创建输出目录
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "samples").mkdir(parents=True, exist_ok=True)

    # -- Step 2: 构建任务参数 --
    print(f"\n[Step 2] 构建 {len(pairs)} 个处理任务...")
    tasks = build_task_args(pairs, output_root, args)

    # -- Step 3: 多进程处理 --
    print(f"\n[Step 3] 启动 {args.workers} 个进程并行处理...")

    start_time = time.time()
    results = []

    if args.workers == 1:
        for i, task in enumerate(tasks):
            r = process_one_sample(task)
            results.append(r)
            if (i + 1) % 10 == 0 or (i + 1) == len(tasks):
                print(f"  进度: {i+1}/{len(tasks)}")
    else:
        with Pool(processes=args.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(process_one_sample, tasks)):
                results.append(r)
                if (i + 1) % 20 == 0 or (i + 1) == len(tasks):
                    elapsed = time.time() - start_time
                    rate = (i + 1) / elapsed if elapsed > 0 else 0
                    eta = (len(tasks) - i - 1) / rate if rate > 0 else 0
                    print(
                        f"  进度: {i+1}/{len(tasks)} | "
                        f"速率: {rate:.1f}/s | "
                        f"已用: {elapsed:.0f}s | "
                        f"剩余: {eta:.0f}s"
                    )

    elapsed_total = time.time() - start_time
    print(f"\n[Done] 处理完成，总耗时: {elapsed_total:.1f}s")

    # -- Step 4: 汇总结果 --
    print("\n[Step 4] 汇总结果...")

    success_results = [r for r in results if r["success"] and r["reason"] != "skipped_existing"]
    skipped_results = [r for r in results if r["success"] and r["reason"] == "skipped_existing"]
    failed_results = [r for r in results if not r["success"]]

    print(f"  成功处理(新增): {len(success_results)}")
    print(f"  跳过(已存在):  {len(skipped_results)}")
    print(f"  失败:          {len(failed_results)}")

    # -- Step 5: 生成 samples.json --
    print("\n[Step 5] 生成 samples.json...")
    samples_list = []
    for r in results:
        if not r["success"]:
            continue
        frame_files = [f"frame_{i:02d}.jpg" for i in range(args.num_frames)]
        samples_list.append({
            "sample_id": r["sample_id"],
            "label": r["label"],
            "label_name": r["label_name"],
            "date": r["date"],
            "time_slot": r["time_slot"],
            "frames_dir": f"samples/{r['sample_id']}/frames",
            "frame_files": frame_files,
            "mel_path": f"samples/{r['sample_id']}/mel.npy",
            "meta_path": f"samples/{r['sample_id']}/meta.json",
            "original_audio_path": r["original_audio_path"],
            "original_video_path": r["original_video_path"],
        })

    samples_list_sorted = sorted(samples_list, key=lambda x: x["sample_id"])

    samples_json_path = output_root / "samples.json"
    with open(samples_json_path, "w", encoding="utf-8") as f:
        json.dump(samples_list_sorted, f, ensure_ascii=False, indent=2)
    print(f"  已保存: {samples_json_path}")
    print(f"  样本总数: {len(samples_list_sorted)}")

    # -- Step 6: 生成 failed_samples.json --
    print("\n[Step 6] 生成 failed_samples.json...")
    failed_list = []
    for r in failed_results:
        failed_list.append({
            "sample_id": r["sample_id"],
            "label_name": r["label_name"],
            "audio_path": r["original_audio_path"],
            "video_path": r["original_video_path"],
            "reason": r["reason"],
        })

    failed_json_path = output_root / "failed_samples.json"
    if failed_list:
        with open(failed_json_path, "w", encoding="utf-8") as f:
            json.dump(failed_list, f, ensure_ascii=False, indent=2)
        print(f"  已保存: {failed_json_path}")
        print(f"  失败总数: {len(failed_list)}")
    else:
        if failed_json_path.exists():
            failed_json_path.unlink()
        print("  无失败样本，未生成 failed_samples.json")

    # -- Step 7: 生成 label_map.json --
    print("\n[Step 7] 生成 label_map.json...")
    label_map_path = output_root / "label_map.json"
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(LABEL_NAME_TO_INT, f, ensure_ascii=False, indent=2)
    print(f"  已保存: {label_map_path}")

    # -- Step 8: 生成 stats.json --
    print("\n[Step 8] 计算统计信息并生成 stats.json...")
    stats = compute_stats(samples_list_sorted, output_root, args.mel_size)
    stats["total_pairs_scanned"] = total_pairs
    stats["failure_count"] = len(failed_results)

    label_success = defaultdict(int)
    for s in samples_list_sorted:
        label_success[s["label_name"]] += 1
    stats["per_label_success"] = dict(label_success)

    stats_json_path = output_root / "stats.json"
    with open(stats_json_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"  已保存: {stats_json_path}")

    # -- 最终摘要 --
    print("\n" + "=" * 60)
    print("  处理完成 - 最终摘要")
    print("=" * 60)
    print(f"  扫描总对数:     {total_pairs}")
    print(f"  成功(新增):     {len(success_results)}")
    print(f"  跳过(已存在):   {len(skipped_results)}")
    print(f"  失败:           {len(failed_results)}")
    print(f"  成功率:         {len(samples_list_sorted)/total_pairs*100:.1f}%")
    print(f"  每类成功数:")
    for name in ["none", "weak", "medium", "strong"]:
        cnt = label_success.get(name, 0)
        print(f"    {name}: {cnt}")
    print(f"\n  Mel 均值:      {stats['mel_mean']:.4f}")
    print(f"  Mel 标准差:    {stats['mel_std']:.4f}")
    print(f"\n  输出文件:")
    print(f"    samples.json:        {samples_json_path}")
    print(f"    failed_samples.json:  {failed_json_path}")
    print(f"    label_map.json:       {label_map_path}")
    print(f"    stats.json:           {stats_json_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()

