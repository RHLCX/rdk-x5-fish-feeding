"""Generate float32 featuremap calibration data for RDK X5 hb_mapper.

The model takes two already-preprocessed inputs:

audio: [1, 1, 128, 128] float32
video: [1, 8, 3, 224, 224] float32

hb_mapper expects one calibration directory per model input. Because the model
input order is audio;video, the generated directories are:

calibration_data/<name>/audio_f32
calibration_data/<name>/video_f32
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data import AVDataset


LABEL_NAMES = ["none", "weak", "medium", "strong"]


def choose_balanced_samples(samples: list[dict], per_class: int, seed: int) -> list[dict]:
    by_label: dict[int, list[dict]] = defaultdict(list)
    for sample in samples:
        by_label[int(sample["label"])].append(sample)

    rng = random.Random(seed)
    chosen: list[dict] = []
    for label in range(len(LABEL_NAMES)):
        candidates = by_label[label][:]
        rng.shuffle(candidates)
        if len(candidates) < per_class:
            raise ValueError(f"Not enough samples for label {label}: {len(candidates)} < {per_class}")
        chosen.extend(candidates[:per_class])

    rng.shuffle(chosen)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RDK X5 calibration tensors")
    parser.add_argument("--data_root", type=Path, default=Path("../datasets"))
    parser.add_argument("--output_root", type=Path, default=Path("calibration_data/calib128"))
    parser.add_argument("--per_class", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    output_root = args.output_root.resolve()
    audio_dir = output_root / "audio_f32"
    video_dir = output_root / "video_f32"
    audio_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)

    with open(data_root / "samples.json", "r", encoding="utf-8") as f:
        all_samples = json.load(f)
    with open(data_root / "stats.json", "r", encoding="utf-8") as f:
        stats = json.load(f)

    chosen = choose_balanced_samples(all_samples, per_class=args.per_class, seed=args.seed)
    chosen_ids = [sample["sample_id"] for sample in chosen]

    dataset = AVDataset(
        data_root=str(data_root),
        split="val",
        val_ids=chosen_ids,
        mel_mean=float(stats["mel_mean"]),
        mel_std=float(stats["mel_std"]),
    )

    manifest = {
        "data_root": str(data_root),
        "output_root": str(output_root),
        "per_class": args.per_class,
        "seed": args.seed,
        "input_order": ["audio", "video"],
        "audio_shape": [1, 1, 128, 128],
        "video_shape": [1, 8, 3, 224, 224],
        "samples": [],
    }

    label_counts = {label: 0 for label in range(len(LABEL_NAMES))}
    for index, item in enumerate(dataset):
        sid = item["sample_id"]
        label = int(item["label"].item())
        stem = f"{index:04d}_{sid}"

        audio = item["audio"].unsqueeze(0).numpy().astype(np.float32)
        video = item["video"].unsqueeze(0).numpy().astype(np.float32)

        audio_path = audio_dir / f"{stem}.bin"
        video_path = video_dir / f"{stem}.bin"
        audio.tofile(audio_path)
        video.tofile(video_path)

        label_counts[label] += 1
        manifest["samples"].append(
            {
                "sample_id": sid,
                "label": label,
                "label_name": LABEL_NAMES[label],
                "audio_file": str(audio_path.relative_to(output_root)),
                "video_file": str(video_path.relative_to(output_root)),
            }
        )

    manifest["label_counts"] = {LABEL_NAMES[k]: v for k, v in label_counts.items()}
    with open(output_root / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "output_root": str(output_root),
        "audio_dir": str(audio_dir),
        "video_dir": str(video_dir),
        "sample_count": len(manifest["samples"]),
        "label_counts": manifest["label_counts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


