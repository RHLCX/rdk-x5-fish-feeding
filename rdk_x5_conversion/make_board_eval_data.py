"""Generate small board-side evaluation tensors for RDK X5 hrt_model_exec.

The output format matches make_calibration_data.py:

audio_f32/*.bin: [1, 1, 128, 128] float32
video_f32/*.bin: [1, 8, 3, 224, 224] float32

By default this creates a balanced set that excludes samples already used by
the calibration manifest, so it is a quick hold-out sanity check.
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


def load_excluded_ids(path: Path | None) -> set[str]:
    if path is None:
        return set()
    with open(path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    return {sample["sample_id"] for sample in manifest.get("samples", [])}


def choose_balanced_samples(
    samples: list[dict],
    per_class: int,
    seed: int,
    excluded_ids: set[str],
) -> list[dict]:
    by_label: dict[int, list[dict]] = defaultdict(list)
    for sample in samples:
        if sample["sample_id"] in excluded_ids:
            continue
        by_label[int(sample["label"])].append(sample)

    rng = random.Random(seed)
    chosen: list[dict] = []
    for label in range(len(LABEL_NAMES)):
        candidates = by_label[label][:]
        rng.shuffle(candidates)
        if len(candidates) < per_class:
            raise ValueError(
                f"Not enough non-excluded samples for label {label}: "
                f"{len(candidates)} < {per_class}"
            )
        chosen.extend(candidates[:per_class])

    rng.shuffle(chosen)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RDK X5 eval tensors")
    parser.add_argument("--data_root", type=Path, default=Path("../datasets"))
    parser.add_argument("--output_root", type=Path, default=Path("evaluation_data/eval16"))
    parser.add_argument("--exclude_manifest", type=Path, default=Path("calibration_data/calib128/manifest.json"))
    parser.add_argument("--per_class", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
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

    exclude_manifest = args.exclude_manifest.resolve() if args.exclude_manifest else None
    excluded_ids = load_excluded_ids(exclude_manifest)
    chosen = choose_balanced_samples(
        all_samples,
        per_class=args.per_class,
        seed=args.seed,
        excluded_ids=excluded_ids,
    )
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
        "excluded_manifest": str(exclude_manifest) if exclude_manifest else None,
        "excluded_count": len(excluded_ids),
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
        "sample_count": len(manifest["samples"]),
        "label_counts": manifest["label_counts"],
        "excluded_count": len(excluded_ids),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


