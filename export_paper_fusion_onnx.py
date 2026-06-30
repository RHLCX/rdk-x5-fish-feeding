"""
论文风格音视频融合模型 ONNX 导出与验证脚本

默认导出当前最好的:
    checkpoints/av_cross_attention_modality_dropout_best.pth

固定输入:
    video: [1, 8, 3, 224, 224]
    audio: [1, 1, 128, 128]

用法:
    python export_paper_fusion_onnx.py
    python export_paper_fusion_onnx.py --sample_id 2022_6_20_PM_100_medium_013327
    python export_paper_fusion_onnx.py --opset 13
"""

import argparse
import json
import os
from pathlib import Path
from typing import Optional, Tuple

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import AVDataset
from models import create_model


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "av_cross_attention_modality_dropout_best.pth"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "datasets"
DEFAULT_OUTPUT = PROJECT_ROOT / "onnx_models" / "av_cross_attention_modality_dropout_best.onnx"

LABEL_NAMES = ["none", "weak", "medium", "strong"]


class ExportWrapper(torch.nn.Module):
    """Hide debug_shape from ONNX tracing."""

    def __init__(self, model, model_name: str):
        super().__init__()
        self.model = model
        self.model_name = model_name

    def forward(self, video, audio):
        if self.model_name == "audio_only":
            return self.model(audio)
        if self.model_name == "video_only":
            return self.model(video)
        return self.model(video, audio)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_model(checkpoint_path: Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {})
    model_name = ckpt.get("model_name", ckpt_args.get("model_name", "av_cross_attention"))

    model = create_model(
        model_name=model_name,
        num_classes=4,
        num_frames=int(ckpt_args.get("num_frames", 8)),
        embed_dim=int(ckpt_args.get("embed_dim", 256)),
        num_heads=int(ckpt_args.get("num_heads", 4)),
        dropout=float(ckpt_args.get("dropout", 0.3)),
        use_modality_dropout=bool(ckpt_args.get("modality_dropout", False)),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    return model, ckpt, model_name


def load_dataset_sample(data_root: Path, sample_id: Optional[str]) -> Tuple[torch.Tensor, torch.Tensor, Optional[int], str]:
    stats = load_json(data_root / "stats.json")
    samples = load_json(data_root / "samples.json")

    if sample_id is None:
        sample_id = samples[0]["sample_id"]

    sample = next((s for s in samples if s["sample_id"] == sample_id), None)
    if sample is None:
        raise ValueError(f"未找到 sample_id: {sample_id}")

    dataset = AVDataset(
        data_root=str(data_root),
        split="val",
        val_ids=[sample_id],
        mel_mean=float(stats["mel_mean"]),
        mel_std=float(stats["mel_std"]),
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    return batch["video"], batch["audio"], int(batch["label"].item()), batch["sample_id"][0]


@torch.no_grad()
def run_pytorch(wrapper, video: torch.Tensor, audio: torch.Tensor) -> np.ndarray:
    logits = wrapper(video, audio)
    return logits.detach().cpu().numpy()


def run_onnxruntime(onnx_path: Path, video: torch.Tensor, audio: torch.Tensor) -> np.ndarray:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    outputs = sess.run(
        None,
        {
            "video": video.detach().cpu().numpy().astype(np.float32),
            "audio": audio.detach().cpu().numpy().astype(np.float32),
        },
    )
    return outputs[0]


def softmax_np(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=1, keepdims=True)
    exp = np.exp(x)
    return exp / np.sum(exp, axis=1, keepdims=True)


def print_compare(name: str, pt_logits: np.ndarray, ort_logits: np.ndarray, label: Optional[int] = None):
    max_abs = float(np.max(np.abs(pt_logits - ort_logits)))
    mean_abs = float(np.mean(np.abs(pt_logits - ort_logits)))

    pt_probs = softmax_np(pt_logits)
    ort_probs = softmax_np(ort_logits)
    prob_max_abs = float(np.max(np.abs(pt_probs - ort_probs)))

    pt_pred = int(np.argmax(pt_probs, axis=1)[0])
    ort_pred = int(np.argmax(ort_probs, axis=1)[0])

    print("\n" + "-" * 60)
    print(f"验证: {name}")
    print("-" * 60)
    if label is not None:
        print(f"真实标签: {label} ({LABEL_NAMES[label]})")
    print(f"PyTorch pred: {pt_pred} ({LABEL_NAMES[pt_pred]})  probs={pt_probs[0].round(6).tolist()}")
    print(f"ONNXRT  pred: {ort_pred} ({LABEL_NAMES[ort_pred]})  probs={ort_probs[0].round(6).tolist()}")
    print(f"logits max_abs_diff: {max_abs:.8e}")
    print(f"logits mean_abs_diff: {mean_abs:.8e}")
    print(f"probs  max_abs_diff: {prob_max_abs:.8e}")

    if pt_pred == ort_pred and max_abs < 1e-4:
        print("结果: 通过，ONNXRuntime 与 PyTorch 基本一致。")
    elif pt_pred == ort_pred:
        print("结果: 类别一致，但数值误差略大，后续转换前需要留意。")
    else:
        print("结果: 预测类别不一致，需要检查导出或算子支持。")


def export_onnx(wrapper, output_path: Path, opset: int):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_video = torch.randn(1, 8, 3, 224, 224, dtype=torch.float32)
    dummy_audio = torch.randn(1, 1, 128, 128, dtype=torch.float32)

    torch.onnx.export(
        wrapper.cpu(),
        (dummy_video, dummy_audio),
        str(output_path),
        input_names=["video", "audio"],
        output_names=["logits"],
        opset_version=opset,
        export_params=True,
        do_constant_folding=True,
        dynamo=False,
    )


def inspect_onnx(onnx_path: Path):
    try:
        import onnx
    except ImportError:
        print("[提示] 当前环境没有 onnx，跳过 ONNX 结构检查。")
        return

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)

    op_counts = {}
    for node in model.graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1

    print("\nONNX 检查通过。主要算子统计:")
    for op, count in sorted(op_counts.items(), key=lambda item: (-item[1], item[0]))[:30]:
        print(f"  {op:18s}: {count}")


def main():
    parser = argparse.ArgumentParser(description="论文风格音视频融合模型 ONNX 导出与验证")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT), help="checkpoint 路径")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT), help="ONNX 输出路径")
    parser.add_argument("--data_root", type=str, default=str(DEFAULT_DATA_ROOT), help="datasets 根目录")
    parser.add_argument("--sample_id", type=str, default="2022_6_20_PM_100_medium_013327", help="真实样本 ID")
    parser.add_argument("--opset", type=int, default=13, choices=[11, 13, 17], help="ONNX opset")
    parser.add_argument("--no_verify", action="store_true", help="只导出，不做 ONNXRuntime 验证")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    output_path = Path(args.output)
    data_root = Path(args.data_root)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint 不存在: {checkpoint_path}")

    device = torch.device("cpu")
    model, ckpt, model_name = load_model(checkpoint_path, device)
    wrapper = ExportWrapper(model, model_name).eval()

    if model_name == "av_cross_attention" and args.opset < 13:
        raise ValueError(
            "av_cross_attention 的 MultiheadAttention 导出至少需要 opset 13；"
            "opset 11 会卡在 aten::unflatten。请使用 --opset 13 或 --opset 17。"
        )

    print("=" * 60)
    print("论文风格音视频融合模型 ONNX 导出")
    print("=" * 60)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Model:      {model_name}")
    print(f"Epoch:      {ckpt.get('epoch', 'N/A')}")
    print(f"Val acc:    {ckpt.get('val_acc', 'N/A')}")
    print(f"Output:     {output_path}")
    print(f"Opset:      {args.opset}")
    print("Input:      video=[1,8,3,224,224], audio=[1,1,128,128]")

    export_onnx(wrapper, output_path, args.opset)
    size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"\n导出成功: {output_path}")
    print(f"ONNX 大小: {size_mb:.2f} MB")

    inspect_onnx(output_path)

    if args.no_verify:
        print("\n已跳过 ONNXRuntime 验证。")
        return

    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        print("\n[提示] 当前环境没有 onnxruntime，跳过数值验证。")
        return

    rand_video = torch.randn(1, 8, 3, 224, 224, dtype=torch.float32)
    rand_audio = torch.randn(1, 1, 128, 128, dtype=torch.float32)
    pt_logits = run_pytorch(wrapper, rand_video, rand_audio)
    ort_logits = run_onnxruntime(output_path, rand_video, rand_audio)
    print_compare("随机输入", pt_logits, ort_logits)

    video, audio, label, sid = load_dataset_sample(data_root, args.sample_id)
    pt_logits = run_pytorch(wrapper, video, audio)
    ort_logits = run_onnxruntime(output_path, video, audio)
    print_compare(f"真实样本 {sid}", pt_logits, ort_logits, label=label)

    print("\n全部完成。")


if __name__ == "__main__":
    main()


