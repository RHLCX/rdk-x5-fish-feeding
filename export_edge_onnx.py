"""
AVEdgeLiteNet ONNX 导出脚本
RDK X5 边缘部署专用

导出说明:
- 固定 batch=1
- 固定输入 shape: video=[1,8,3,224,224], audio=[1,1,128,128]
- 不使用 dynamic_axes
- opset_version 使用 11（兼容性最广）
- 导出后用 onnxruntime 验证输出误差

若双输入模型直接导出遇阻，可拆分为三个子图:
    video_branch.onnx  -> 输出 video_feature [1, 128]
    audio_branch.onnx  -> 输出 audio_feature [1, 128]
    fusion_head.onnx   -> 输入 video_feature + audio_feature, 输出 [1, 4]
    视频分支可走 BPU 加速，音频和融合头走 CPU

用法:
    python export_edge_onnx.py
    python export_edge_onnx.py --checkpoint checkpoints/best_edge_lite.pth --output av_edge_lite_net.onnx
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from models import create_model


def export_onnx(model, output_path, opset_version=11):
    """
    导出 AVEdgeLiteNet 为 ONNX 模型

    参数:
        model:          AVEdgeLiteNet 实例
        output_path:    输出 ONNX 文件路径
        opset_version:  ONNX opset 版本，默认 11
    """
    model.eval()
    dummy_video = torch.randn(1, 8, 3, 224, 224)
    dummy_audio = torch.randn(1, 1, 128, 128)

    print("=" * 60)
    print("AVEdgeLiteNet ONNX 导出")
    print("=" * 60)
    print(f"输出路径: {output_path}")
    print(f"opset_version: {opset_version}")
    print(f"输入 shape: video=[1,8,3,224,224], audio=[1,1,128,128]")

    torch.onnx.dynamo_export = None
    try:
        torch.onnx.export(
            model,
            (dummy_video, dummy_audio),
            output_path,
            input_names=["video", "audio"],
            output_names=["logits"],
            opset_version=opset_version,
            export_params=True,
        )
        print(f"\nONNX 导出成功: {output_path}")
        export_ok = True
    except Exception as e:
        print(f"\nONNX 导出失败: {e}")
        export_ok = False

    return export_ok


def verify_onnx(onnx_path):
    """
    使用 onnxruntime 验证 ONNX 模型输出与 PyTorch 输出的一致性
    """
    try:
        import onnxruntime as ort
    except ImportError:
        print("\n[警告] onnxruntime 未安装，跳过 ONNX 验证")
        print("安装命令: pip install onnxruntime")
        return None

    model = create_model().to("cpu")
    model.eval()

    dummy_video = torch.randn(1, 8, 3, 224, 224)
    dummy_audio = torch.randn(1, 1, 128, 128)

    with torch.no_grad():
        pt_logits = model(dummy_video, dummy_audio)

    sess = ort.InferenceSession(str(onnx_path))
    onnx_logits = sess.run(None, {
        "video": dummy_video.numpy(),
        "audio": dummy_audio.numpy(),
    })[0]

    max_diff = float(abs(pt_logits.numpy() - onnx_logits).max())
    print(f"\nPyTorch 输出 shape: {list(pt_logits.shape)}")
    print(f"ONNX 输出 shape:    {list(onnx_logits.shape)}")
    print(f"PyTorch vs ONNX 最大误差: {max_diff:.6e}")

    if max_diff < 1e-4:
        print("验证通过: 误差在可接受范围内")
    else:
        print("警告: 误差较大，请检查模型实现")

    return max_diff


def main():
    parser = argparse.ArgumentParser(description="AVEdgeLiteNet ONNX 导出")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(Path(__file__).resolve().parent / "checkpoints" / "best_edge_lite.pth"),
        help="模型 checkpoint 路径"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).resolve().parent / "onnx_models" / "av_edge_lite_net.onnx"),
        help="ONNX 输出路径"
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=11,
        choices=[11, 13],
        help="ONNX opset 版本 (11 或 13)"
    )
    parser.add_argument(
        "--no_verify",
        action="store_true",
        help="跳过 onnxruntime 验证"
    )
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Checkpoint 不存在: {checkpoint_path}")
        print("请先运行训练脚本生成 checkpoint")
        return

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    model = create_model().to(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"已加载 checkpoint: {checkpoint_path}")
    print(f"Checkpoint epoch: {ckpt.get('epoch', 'N/A')}")

    export_ok = export_onnx(model, output_path, opset_version=args.opset)

    if export_ok and not args.no_verify:
        verify_onnx(output_path)

    print("=" * 60)


if __name__ == "__main__":
    main()


