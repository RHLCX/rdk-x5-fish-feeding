"""Create an opset11-compatible ONNX working copy for the RDK X5 toolchain.

The original PyTorch export must stay opset13 because direct opset11 export
fails inside the MultiheadAttention path. The X5 hb_mapper v1.24.3 toolchain,
however, only accepts ONNX opset <= 11.

This script keeps the graph math unchanged and only rewrites ONNX version
format differences that block hb_mapper:

1. Set ai.onnx opset import to 11.
2. Rewrite the single audio Resize from opset13 sizes form to opset11 scales
   form. The original resize is fixed: [1, 1, 128, 128] -> [1, 1, 64, 128].
3. Move Squeeze/Unsqueeze axes from second input to the opset11 axes attribute.
4. Optionally verify the generated model against the source model with
   ONNXRuntime on random input.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper


def _collect_constants(model: onnx.ModelProto) -> dict[str, np.ndarray]:
    values: dict[str, np.ndarray] = {}
    for initializer in model.graph.initializer:
        values[initializer.name] = onnx.numpy_helper.to_array(initializer)

    for node in model.graph.node:
        if node.op_type != "Constant" or len(node.output) != 1:
            continue
        for attr in node.attribute:
            if attr.name == "value":
                values[node.output[0]] = onnx.numpy_helper.to_array(attr.t)

    return values


def _constant_int_list(constants: dict[str, np.ndarray], name: str) -> list[int]:
    if name not in constants:
        raise KeyError(f"No constant tensor found for {name}")
    return [int(x) for x in np.asarray(constants[name]).astype(np.int64).reshape(-1)]


def convert_model(source: Path, output: Path) -> None:
    model = onnx.load(str(source))
    constants = _collect_constants(model)

    for opset in model.opset_import:
        if opset.domain in ("", "ai.onnx"):
            opset.version = 11

    resize_nodes = [node for node in model.graph.node if node.op_type == "Resize"]
    if len(resize_nodes) != 1:
        raise RuntimeError(f"Expected exactly one Resize node, found {len(resize_nodes)}")

    resize = resize_nodes[0]
    old_inputs = list(resize.input)
    if old_inputs[0] != "audio":
        raise RuntimeError(f"Unexpected Resize input: {old_inputs[0]}")

    roi_name = "_opset11_resize_empty_roi"
    scales_name = "_opset11_resize_audio_scales"
    model.graph.initializer.extend(
        [
            helper.make_tensor(roi_name, TensorProto.FLOAT, [0], []),
            helper.make_tensor(scales_name, TensorProto.FLOAT, [4], [1.0, 1.0, 0.5, 1.0]),
        ]
    )
    del resize.input[:]
    resize.input.extend([old_inputs[0], roi_name, scales_name])

    for node in model.graph.node:
        if node.op_type not in ("Unsqueeze", "Squeeze") or len(node.input) != 2:
            continue
        axes = _constant_int_list(constants, node.input[1])
        del node.input[1:]
        del node.attribute[:]
        node.attribute.extend([helper.make_attribute("axes", axes)])

    onnx.checker.check_model(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output))


def verify_with_onnxruntime(source: Path, output: Path) -> None:
    import onnxruntime as ort

    rng = np.random.default_rng(123)
    video = rng.standard_normal((1, 8, 3, 224, 224), dtype=np.float32)
    audio = rng.standard_normal((1, 1, 128, 128), dtype=np.float32)

    source_session = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
    output_session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])

    source_logits = source_session.run(None, {"video": video, "audio": audio})[0]
    output_logits = output_session.run(None, {"video": video, "audio": audio})[0]

    max_abs_diff = float(np.max(np.abs(source_logits - output_logits)))
    mean_abs_diff = float(np.mean(np.abs(source_logits - output_logits)))
    print(f"ONNXRuntime max_abs_diff: {max_abs_diff:.8e}")
    print(f"ONNXRuntime mean_abs_diff: {mean_abs_diff:.8e}")
    print(f"source pred: {int(np.argmax(source_logits, axis=1)[0])}")
    print(f"output pred: {int(np.argmax(output_logits, axis=1)[0])}")

    if max_abs_diff > 1e-6:
        raise RuntimeError("Converted model output differs from the source ONNX model")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create RDK X5 opset11 ONNX working copy")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("av_cross_attention_modality_dropout_best.onnx"),
        help="Source opset13 ONNX path",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("av_cross_attention_modality_dropout_best_opset11_surgery.onnx"),
        help="Output opset11-compatible ONNX path",
    )
    parser.add_argument("--no_verify", action="store_true", help="Skip ONNXRuntime verification")
    args = parser.parse_args()

    convert_model(args.source, args.output)
    print(f"Saved: {args.output}")

    if not args.no_verify:
        verify_with_onnxruntime(args.source, args.output)


if __name__ == "__main__":
    main()


