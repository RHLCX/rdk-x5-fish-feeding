"""Publish an inference summary JSON to the HDMI dashboard state file."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path


LABEL_NAMES = ["none", "weak", "medium", "strong"]


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish a live_rtsp_av_smoke summary to HDMI dashboard")
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--state-file", type=Path, default=Path("outputs/hdmi_dashboard/latest.json"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--cycle", type=int, default=1)
    parser.add_argument("--status", default="RDK local inference")
    args = parser.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8-sig"))
    pred = summary.get("pred")
    probs = summary.get("probs") or []
    confidence = summary.get("confidence")
    if confidence is None and isinstance(pred, int) and 0 <= pred < len(probs):
        confidence = probs[pred]

    payload = {
        "status": args.status,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "run_id": args.run_id or args.summary.parent.name,
        "cycle": args.cycle,
        "labels": LABEL_NAMES,
        "pred": pred,
        "pred_name": summary.get("pred_name"),
        "confidence": confidence,
        "probs": probs,
        "logits": summary.get("logits"),
        "infer_ms": summary.get("infer_ms"),
        "capture_sec": summary.get("capture_sec"),
        "captured_frames": summary.get("captured_frames"),
        "model_file": summary.get("model_file"),
        "model_name": summary.get("model_name"),
        "audio": {
            "mode": "rdk_local",
            "source": (summary.get("audio") or {}).get("source"),
            "bytes": (summary.get("audio") or {}).get("bytes"),
        },
        "inference": summary,
    }
    write_json_atomic(args.state_file, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


