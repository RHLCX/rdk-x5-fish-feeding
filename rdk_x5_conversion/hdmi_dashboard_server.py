"""Small HDMI dashboard server for the RDK X5 live AV demo.

The server has no third-party dependencies. It serves a single dashboard page
and exposes the latest inference state from a JSON file.

Typical board command:

  python3 hdmi_dashboard_server.py \
    --host 0.0.0.0 \
    --port 8080 \
    --state-file outputs/hdmi_dashboard/latest.json
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


LABEL_NAMES = ["none", "weak", "medium", "strong"]
LABEL_NAMES_ZH = ["强度：无", "强度：弱", "强度：中等", "强度：强"]


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>RDK X5 鱼群摄食监测</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #11110f;
      --panel: #1c1b18;
      --panel-2: #24231f;
      --line: #39362f;
      --text: #f7f2e8;
      --muted: #b9b1a3;
      --accent: #4fc06b;
      --none: #9da3a6;
      --weak: #f0ba44;
      --medium: #4fa3d9;
      --strong: #ee6b5b;
      --danger: #ee6b5b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--text);
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      letter-spacing: 0;
    }
    .shell {
      width: min(1600px, 96vw);
      margin: 0 auto;
      padding: 28px 0 32px;
    }
    .topbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 20px;
      margin-bottom: 24px;
    }
    h1 {
      margin: 0;
      font-size: 34px;
      font-weight: 760;
    }
    .status {
      display: inline-flex;
      align-items: center;
      gap: 10px;
      color: var(--muted);
      font-size: 18px;
      white-space: nowrap;
    }
    .dot {
      width: 14px;
      height: 14px;
      border-radius: 999px;
      background: var(--accent);
      box-shadow: 0 0 18px var(--accent);
    }
    .hero {
      display: grid;
      grid-template-columns: minmax(340px, 0.95fr) minmax(280px, 0.55fr) minmax(380px, 0.8fr);
      gap: 20px;
      align-items: stretch;
    }
    .prediction {
      min-height: 330px;
      padding: 32px;
      border: 1px solid var(--line);
      border-left: 10px solid var(--accent);
      border-radius: 8px;
      background: var(--panel);
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }
    .decision {
      min-height: 330px;
      padding: 28px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }
    .decision-value {
      margin-top: 18px;
      font-size: clamp(34px, 4.2vw, 72px);
      line-height: 1.06;
      font-weight: 850;
    }
    .decision-action {
      margin-top: 16px;
      color: var(--muted);
      font-size: 26px;
      line-height: 1.25;
    }
    .label {
      color: var(--muted);
      font-size: 18px;
      font-weight: 700;
    }
    .pred-name {
      margin-top: 18px;
      font-size: clamp(76px, 9vw, 150px);
      line-height: 0.95;
      font-weight: 850;
    }
    .confidence {
      margin-top: 18px;
      font-size: 30px;
      color: var(--muted);
    }
    .prob-panel,
    .panel {
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
      padding: 24px;
    }
    .prob-title,
    .panel-title {
      margin: 0 0 18px;
      font-size: 22px;
      font-weight: 760;
    }
    .prob-row {
      display: grid;
      grid-template-columns: 96px minmax(0, 1fr) 72px;
      align-items: center;
      gap: 14px;
      margin: 18px 0;
      font-size: 20px;
    }
    .bar {
      height: 22px;
      border-radius: 999px;
      background: #33312c;
      overflow: hidden;
    }
    .fill {
      height: 100%;
      width: 0%;
      border-radius: inherit;
      background: var(--accent);
      transition: width 180ms ease-out;
    }
    .media-grid {
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
      gap: 20px;
      margin-top: 20px;
    }
    .media-box {
      min-height: 330px;
      display: flex;
      flex-direction: column;
    }
    .video-wrap,
    .wave-wrap {
      position: relative;
      flex: 1;
      min-height: 250px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #0b0b0a;
      overflow: hidden;
    }
    #videoPreview {
      width: 100%;
      height: 100%;
      min-height: 250px;
      object-fit: contain;
      display: block;
    }
    .placeholder {
      position: absolute;
      inset: 0;
      display: grid;
      place-items: center;
      color: var(--muted);
      font-size: 22px;
      text-align: center;
      padding: 24px;
    }
    #waveCanvas {
      width: 100%;
      height: 250px;
      display: block;
    }
    .media-meta {
      margin-top: 12px;
      color: var(--muted);
      font-size: 16px;
      line-height: 1.45;
    }
    .metrics {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
      margin-top: 20px;
    }
    .metric {
      min-height: 104px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel-2);
      padding: 18px;
    }
    .metric .name {
      color: var(--muted);
      font-size: 15px;
      font-weight: 700;
    }
    .metric .value {
      margin-top: 9px;
      font-size: 30px;
      font-weight: 760;
      overflow-wrap: anywhere;
    }
    .bottom {
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(420px, 0.7fr);
      gap: 20px;
      margin-top: 20px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 17px;
    }
    th, td {
      padding: 12px 10px;
      border-bottom: 1px solid var(--line);
      text-align: left;
    }
    th {
      color: var(--muted);
      font-weight: 760;
      font-size: 14px;
    }
    .mono {
      font-variant-numeric: tabular-nums;
      font-family: ui-monospace, SFMono-Regular, Consolas, "Liberation Mono", monospace;
    }
    body.pred-none { --accent: var(--none); }
    body.pred-weak { --accent: var(--weak); }
    body.pred-medium { --accent: var(--medium); }
    body.pred-strong { --accent: var(--strong); }
    @media (max-width: 1180px) {
      .hero, .media-grid, .bottom { grid-template-columns: 1fr; }
      .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
  </style>
</head>
<body class="pred-none">
  <main class="shell">
    <div class="topbar">
      <h1>RDK X5 鱼群摄食监测</h1>
      <div class="status"><span class="dot"></span><span id="statusText">等待实时数据</span></div>
    </div>

    <section class="hero">
      <div class="prediction">
        <div>
          <div class="label">当前摄食强度</div>
          <div id="predName" class="pred-name">等待数据</div>
          <div id="confidence" class="confidence">置信度 --</div>
        </div>
        <div id="lastUpdate" class="mono">最后更新 --</div>
      </div>

      <div class="decision">
        <div>
          <div class="label">投喂决策</div>
          <div id="feedingDecision" class="decision-value">等待判断</div>
          <div id="feedingAction" class="decision-action">动作 --</div>
        </div>
        <div id="decisionSource" class="mono">基于平滑后的稳定判断</div>
      </div>

      <div class="prob-panel">
        <p class="prob-title">类别概率</p>
        <div id="probRows"></div>
      </div>
    </section>

    <section class="media-grid">
      <div class="panel media-box">
        <p class="panel-title">摄像头画面</p>
        <div class="video-wrap">
          <img id="videoPreview" src="/api/video.mjpg" alt="摄像头实时画面" />
          <div id="videoPlaceholder" class="placeholder">等待摄像头画面</div>
        </div>
        <div id="videoMeta" class="media-meta mono">视频信息 --</div>
      </div>
      <div class="panel media-box">
        <p class="panel-title">水听器声波</p>
        <div class="wave-wrap">
          <canvas id="waveCanvas"></canvas>
        </div>
        <div id="audioMeta" class="media-meta mono">音频信息 --</div>
      </div>
    </section>

    <section class="metrics">
      <div class="metric"><div class="name">推理轮次</div><div id="cycle" class="value mono">--</div></div>
      <div class="metric"><div class="name">模型推理</div><div id="inferMs" class="value mono">-- ms</div></div>
      <div class="metric"><div class="name">视频取帧</div><div id="captureSec" class="value mono">-- s</div></div>
      <div class="metric"><div class="name">单轮耗时</div><div id="elapsedSec" class="value mono">-- s</div></div>
      <div class="metric"><div class="name">音频帧数</div><div id="audioFrames" class="value mono">--</div></div>
      <div class="metric"><div class="name">音频丢帧估计</div><div id="audioDrops" class="value mono">--</div></div>
      <div class="metric"><div class="name">音频 RMS</div><div id="audioRms" class="value mono">--</div></div>
      <div class="metric"><div class="name">视频帧数</div><div id="videoFrames" class="value mono">--</div></div>
    </section>

    <section class="bottom">
      <div class="panel">
        <p class="panel-title">最近结果</p>
        <table>
          <thead><tr><th>时间</th><th>轮次</th><th>强度</th><th>置信度</th><th>决策</th></tr></thead>
          <tbody id="historyBody"><tr><td colspan="5">暂无结果</td></tr></tbody>
        </table>
      </div>
      <div class="panel">
        <p class="panel-title">运行状态</p>
        <table>
          <tbody>
            <tr><th>运行 ID</th><td id="runId" class="mono">--</td></tr>
            <tr><th>摄像头</th><td id="cameraStatus">等待 RTSP</td></tr>
            <tr><th>水听器</th><td id="hydrophoneStatus">等待 UDP</td></tr>
            <tr><th>模型</th><td id="modelName" class="mono">--</td></tr>
          </tbody>
        </table>
      </div>
    </section>
  </main>

  <script>
    const classes = ["none", "weak", "medium", "strong"];
    const labelsZh = ["强度：无", "强度：弱", "强度：中等", "强度：强"];
    const colors = { none: "#9da3a6", weak: "#f0ba44", medium: "#4fa3d9", strong: "#ee6b5b" };
    const history = [];
    let lastKey = "";

    function el(id) { return document.getElementById(id); }
    function pct(value) {
      const number = Number(value);
      if (!Number.isFinite(number)) return "--";
      return (number * 100).toFixed(1) + "%";
    }
    function fixed(value, digits, suffix) {
      const number = Number(value);
      if (!Number.isFinite(number)) return "--" + suffix;
      return number.toFixed(digits) + suffix;
    }

    function displayLabel(index, fallback) {
      const numeric = Number(index);
      if (Number.isInteger(numeric) && labelsZh[numeric]) return labelsZh[numeric];
      return fallback || "等待数据";
    }

    function buildProbRows() {
      el("probRows").innerHTML = classes.map((name, index) => `
        <div class="prob-row">
          <div>${labelsZh[index].replace("强度：", "")}</div>
          <div class="bar"><div id="bar-${name}" class="fill" style="background:${colors[name]}"></div></div>
          <div id="prob-${name}" class="mono">--</div>
        </div>
      `).join("");
    }

    function drawWaveform(points) {
      const canvas = el("waveCanvas");
      const rect = canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.floor(rect.width * dpr));
      canvas.height = Math.max(1, Math.floor(rect.height * dpr));
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const width = rect.width;
      const height = rect.height;
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = "#0b0b0a";
      ctx.fillRect(0, 0, width, height);
      ctx.strokeStyle = "#39362f";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, height / 2);
      ctx.lineTo(width, height / 2);
      ctx.stroke();
      if (!points || points.length < 2) {
        ctx.fillStyle = "#b9b1a3";
        ctx.font = "20px system-ui";
        ctx.textAlign = "center";
        ctx.fillText("等待水听器声波", width / 2, height / 2 - 12);
        return;
      }
      ctx.strokeStyle = getComputedStyle(document.body).getPropertyValue("--accent").trim() || "#4fc06b";
      ctx.lineWidth = 2;
      ctx.beginPath();
      points.forEach((value, index) => {
        const x = points.length === 1 ? 0 : (index / (points.length - 1)) * width;
        const y = height / 2 - Math.max(-1, Math.min(1, Number(value))) * (height * 0.42);
        if (index === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    function renderMedia(data) {
      const media = data.media || {};
      const videoStream = media.video_stream || {};
      const waveform = media.audio_waveform || {};
      const inference = data.inference || {};
      const videoInfo = inference.video || {};
      const source = videoInfo.source || {};
      el("videoMeta").textContent = videoStream.target_fps
        ? `MJPEG 预览 ${videoStream.target_fps} FPS，摄像头缓冲 ${source.buffered_frames ?? "--"} 帧，推理抽帧 ${inference.captured_frames ?? "--"} 帧`
        : `摄像头缓冲 ${source.buffered_frames ?? "--"} 帧，推理抽帧 ${inference.captured_frames ?? "--"} 帧`;
      drawWaveform(waveform.points || []);
      el("audioMeta").textContent = waveform.point_count
        ? `波形点 ${waveform.point_count}，样本数 ${waveform.sample_count}，峰值 ${fixed(waveform.max_abs_voltage, 5, " V")}`
        : "音频信息 --";
    }

    function render(data) {
      const inference = data.inference || {};
      const audio = data.audio || {};
      const decision = data.decision || {};
      const feeding = data.feeding || {};
      const predName = data.pred_name || inference.pred_name || "waiting";
      const predDisplay = data.pred_display || displayLabel(data.pred ?? decision.stable_pred ?? inference.pred);
      const confidence = data.confidence ?? inference.confidence;
      const probs = data.probs || inference.probs || [];

      document.body.className = classes.includes(predName) ? "pred-" + predName : "pred-none";
      el("predName").textContent = predDisplay;
      el("confidence").textContent = "置信度 " + pct(confidence);
      el("feedingDecision").textContent = feeding.text || "等待判断";
      el("feedingAction").textContent = "动作：" + (feeding.action || "--");
      el("decisionSource").textContent = decision.enabled === false ? "未启用决策平滑" : "基于平滑后的稳定判断";
      el("cycle").textContent = data.cycle ?? "--";
      el("inferMs").textContent = fixed(data.infer_ms ?? inference.infer_ms, 1, " ms");
      el("captureSec").textContent = fixed(data.capture_sec ?? inference.capture_sec, 3, " s");
      el("elapsedSec").textContent = fixed(data.elapsed_sec, 2, " s");
      el("audioFrames").textContent = audio.valid_frames ?? "--";
      el("audioDrops").textContent = audio.dropped_by_index_estimate ?? "--";
      el("audioRms").textContent = fixed(audio.voltage_rms, 5, "");
      el("videoFrames").textContent = data.captured_frames ?? inference.captured_frames ?? "--";
      el("runId").textContent = data.run_id || "--";
      el("modelName").textContent = data.model_name || inference.model_name || "--";
      el("cameraStatus").textContent = (inference.captured_frames || data.captured_frames) ? "RTSP 已接入" : "等待 RTSP";
      el("hydrophoneStatus").textContent = audio.valid_frames ? "UDP 已接入" : "等待 UDP";
      el("lastUpdate").textContent = "最后更新 " + (data.updated_at || "--");
      el("statusText").textContent = predName === "waiting" ? "等待实时数据" : "实时运行中";
      renderMedia(data);

      classes.forEach((name, index) => {
        const value = Number(probs[index]);
        const width = Number.isFinite(value) ? Math.max(0, Math.min(100, value * 100)) : 0;
        el("bar-" + name).style.width = width + "%";
        el("prob-" + name).textContent = Number.isFinite(value) ? pct(value) : "--";
      });

      const key = [data.run_id, data.cycle, data.updated_at].join(":");
      if (key !== lastKey && predName !== "waiting") {
        lastKey = key;
        history.unshift({
          time: data.updated_at || "--",
          cycle: data.cycle ?? "--",
          pred: predDisplay,
          confidence,
          decision: feeding.text || "--"
        });
        while (history.length > 8) history.pop();
        el("historyBody").innerHTML = history.map(row => `
          <tr>
            <td class="mono">${row.time}</td>
            <td class="mono">${row.cycle}</td>
            <td>${row.pred}</td>
            <td class="mono">${pct(row.confidence)}</td>
            <td>${row.decision}</td>
          </tr>
        `).join("");
      }
    }

    async function refresh() {
      try {
        const response = await fetch("/api/latest?ts=" + Date.now(), { cache: "no-store" });
        render(await response.json());
      } catch (err) {
        el("statusText").textContent = "等待状态文件";
      }
    }

    buildProbRows();
    drawWaveform([]);
    el("videoPreview").addEventListener("load", () => {
      el("videoPreview").style.display = "block";
      el("videoPlaceholder").style.display = "none";
    });
    el("videoPreview").addEventListener("error", () => {
      el("videoPlaceholder").style.display = "grid";
    });
    refresh();
    setInterval(refresh, 1000);
    window.addEventListener("resize", () => refresh());
  </script>
</body>
</html>
"""


def default_state(state_file: Path) -> dict:
    return {
        "status": "等待实时推理状态",
        "updated_at": None,
        "state_file": str(state_file),
        "labels": LABEL_NAMES,
        "labels_zh": LABEL_NAMES_ZH,
        "pred_name": "waiting",
        "pred_display": "等待数据",
        "confidence": None,
        "probs": [0.0, 0.0, 0.0, 0.0],
        "feeding": {
            "should_feed": False,
            "text": "等待判断",
            "action": "--",
        },
        "media": {
            "video_stream": {
                "url": "/api/video.mjpg",
            },
        },
    }


def read_state(state_file: Path) -> dict:
    if not state_file.exists():
        return default_state(state_file)
    try:
        data = json.loads(state_file.read_text(encoding="utf-8-sig"))
    except Exception as exc:  # pragma: no cover - dashboard should stay alive.
        state = default_state(state_file)
        state["status"] = f"State read error: {exc}"
        return state
    if not isinstance(data, dict):
        state = default_state(state_file)
        state["status"] = "State file is not a JSON object"
        return state
    return data


def write_state(state_file: Path, payload: dict) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    payload.setdefault("updated_at", datetime.now().isoformat(timespec="seconds"))
    payload.setdefault("received_unix", time.time())
    tmp = state_file.with_suffix(state_file.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(state_file)


def make_handler(state_file: Path, frame_file: Path) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        server_version = "RDKHDMIDashboard/0.1"

        def log_message(self, fmt: str, *args) -> None:
            print(f"{self.address_string()} - {fmt % args}")

        def send_bytes(self, body: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_bytes(body, "application/json; charset=utf-8", status=status)

        def stream_mjpeg(self) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last_mtime_ns = None
            while True:
                try:
                    stat = frame_file.stat()
                    if stat.st_mtime_ns != last_mtime_ns:
                        body = frame_file.read_bytes()
                        last_mtime_ns = stat.st_mtime_ns
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(body)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                    time.sleep(0.04)
                except FileNotFoundError:
                    time.sleep(0.1)
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    break

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in {"/", "/index.html"}:
                self.send_bytes(HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/api/latest":
                self.send_json(read_state(state_file))
                return
            if path == "/api/video.mjpg":
                self.stream_mjpeg()
                return
            if path == "/api/latest_frame.jpg":
                if not frame_file.exists():
                    self.send_json({"error": "frame not ready"}, status=HTTPStatus.NOT_FOUND)
                    return
                self.send_bytes(frame_file.read_bytes(), "image/jpeg")
                return
            if path == "/healthz":
                self.send_json({"ok": True, "state_file": str(state_file), "frame_file": str(frame_file)})
                return
            self.send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path != "/api/update":
                self.send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 2_000_000:
                self.send_json({"error": "bad content length"}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except json.JSONDecodeError as exc:
                self.send_json({"error": f"invalid json: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return
            if not isinstance(payload, dict):
                self.send_json({"error": "payload must be a JSON object"}, status=HTTPStatus.BAD_REQUEST)
                return
            write_state(state_file, payload)
            self.send_json({"ok": True, "state_file": str(state_file)})

    return DashboardHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="RDK X5 HDMI dashboard server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--state-file", type=Path, default=Path("outputs/hdmi_dashboard/latest.json"))
    parser.add_argument("--frame-file", type=Path, default=Path("outputs/hdmi_dashboard/latest_frame.jpg"))
    args = parser.parse_args()

    args.state_file.parent.mkdir(parents=True, exist_ok=True)
    args.frame_file.parent.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.state_file, args.frame_file))
    print(f"Serving dashboard on http://{args.host}:{args.port}")
    print(f"State file: {args.state_file}")
    print(f"Frame file: {args.frame_file}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping dashboard server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()


