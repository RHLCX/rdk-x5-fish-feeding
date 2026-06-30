"""Probe UDP packets from an LST-DH digital hydrophone.

The LST-DH software manual suggests that the hydrophone data path uses UDP
ports such as 41000 / 4100X. This script listens on one or more local UDP
ports, reports packet rate/byte rate, and optionally records packet payloads
for later protocol inspection.

It does not send vendor control commands. If no packets arrive, the likely
causes are:
  1. the vendor GUI has not started acquisition,
  2. the device peer IP is not the Windows adapter IP,
  3. Windows Firewall blocks the UDP stream,
  4. the vendor GUI owns the receive port, so a packet capture tool is needed.
"""

from __future__ import annotations

import argparse
import json
import select
import socket
import struct
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path


def parse_ports(value: str) -> list[int]:
    ports: list[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start = int(start_s)
            end = int(end_s)
            if start > end:
                raise ValueError(f"invalid port range: {part}")
            ports.extend(range(start, end + 1))
        else:
            ports.append(int(part))
    unique_ports = sorted(set(ports))
    if not unique_ports:
        raise ValueError("no UDP ports specified")
    for port in unique_ports:
        if not (1 <= port <= 65535):
            raise ValueError(f"invalid UDP port: {port}")
    return unique_ports


def open_sockets(bind_ip: str, ports: list[int]) -> dict[socket.socket, int]:
    sockets: dict[socket.socket, int] = {}
    for port in ports:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((bind_ip, port))
        sock.setblocking(False)
        sockets[sock] = port
    return sockets


def format_rate(num_bytes: int, seconds: float) -> str:
    if seconds <= 0:
        return "0 B/s"
    bps = num_bytes / seconds
    if bps >= 1024 * 1024:
        return f"{bps / (1024 * 1024):.3f} MiB/s"
    if bps >= 1024:
        return f"{bps / 1024:.3f} KiB/s"
    return f"{bps:.1f} B/s"


def make_capture_paths(out_dir: Path, label: str) -> tuple[Path, Path]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_label = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in label)
    base = out_dir / f"{timestamp}_{safe_label}"
    return base.with_suffix(".packets.bin"), base.with_suffix(".packets.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description="Listen for LST-DH UDP hydrophone packets")
    parser.add_argument("--bind-ip", default="192.168.133.234", help="local Windows adapter IP")
    parser.add_argument("--ports", default="41000-41005", help="UDP ports, e.g. 41000 or 41000-41005")
    parser.add_argument("--seconds", type=float, default=15.0, help="capture duration")
    parser.add_argument("--out-dir", type=Path, default=Path("水听器") / "captures")
    parser.add_argument("--label", default="probe", help="capture filename label")
    parser.add_argument("--no-save", action="store_true", help="do not write packet files")
    parser.add_argument("--max-packet", type=int, default=65535, help="maximum UDP payload size")
    parser.add_argument("--preview-bytes", type=int, default=32, help="hex preview length for first packets")
    args = parser.parse_args()

    ports = parse_ports(args.ports)
    sockets = open_sockets(args.bind_ip, ports)

    packet_path: Path | None = None
    meta_path: Path | None = None
    packet_file = None
    meta_file = None
    if not args.no_save:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        packet_path, meta_path = make_capture_paths(args.out_dir, args.label)
        packet_file = packet_path.open("wb")
        meta_file = meta_path.open("w", encoding="utf-8")
        packet_file.write(b"LSTDHUDP1\n")

    totals = defaultdict(lambda: {"packets": 0, "bytes": 0})
    sources: dict[tuple[str, int], int] = defaultdict(int)
    first_previews = 0
    offset = 9
    start = time.perf_counter()
    last_report = start
    last_bytes = 0
    last_packets = 0

    print(f"Listening on {args.bind_ip} UDP ports {ports} for {args.seconds:.1f}s")
    if packet_path and meta_path:
        print(f"Saving payloads: {packet_path}")
        print(f"Saving metadata: {meta_path}")
    print("Start the vendor GUI acquisition now if the device does not stream by itself.")

    try:
        while True:
            now = time.perf_counter()
            if now - start >= args.seconds:
                break
            readable, _, _ = select.select(list(sockets.keys()), [], [], 0.2)
            for sock in readable:
                port = sockets[sock]
                data, addr = sock.recvfrom(args.max_packet)
                timestamp_ns = time.time_ns()
                totals[port]["packets"] += 1
                totals[port]["bytes"] += len(data)
                sources[(addr[0], addr[1])] += 1

                if packet_file and meta_file:
                    packet_file.write(struct.pack("<I", len(data)))
                    packet_file.write(data)
                    record = {
                        "timestamp_ns": timestamp_ns,
                        "listen_port": port,
                        "source_ip": addr[0],
                        "source_port": addr[1],
                        "offset": offset,
                        "length": len(data),
                    }
                    meta_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    offset += 4 + len(data)

                if first_previews < 5 and args.preview_bytes > 0:
                    preview = data[: args.preview_bytes].hex(" ")
                    print(f"packet port={port} src={addr[0]}:{addr[1]} len={len(data)} preview={preview}")
                    first_previews += 1

            now = time.perf_counter()
            if now - last_report >= 1.0:
                total_bytes = sum(item["bytes"] for item in totals.values())
                total_packets = sum(item["packets"] for item in totals.values())
                delta_t = now - last_report
                print(
                    f"+{now - start:5.1f}s packets={total_packets} "
                    f"bytes={total_bytes} rate={format_rate(total_bytes - last_bytes, delta_t)}"
                )
                last_report = now
                last_bytes = total_bytes
                last_packets = total_packets
    finally:
        for sock in sockets:
            sock.close()
        if packet_file:
            packet_file.close()
        if meta_file:
            meta_file.close()

    elapsed = max(time.perf_counter() - start, 1e-9)
    total_packets = sum(item["packets"] for item in totals.values())
    total_bytes = sum(item["bytes"] for item in totals.values())
    summary = {
        "bind_ip": args.bind_ip,
        "ports": ports,
        "elapsed_sec": elapsed,
        "total_packets": total_packets,
        "total_bytes": total_bytes,
        "average_rate": format_rate(total_bytes, elapsed),
        "by_port": dict(sorted(totals.items())),
        "sources": {f"{ip}:{port}": count for (ip, port), count in sorted(sources.items())},
        "packet_path": str(packet_path) if packet_path else None,
        "metadata_path": str(meta_path) if meta_path else None,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if total_packets == 0:
        print(
            "No UDP packets arrived. This usually means acquisition has not been "
            "started by the vendor protocol, the peer IP/port is different, "
            "or another program owns the receive path."
        )
    elif total_bytes > 0:
        print(
            "UDP data is arriving. The next step is to identify sample format "
            "and convert the stream into WAV/Mel."
        )


if __name__ == "__main__":
    main()


