"""Spill KV to host memory.

Prefill runs on GPU 0 and decode on GPU 1. Eviction always moves the
block to CPU over PCIe. The other GPU is the decode engine, not a spill tier.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from router.fabric import env_plane, kv_bytes, pcie_link, transfer_flags

SPILL_COUNT = 20
CPU_DEST = "cpu"
PREFILL_GPU = "gpu-0"
DECODE_GPU = "gpu-1"


def device_of(worker: str) -> str:
    name = (worker or "").lower()
    if "vision" in name or "decode" in name or name.startswith("d"):
        return DECODE_GPU
    return PREFILL_GPU


def spill_path() -> Path:
    override = os.environ.get("KV_SPILL_FILE", "").strip()
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[1] / "traces" / "spills.json"


def _to_cpu(tokens: int) -> dict:
    nbytes = kv_bytes(tokens)
    link = pcie_link()
    latency_ms = round(link.seconds(nbytes) * 1e3, 6)
    return {
        "xfer": "cpu",
        "transport": link.transport,
        "fabric": link.fabric,
        "switch": link.switch,
        "bytes": nbytes,
        "latency_ms": latency_ms,
        "gbps": link.gbps,
        "cpu_in_path": True,
        "rdma": False,
        "flags": transfer_flags(env_plane(), link, xfer="cpu", latency_ms=latency_ms),
    }


def record(hop: dict, index: int) -> dict:
    tokens = int(hop.get("tokens") or 0)
    moved = _to_cpu(tokens)
    return {
        "kind": "evict",
        "req_id": f"{hop.get('req_id') or 'kv'}:evict",
        "src": device_of(str(hop.get("src") or "")),
        "dst": CPU_DEST,
        "device": "cpu",
        "n": int(index) + 1,
        "pods": f"{hop.get('src') or ''},{hop.get('dst') or ''}",
        "tokens": tokens,
        "prefix": hop.get("prefix"),
        "moved_at": time.time(),
        "xfer": moved.get("xfer"),
        "transport": moved.get("transport"),
        "fabric": moved.get("fabric"),
        "switch": moved.get("switch"),
        "bytes": moved.get("bytes"),
        "latency_ms": moved.get("latency_ms"),
        "gbps": moved.get("gbps"),
        "cpu_in_path": moved.get("cpu_in_path"),
        "flags": moved.get("flags") or [],
    }


def mooncake_path() -> Path:
    override = os.environ.get("KV_MOONCAKE_FILE", "").strip()
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[1] / "traces" / "mooncake.json"


def publish(rows: list[dict], hops: list[dict] | None = None) -> Path:
    path = spill_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    page = mooncake_path()
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(json.dumps({"hops": list(hops or []), "spills": rows}))
    return path


def load_published() -> list[dict]:
    path = spill_path()
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text())
    except json.JSONDecodeError:
        return []
    if not isinstance(raw, list):
        return []
    return [row for row in raw if isinstance(row, dict)]


def seed(count: int = SPILL_COUNT) -> list[dict]:
    from gateway.types import Request
    from router.kvbus import KVBus

    bus = KVBus()
    for i in range(int(count)):
        bus.transfer(
            "prefill-0",
            "decode-0",
            Request(
                id=f"spill-{i + 1}",
                arrival_t=float(i),
                priority=1,
                prompt_tokens=128,
                max_new_tokens=8,
                prefix_hash=f"p{i + 1}",
                timeout_s=30.0,
                tenant="lab",
            ),
        )
    publish(bus.spills, bus.hops)
    return list(bus.spills)


def report(rows: list[dict]) -> list[str]:
    lines = [f"prefill {PREFILL_GPU}, decode {DECODE_GPU}. evict → {CPU_DEST} (PCIe)."]
    for row in rows:
        lines.append(
            f"{int(row.get('n') or 0):02d}  {row.get('device')}  "
            f"{row.get('src')} → {row.get('dst')}  "
            f"xfer={row.get('xfer')}  {row.get('latency_ms')} ms"
        )
    return lines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Spill KV from the prefill GPU to CPU")
    parser.add_argument("--count", type=int, default=SPILL_COUNT)
    args = parser.parse_args(argv)
    rows = seed(args.count)
    for line in report(rows):
        print(line)
    print(f"wrote {spill_path()}")
    print(f"wrote {mooncake_path()}")


if __name__ == "__main__":
    main()
