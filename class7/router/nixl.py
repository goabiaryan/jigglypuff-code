"""NIXL KV transfer. GPU memory moves; the CPU stays off the path when it can.

Same node: shared memory across the NVSwitch (the NVLink mesh).
Other node, RDMA up: GDR (GPUDirect) or UCX.
RDMA down: GPU → CPU → NIC → wire → NIC → CPU → GPU.
"""

from __future__ import annotations

import argparse
import os

from router.fabric import (
    Device,
    Link,
    Plane,
    choose_link,
    env_plane,
    fmt_gbps,
    kv_bytes,
    locate,
    pcie_link,
    tcp_link,
    transfer_flags,
)


def select_xfer(link: Link, plane: Plane | None = None) -> str:
    plane = plane or env_plane()
    forced = os.environ.get("NIXL_BACKEND", "").strip().lower()
    if forced == "cpu":
        return "cpu"
    if link.name == "nvlink":
        if forced in {"shm", "ucx"}:
            return forced
        return "shm"
    if link.rdma:
        if forced in {"gdr", "ucx"}:
            return forced
        return "gdr"
    return "cpu"


def _payload_link(fast: Link, xfer: str, plane: Plane) -> Link:
    if xfer != "cpu":
        return fast
    if fast.fabric == "scale-up":
        return pcie_link()
    return tcp_link(plane)


def transfer(
    hop: dict,
    *,
    src: Device | None = None,
    dst: Device | None = None,
    plane: Plane | None = None,
) -> dict:
    plane = plane or env_plane()
    src = src or locate(str(hop.get("src") or "prefill-0"), plane)
    dst = dst or locate(str(hop.get("dst") or "decode-0"), plane)
    fast = choose_link(src, dst, plane)
    xfer = select_xfer(fast, plane)
    link = _payload_link(fast, xfer, plane)
    nbytes = int(hop.get("bytes") or 0)
    if nbytes <= 0:
        nbytes = kv_bytes(int(hop.get("tokens") or 0))
    seconds = link.seconds(nbytes)
    latency_ms = round(seconds * 1e3, 6)
    return {
        "xfer": xfer,
        "transport": link.transport,
        "fabric": link.fabric,
        "switch": link.switch,
        "bytes": nbytes,
        "latency_ms": latency_ms,
        "gbps": link.gbps,
        "cpu_in_path": link.cpu_in_path,
        "rdma": link.rdma,
        "flags": transfer_flags(plane, link, xfer=xfer, latency_ms=latency_ms),
    }


def put(hop: dict, plane: Plane | None = None) -> dict:
    return transfer(hop, plane=plane)


def report(
    *,
    tokens: int = 4096,
    plane: Plane | None = None,
) -> list[str]:
    plane = plane or env_plane()
    nbytes = kv_bytes(tokens)
    paths = (
        ("nvlink", Device(0, 0), Device(0, 1), plane),
        ("ib", Device(0, 0), Device(1, 0), plane),
        ("cpu", Device(0, 0), Device(1, 0), Plane(
            ib_disable=True,
            ib_active=plane.ib_active,
            p2p_disable=plane.p2p_disable,
            p2p_level=plane.p2p_level,
            scale_out=plane.scale_out,
            roce_pfc=plane.roce_pfc,
            ib_ports=plane.ib_ports,
            gpus_per_node=plane.gpus_per_node,
        )),
    )
    lines = [f"kv tokens={tokens} bytes={nbytes}  (Llama-3 70B GQA, fp16 K+V)"]
    for label, src, dst, path_plane in paths:
        hop = transfer({"tokens": tokens}, src=src, dst=dst, plane=path_plane)
        flags = ",".join(hop["flags"]) or "none"
        lines.append(
            f"{label:<7} xfer={hop['xfer']:<4} transport={hop['transport']:<10} "
            f"switch={hop['switch']:<14} {fmt_gbps(hop['gbps'])} GB/s  "
            f"time={hop['latency_ms']:.3f} ms  flags {flags}"
        )
    return lines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="NIXL KV transfer on NVLink, RDMA, or the CPU path")
    parser.add_argument("--tokens", type=int, default=4096)
    args = parser.parse_args(argv)
    for line in report(tokens=args.tokens):
        print(line)


if __name__ == "__main__":
    main()
