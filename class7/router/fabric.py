"""Scale-up and scale-out links for the Week 7 communication plane.

The budget is an H100 SXM node, not a live `nvidia-smi` reading.
NVLink on an NVSwitch is 900 GB/s and stays off the CPU.
One IB HDR port is 25 GB/s, so the scale-up path is 36× that port.
A node in the slides has two 200 Gb ports (50 GB/s). 400GbE is also 50 GB/s.
NCCL collectives use this fabric. NIXL uses it to move KV blocks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

GB = 1_000_000_000

NVLINK_GBPS = 900.0
NVLINK_LATENCY_US = 0.8
NVSWITCH_GPUS = 8
IB_HDR_GBPS = 25.0
IB_LATENCY_US = 1.0
IB_PORTS = 2
ROCE_GBPS = 50.0
ROCE_LATENCY_US = 2.0
TCP_LATENCY_US = 50.0
TCP_SLOWDOWN = 15.0
PCIE_GBPS = 64.0
PCIE_LATENCY_US = 50.0

NCCL_ALG_BW_NVLINK_GBPS = 150.0
NCCL_ALG_BW_IB_GBPS = 20.0
KV_SLOW_MS = 50.0

# Llama-3 70B GQA: K and V, 80 layers, 8 KV heads, head dim 128, fp16.
LLAMA70_LAYERS = 80
LLAMA70_KV_HEADS = 8
LLAMA70_HEAD_DIM = 128


def kv_bytes(
    tokens: int,
    *,
    layers: int = LLAMA70_LAYERS,
    kv_heads: int = LLAMA70_KV_HEADS,
    head_dim: int = LLAMA70_HEAD_DIM,
    dtype_bytes: int = 2,
) -> int:
    return int(tokens) * 2 * layers * kv_heads * head_dim * dtype_bytes


@dataclass(frozen=True)
class Plane:
    ib_disable: bool = False
    ib_active: bool = True
    p2p_disable: bool = False
    p2p_level: str = "NVL"
    scale_out: str = "ib"
    roce_pfc: bool = True
    ib_ports: int = IB_PORTS
    gpus_per_node: int = NVSWITCH_GPUS

    def inter_gbps(self) -> float:
        if self.scale_out == "roce":
            return ROCE_GBPS
        if self.scale_out == "ethernet":
            return ROCE_GBPS
        return IB_HDR_GBPS * max(1, self.ib_ports)


def env_plane() -> Plane:
    hca = os.environ.get("NCCL_IB_HCA", "mlx5_0,mlx5_1")
    ports = max(1, len([part for part in hca.split(",") if part.strip()]))
    nodes = os.environ.get("GPUS_PER_NODE", str(NVSWITCH_GPUS))
    return Plane(
        ib_disable=os.environ.get("NCCL_IB_DISABLE", "0") == "1",
        ib_active=os.environ.get("IB_PORT_ACTIVE", "1") != "0",
        p2p_disable=os.environ.get("NCCL_P2P_DISABLE", "0") == "1",
        p2p_level=os.environ.get("NCCL_P2P_LEVEL", "NVL") or "NVL",
        scale_out=(os.environ.get("SCALE_OUT", "ib") or "ib").strip().lower(),
        roce_pfc=os.environ.get("ROCE_PFC", "1") != "0",
        ib_ports=ports,
        gpus_per_node=int(nodes),
    )


@dataclass(frozen=True)
class Device:
    node: int
    gpu: int


@dataclass(frozen=True)
class Link:
    name: str
    transport: str
    fabric: str
    gbps: float
    latency_us: float
    cpu_in_path: bool
    rdma: bool
    switch: str

    def seconds(self, nbytes: int) -> float:
        moved = max(0, int(nbytes))
        return (self.latency_us * 1e-6) + (moved / (self.gbps * GB))


def nvlink_link() -> Link:
    return Link("nvlink", "nvlink", "scale-up", NVLINK_GBPS, NVLINK_LATENCY_US, False, False, "nvswitch")


def pcie_link() -> Link:
    return Link("pcie", "pcie", "scale-up", PCIE_GBPS, PCIE_LATENCY_US, True, False, "pcie")


def ib_link(plane: Plane) -> Link:
    return Link("ib", "ib", "scale-out", plane.inter_gbps(), IB_LATENCY_US, False, True, "tor-leaf-spine")


def roce_link(plane: Plane) -> Link:
    return Link("roce", "roce", "scale-out", plane.inter_gbps(), ROCE_LATENCY_US, False, True, "tor-leaf-spine")


def ethernet_link(plane: Plane) -> Link:
    return Link("ethernet", "ethernet", "scale-out", plane.inter_gbps(), TCP_LATENCY_US, True, False, "tor-leaf-spine")


def tcp_link(plane: Plane) -> Link:
    return Link(
        "tcp",
        "NET/Socket",
        "scale-out",
        plane.inter_gbps() / TCP_SLOWDOWN,
        TCP_LATENCY_US,
        True,
        False,
        "socket",
    )


def _rdma_down(plane: Plane) -> bool:
    if plane.scale_out in {"tcp", "ethernet"}:
        return True
    if plane.ib_disable:
        return True
    if plane.scale_out == "ib" and not plane.ib_active:
        return True
    return False


def choose_link(src: Device, dst: Device, plane: Plane | None = None) -> Link:
    plane = plane or env_plane()
    if src.node == dst.node:
        if plane.p2p_disable:
            return pcie_link()
        return nvlink_link()
    if _rdma_down(plane):
        return tcp_link(plane)
    if plane.scale_out == "roce":
        return roce_link(plane)
    return ib_link(plane)


def locate(worker: str, plane: Plane | None = None) -> Device:
    plane = plane or env_plane()
    table = _placement()
    if worker in table:
        return table[worker]
    gpu = sum(ord(ch) for ch in worker) % plane.gpus_per_node
    nodes = int(os.environ.get("KV_NODES", "1") or "1")
    if nodes > 1 and not _on_prefill(worker):
        return Device(min(nodes - 1, 1), gpu)
    return Device(0, gpu)


def _on_prefill(worker: str) -> bool:
    name = worker.lower()
    return name.startswith("p") or "prefill" in name


def _placement() -> dict[str, Device]:
    raw = os.environ.get("KV_PLACEMENT", "").strip()
    found: dict[str, Device] = {}
    if not raw:
        return found
    for item in raw.split(","):
        if "=" not in item:
            continue
        worker, spec = item.split("=", 1)
        node_s, _, gpu_s = spec.partition(":")
        found[worker.strip()] = Device(int(node_s), int(gpu_s or "0"))
    return found


def collective_flags(plane: Plane, link: Link, *, nodes: int) -> list[str]:
    flags: list[str] = []
    if nodes > 1:
        flags.append("tp_crosses_node")
    if link.transport == "NET/Socket":
        flags.append("net_socket")
    if nodes > 1 and plane.scale_out == "ib" and not plane.ib_active:
        flags.append("ib_not_active")
    if link.name == "roce" and not plane.roce_pfc:
        flags.append("roce_no_pfc")
    return flags


def transfer_flags(plane: Plane, link: Link, *, xfer: str, latency_ms: float) -> list[str]:
    flags: list[str] = []
    if link.transport == "NET/Socket":
        flags.append("net_socket")
    if xfer == "cpu":
        flags.append("cpu_path")
    if link.fabric == "scale-out" and plane.scale_out == "ib" and not plane.ib_active:
        flags.append("ib_not_active")
    if link.name == "roce" and not plane.roce_pfc:
        flags.append("roce_no_pfc")
    if latency_ms > KV_SLOW_MS:
        flags.append("kv_over_50ms")
    return flags


def fmt_gbps(value: float) -> str:
    if abs(value - round(value)) < 0.05:
        return f"{round(value):.0f}"
    return f"{value:.1f}"


def report() -> list[str]:
    gap = NVLINK_GBPS / IB_HDR_GBPS
    return [
        f"scale-up  NVLink/NVSwitch  {NVLINK_GBPS:.0f} GB/s  {NVLINK_LATENCY_US:g} μs  "
        f"{NVSWITCH_GPUS} GPUs  cpu=no",
        f"scale-out IB HDR {IB_HDR_GBPS:.0f} GB/s ×{IB_PORTS} ports  "
        f"RoCE/400GbE {ROCE_GBPS:.0f} GB/s  TCP ~{TCP_SLOWDOWN:.0f}× slower",
        f"gap NVLink/IB-port {gap:.0f}×   leaf→spine oversubscription 4:1",
        "NCCL rings this fabric. NIXL moves KV on it. Mooncake calls NIXL between pools.",
    ]


def main() -> None:
    for line in report():
        print(line)


if __name__ == "__main__":
    main()
