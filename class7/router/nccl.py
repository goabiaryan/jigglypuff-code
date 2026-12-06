"""NCCL collectives on the scale-up or scale-out fabric.

Ring all-reduce, all-gather, and reduce-scatter. A ring sends O(n) messages
per GPU. Ranks that fit on one node stay on NVLink through the NVSwitch.
Ranks that span nodes take IB or RoCE, or NET/Socket when IB is missing.
That socket fallback is the silent 10–20× drop.
"""

from __future__ import annotations

import argparse

from router.fabric import (
    GB,
    NCCL_ALG_BW_IB_GBPS,
    NCCL_ALG_BW_NVLINK_GBPS,
    Device,
    Link,
    Plane,
    choose_link,
    collective_flags,
    env_plane,
    fmt_gbps,
    kv_bytes,
    locate,
    nvlink_link,
)

COLLECTIVES = ("all_reduce", "all_gather", "reduce_scatter")
_LARGE = 8 * 1024 * 1024


def ring_steps(collective: str, ranks: int) -> tuple[int, float]:
    if collective not in COLLECTIVES:
        raise ValueError(f"unknown collective {collective}")
    if ranks <= 1:
        return 0, 0.0
    if collective == "all_reduce":
        return 2 * (ranks - 1), 2.0 * (ranks - 1) / ranks
    return ranks - 1, (ranks - 1) / ranks


def ring_seconds(collective: str, nbytes: int, ranks: int, link: Link) -> float:
    steps, frac = ring_steps(collective, ranks)
    if steps == 0:
        return 0.0
    return steps * (link.latency_us * 1e-6) + frac * max(0, nbytes) / (link.gbps * GB)


def hierarchical_seconds(
    collective: str,
    nbytes: int,
    ranks: int,
    nodes: int,
    intra: Link,
    inter: Link,
) -> float:
    if nodes <= 1:
        return ring_seconds(collective, nbytes, ranks, intra)
    local = ranks // nodes
    if collective == "all_reduce":
        shard = 0 if nbytes <= 0 else nbytes // local
        return (
            ring_seconds("reduce_scatter", nbytes, local, intra)
            + ring_seconds("all_reduce", shard, nodes, inter)
            + ring_seconds("all_gather", nbytes, local, intra)
        )
    shard = 0 if nbytes <= 0 else nbytes // local
    return ring_seconds(collective, nbytes, local, intra) + ring_seconds(collective, shard, nodes, inter)


def _check(ranks: int, nodes: int) -> None:
    if ranks < 1 or nodes < 1:
        raise ValueError("ranks and nodes must be >= 1")
    if ranks % nodes != 0:
        raise ValueError(f"{ranks} ranks do not divide across {nodes} nodes")


def _inter_endpoint(plane: Plane) -> Link:
    # Node 0 GPU 0 to node 1 GPU 0. Same-node callers never ask for this.
    return choose_link(Device(0, 0), Device(1, 0), plane)


def collective(
    name: str,
    nbytes: int,
    *,
    gpus: int = 8,
    nodes: int = 1,
    plane: Plane | None = None,
) -> dict:
    plane = plane or env_plane()
    _check(gpus, nodes)
    intra = nvlink_link() if not plane.p2p_disable else choose_link(Device(0, 0), Device(0, 1), plane)
    inter = intra if nodes <= 1 else _inter_endpoint(plane)
    link = intra if nodes <= 1 else inter
    seconds = hierarchical_seconds(name, nbytes, gpus, nodes, intra, inter)
    algbw = (nbytes / seconds / GB) if seconds > 0 and nbytes > 0 else 0.0
    target = _target(link.transport)
    return {
        "name": name,
        "collective": name,
        "bytes": int(nbytes),
        "ranks": gpus,
        "nodes": nodes,
        "transport": link.transport,
        "switch": link.switch,
        "fabric": link.fabric,
        "latency_ms": round(seconds * 1e3, 6),
        "algbw_gbps": round(algbw, 3),
        "bus_gbps": link.gbps,
        "cpu_in_path": link.cpu_in_path,
        "rdma": link.rdma,
        "p2p_level": plane.p2p_level,
        "target_gbps": target,
        "healthy": _healthy(algbw, nbytes, link.transport),
        "blocking": True,
        "flags": collective_flags(plane, link, nodes=nodes),
    }


def _target(transport: str) -> float:
    if transport == "nvlink":
        return NCCL_ALG_BW_NVLINK_GBPS
    if transport in {"ib", "roce"}:
        return NCCL_ALG_BW_IB_GBPS
    return 0.0


def _healthy(algbw: float, nbytes: int, transport: str) -> bool:
    target = _target(transport)
    if target <= 0:
        return False
    if nbytes < _LARGE:
        return True
    return algbw >= target


def put(hop: dict, plane: Plane | None = None) -> dict:
    """Point-to-point send. KV transfer belongs to NIXL; this is the NCCL path."""
    plane = plane or env_plane()
    src = locate(str(hop.get("src") or "p0"), plane)
    dst = locate(str(hop.get("dst") or "d0"), plane)
    link = choose_link(src, dst, plane)
    nbytes = int(hop.get("bytes") or 0)
    if nbytes <= 0:
        nbytes = kv_bytes(int(hop.get("tokens") or 0))
    seconds = link.seconds(nbytes)
    flags: list[str] = []
    if src.node != dst.node:
        flags.append("left_nvswitch")
    flags.extend(flag for flag in collective_flags(plane, link, nodes=1) if flag not in flags)
    if src.node != dst.node and plane.scale_out == "ib" and not plane.ib_active and "ib_not_active" not in flags:
        flags.append("ib_not_active")
    return {
        "collective": "send",
        "transport": link.transport,
        "switch": link.switch,
        "fabric": link.fabric,
        "bytes": nbytes,
        "latency_ms": round(seconds * 1e3, 6),
        "gbps": link.gbps,
        "cpu_in_path": link.cpu_in_path,
        "rdma": link.rdma,
        "p2p_level": plane.p2p_level,
        "blocking": True,
        "flags": flags,
    }


def report(
    *,
    name: str = "all_reduce",
    nbytes: int = 512 * 1024 * 1024,
    gpus: int = 8,
    nodes: int = 1,
    plane: Plane | None = None,
) -> list[str]:
    result = collective(name, nbytes, gpus=gpus, nodes=nodes, plane=plane)
    flags = ",".join(result["flags"]) or "none"
    return [
        f"collective {result['name']} bytes={result['bytes']} ranks={result['ranks']} nodes={result['nodes']}",
        f"transport {result['transport']} switch={result['switch']} fabric={result['fabric']} "
        f"cpu={int(result['cpu_in_path'])} rdma={int(result['rdma'])} p2p={result['p2p_level']}",
        f"algbw={result['algbw_gbps']:.1f} GB/s bus={fmt_gbps(result['bus_gbps'])} GB/s "
        f"time={result['latency_ms']:.3f} ms target={result['target_gbps']:.0f} "
        f"healthy={int(result['healthy'])}",
        f"flags {flags}",
    ]


def parse_size(text: str) -> int:
    raw = text.strip().lower()
    if raw.endswith("gb"):
        return int(float(raw[:-2]) * GB)
    units = (("g", 1024 ** 3), ("m", 1024 ** 2), ("k", 1024))
    for suffix, scale in units:
        if raw.endswith(suffix):
            return int(float(raw[: -len(suffix)]) * scale)
    return int(raw)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="NCCL ring collective on NVLink or scale-out")
    parser.add_argument("--collective", default="all_reduce", choices=COLLECTIVES)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--nodes", type=int, default=0, help="0 prints one node and two nodes")
    parser.add_argument("--bytes", default="512M")
    args = parser.parse_args(argv)
    nbytes = parse_size(args.bytes)
    node_list = (1, 2) if args.nodes == 0 else (args.nodes,)
    for nodes in node_list:
        for line in report(name=args.collective, nbytes=nbytes, gpus=args.gpus, nodes=nodes):
            print(line)
        print()


if __name__ == "__main__":
    main()
