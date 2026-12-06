from __future__ import annotations

import pytest

from router.fabric import (
    IB_HDR_GBPS,
    NVLINK_GBPS,
    Device,
    Plane,
    choose_link,
    kv_bytes,
    report as fabric_report,
)
from router.mooncake import STORE, transfer_kv
from router.nccl import collective, ring_steps
from router.nixl import transfer
from gateway.repl import Lab

MIB = 512 * 1024 * 1024


def test_nvlink_is_36x_one_ib_port() -> None:
    assert NVLINK_GBPS / IB_HDR_GBPS == 36
    text = "\n".join(fabric_report())
    assert "36×" in text
    assert "NVSwitch" in text


def test_same_node_stays_on_nvswitch_when_ib_is_off() -> None:
    off = Plane(ib_disable=True, ib_active=False)
    link = choose_link(Device(0, 0), Device(0, 3), off)
    assert link.transport == "nvlink"
    assert link.switch == "nvswitch"
    assert link.cpu_in_path is False
    pcie = choose_link(Device(0, 0), Device(0, 1), Plane(p2p_disable=True))
    assert pcie.transport == "pcie"
    assert pcie.cpu_in_path is True


def test_cross_node_uses_ib_and_falls_back_to_socket() -> None:
    link = choose_link(Device(0, 0), Device(1, 0), Plane())
    assert link.transport == "ib"
    assert link.rdma is True
    assert link.gbps == IB_HDR_GBPS * 2
    assert link.switch == "tor-leaf-spine"
    down = choose_link(Device(0, 0), Device(1, 0), Plane(ib_disable=True))
    assert down.transport == "NET/Socket"
    assert down.cpu_in_path is True
    silent = choose_link(Device(0, 0), Device(1, 0), Plane(ib_active=False))
    assert silent.transport == "NET/Socket"
    one_hca = choose_link(Device(0, 0), Device(1, 0), Plane(ib_ports=1))
    assert one_hca.gbps == IB_HDR_GBPS


def test_roce_without_pfc_is_flagged() -> None:
    plane = Plane(scale_out="roce", roce_pfc=False)
    result = collective("all_reduce", MIB, gpus=8, nodes=2, plane=plane)
    assert result["transport"] == "roce"
    assert "roce_no_pfc" in result["flags"]
    assert "tp_crosses_node" in result["flags"]


def test_ring_allreduce_is_linear_in_ranks() -> None:
    steps, frac = ring_steps("all_reduce", 8)
    assert steps == 14
    assert frac == pytest.approx(1.75)
    assert ring_steps("all_gather", 8)[0] == 7
    assert ring_steps("reduce_scatter", 1) == (0, 0.0)


def test_allreduce_hits_nvlink_and_ib_targets() -> None:
    local = collective("all_reduce", MIB, gpus=8, nodes=1, plane=Plane())
    assert local["transport"] == "nvlink"
    assert local["switch"] == "nvswitch"
    assert local["algbw_gbps"] > 150
    assert local["healthy"] is True
    assert local["flags"] == []
    remote = collective("all_reduce", MIB, gpus=8, nodes=2, plane=Plane())
    assert remote["transport"] == "ib"
    assert remote["algbw_gbps"] > 20
    assert remote["latency_ms"] > local["latency_ms"]
    assert "tp_crosses_node" in remote["flags"]
    socket = collective("all_reduce", MIB, gpus=8, nodes=2, plane=Plane(ib_disable=True))
    assert socket["transport"] == "NET/Socket"
    assert socket["healthy"] is False
    assert "net_socket" in socket["flags"]
    assert socket["algbw_gbps"] < remote["algbw_gbps"] / 10


def test_nccl_refuses_a_rank_count_that_does_not_divide() -> None:
    with pytest.raises(ValueError):
        collective("all_reduce", MIB, gpus=8, nodes=3)


def test_nixl_picks_shm_gdr_or_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    tokens = 4096
    assert 1_000_000_000 < kv_bytes(tokens) < 8_000_000_000
    same = transfer({"tokens": tokens}, src=Device(0, 0), dst=Device(0, 1), plane=Plane())
    assert same["xfer"] == "shm"
    assert same["switch"] == "nvswitch"
    assert 0.5 <= same["latency_ms"] <= 2.0
    rdma = transfer({"tokens": tokens}, src=Device(0, 0), dst=Device(1, 0), plane=Plane())
    assert rdma["xfer"] == "gdr"
    assert rdma["rdma"] is True
    assert rdma["latency_ms"] > 2.0
    cpu = transfer(
        {"tokens": tokens},
        src=Device(0, 0),
        dst=Device(1, 0),
        plane=Plane(ib_disable=True),
    )
    assert cpu["xfer"] == "cpu"
    assert cpu["transport"] == "NET/Socket"
    assert "cpu_path" in cpu["flags"]
    assert "kv_over_50ms" in cpu["flags"]
    assert cpu["latency_ms"] > 50
    monkeypatch.setenv("NIXL_BACKEND", "ucx")
    ucx = transfer({"tokens": tokens}, src=Device(0, 0), dst=Device(1, 0), plane=Plane())
    assert ucx["xfer"] == "ucx"
    assert ucx["rdma"] is True


def test_mooncake_records_the_nixl_hop(monkeypatch: pytest.MonkeyPatch) -> None:
    STORE.reset()
    local = transfer_kv({"src": "p0", "dst": "d0", "tokens": 32, "req_id": "a"})
    assert local["xfer"] == "shm"
    assert local["switch"] == "nvswitch"
    monkeypatch.setenv("KV_PLACEMENT", "p0=0:0,d0=1:0")
    remote = transfer_kv({"src": "p0", "dst": "d0", "tokens": 128, "req_id": "b"})
    assert remote["xfer"] == "gdr"
    assert remote["fabric"] == "scale-out"
    text = STORE.render_metrics()
    assert "mooncake_hops_total 2" in text
    assert "mooncake_nixl_nvlink_total 1" in text
    assert "mooncake_nixl_rdma_total 1" in text
    assert "mooncake_nixl_cpu_total 0" in text


def test_repl_prints_the_three_planes() -> None:
    lab = Lab()
    fabric = "\n".join(lab.exec("fabric"))
    nccl = "\n".join(lab.exec("nccl"))
    nixl = "\n".join(lab.exec("nixl"))
    assert "36×" in fabric
    assert "transport nvlink" in nccl and "transport ib" in nccl
    assert "xfer=shm" in nixl and "xfer=gdr" in nixl and "xfer=cpu" in nixl
