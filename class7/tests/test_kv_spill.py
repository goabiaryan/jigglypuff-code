from __future__ import annotations

from gateway.admission import Gateway
from gateway.metrics import METRICS
from gateway.types import Request
from router.kv_spill import CPU_DEST, DECODE_GPU, PREFILL_GPU, SPILL_COUNT, device_of, record
from router.kvbus import KVBus
from router.pools import FakeWorker
from router.router import Router
from store.cache import get_store


def _req(i: int) -> Request:
    return Request(
        id=f"s{i}",
        arrival_t=float(i),
        priority=1,
        prompt_tokens=32,
        max_new_tokens=8,
        prefix_hash=f"p{i}",
        timeout_s=30.0,
        tenant="lab",
    )


def test_workers_land_on_different_gpus() -> None:
    assert device_of("prefill-0") == PREFILL_GPU
    assert device_of("text-0") == PREFILL_GPU
    assert device_of("decode-0") == DECODE_GPU
    assert device_of("vision-0") == DECODE_GPU


def test_every_spill_goes_to_cpu() -> None:
    row = record({"src": "vision-0", "dst": "text-0", "tokens": 32, "req_id": "v"}, 0)
    assert row["src"] == DECODE_GPU
    assert row["dst"] == CPU_DEST
    assert row["xfer"] == "cpu"

    bus = KVBus()
    prefill = FakeWorker("prefill-0", bus=bus)
    decode = FakeWorker("decode-0", bus=bus)
    gw = Gateway(Router([prefill], [decode]))
    for i in range(SPILL_COUNT):
        resp = gw.handle(_req(i))
        assert resp.status == 200
    assert all(
        row["src"] == PREFILL_GPU and row["dst"] == CPU_DEST and row["device"] == "cpu" and row["xfer"] == "cpu"
        for row in bus.spills
    )
    assert all(row["cpu_in_path"] is True for row in bus.spills)
    assert METRICS.kv_evict_gpu_total == 0
    assert METRICS.kv_evict_cpu_total == SPILL_COUNT
    assert METRICS.kv_evict_total == SPILL_COUNT
    assert len(get_store().spill_values()) == SPILL_COUNT
    assert len(get_store().kv_values()) == SPILL_COUNT
