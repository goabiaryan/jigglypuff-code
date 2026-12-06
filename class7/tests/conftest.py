from __future__ import annotations

import os
from pathlib import Path

import pytest

from gateway.metrics import METRICS
from store.cache import reset_store

ROOT = Path(__file__).resolve().parents[1]
TRACES = ROOT / "traces"
K8S = ROOT / "k8s-config"

@pytest.fixture(autouse=True)
def _reset_metrics(request: pytest.FixtureRequest) -> None:
    os.environ.pop("TRACE_PATH", None)
    os.environ.pop("MOONCAKE_URL", None)
    os.environ.pop("LAB_SPLIT", None)
    for key in (
        "KV_BACKEND",
        "KV_NODES",
        "KV_PLACEMENT",
        "NCCL_IB_DISABLE",
        "NCCL_IB_HCA",
        "NCCL_P2P_DISABLE",
        "NCCL_P2P_LEVEL",
        "NCCL_SOCKET_IFNAME",
        "NIXL_BACKEND",
        "SCALE_OUT",
        "ROCE_PFC",
        "IB_PORT_ACTIVE",
        "GPUS_PER_NODE",
    ):
        os.environ.pop(key, None)
    from router.mooncake import STORE

    STORE.reset()
    saved_redis = os.environ.pop("REDIS_URL", None)
    reset_store()
    saved: dict[str, str | None] = {}
    if request.node.get_closest_marker("lambda") is None:
        for key in ("PREFILL_URLS", "DECODE_URLS", "OVERFLOW_BASE_URL", "OVERFLOW_API_KEY"):
            saved[key] = os.environ.pop(key, None)
    METRICS.reset()
    yield
    METRICS.reset()
    reset_store()
    for key, value in saved.items():
        if value is not None:
            os.environ[key] = value
    if saved_redis is not None:
        os.environ["REDIS_URL"] = saved_redis
