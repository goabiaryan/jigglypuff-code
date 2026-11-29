from __future__ import annotations

from gateway.admission import Gateway
from gateway.signals import (
    Fleet,
    ReplicaSample,
    effective_deadline,
    estimate_total,
    place_score,
    queue_bound,
    score_load,
    should_shed,
)
from router.pools import FakeWorker, parse_vllm_metrics
from router.router import Router
from gateway.types import Request
from store.cache import MemoryStore, get_store

TEXT = """
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="lab"} 3
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{model_name="lab"} 2
# TYPE vllm:num_requests_waiting_by_reason gauge
vllm:num_requests_waiting_by_reason{reason="capacity"} 2
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{model_name="lab"} 0.4
# TYPE vllm:prefix_cache_queries_total counter
vllm:prefix_cache_queries_total{model_name="lab"} 100
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{model_name="lab"} 40
# TYPE vllm:request_queue_time_seconds histogram
vllm:request_queue_time_seconds_sum 1.5
vllm:request_queue_time_seconds_count 3
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_sum 0.6
vllm:time_to_first_token_seconds_count 3
"""


def _req(**kw) -> Request:
    base = dict(
        id="s0",
        arrival_t=0.0,
        priority=1,
        prompt_tokens=32,
        max_new_tokens=8,
        prefix_hash="p",
        timeout_s=30.0,
        tenant="lab",
    )
    base.update(kw)
    return Request(**base)


def _fleet(*usages: float, waiting: float = 0, age: float = 0, now: float = 100.0) -> Fleet:
    replicas = [
        ReplicaSample(
            pod_id=f"r{i}",
            scraped_at=now - age,
            running=0,
            waiting=waiting,
            kv_cache_usage=usage,
        )
        for i, usage in enumerate(usages)
    ]
    return Fleet(replicas=replicas, now=now)


def test_parse_keeps_the_eight_scraped_lines() -> None:
    parsed = parse_vllm_metrics(TEXT)
    assert parsed["running"] == 3
    assert parsed["waiting"] == 2
    assert parsed["waiting_by_reason"] == 2
    assert parsed["kv_cache_usage"] == 0.4
    assert parsed["prefix_queries"] == 100
    assert parsed["prefix_hits"] == 40
    assert parsed["queue_time_sum"] == 1.5
    assert parsed["queue_time_count"] == 3
    assert parsed["ttft_sum"] == 0.6
    assert parsed["ttft_count"] == 3


def test_should_shed_matches_the_slide_rules() -> None:
    assert should_shed(_fleet(0.1, age=9), 10) == "no_signal"
    assert should_shed(_fleet(0.95), 10) == "kv_pressure"
    assert should_shed(_fleet(0.1, waiting=20), 10) == "queue_depth"
    tight = Fleet(
        replicas=[ReplicaSample(pod_id="r0", scraped_at=100, kv_cache_usage=0.0, max_model_len=100)],
        now=100,
    )
    assert should_shed(tight, 101) == "no_headroom"
    healthy = _fleet(0.2)
    assert should_shed(healthy, 10) is None
    assert estimate_total(healthy, 100, 200) > 0


def test_queue_pops_earliest_deadline_and_ages() -> None:
    store = MemoryStore()
    store.push_queue({"request_id": "late", "deadline": 50, "enqueued_at": 0})
    store.push_queue({"request_id": "soon", "deadline": 10, "enqueued_at": 0})
    store.push_queue({"request_id": "aged", "deadline": 40, "enqueued_at": 0})
    assert effective_deadline(40, now=30, enqueued_at=0, gain=1) == 10
    first = store.pop_next(0)
    assert first is not None and first["request_id"] == "soon"
    aged = store.pop_next(35)
    assert aged is not None and aged["request_id"] == "aged"


def test_error_log_records_admission_codes() -> None:
    worker = FakeWorker("p0", kv_capacity=1000)
    worker._kv_by_req["warm"] = 960
    gw = Gateway(Router([worker], [worker]), tokens_per_min=100_000)
    resp = gw.handle(_req())
    assert resp.status == 503
    assert resp.reason == "kv_pressure"
    assert resp.headers["Retry-After"] == "5"
    errors = get_store().recent_errors()
    assert errors[0]["reason"] == "kv_pressure"
    assert errors[0]["status"] == 503
    fleet = get_store().fleet()
    assert fleet.replicas and fleet.replicas[0].kv_cache_usage is not None
    assert fleet.kv_usage_max > 0.9


def test_deadline_refusal_names_the_estimate() -> None:
    worker = FakeWorker("p0")
    gw = Gateway(Router([worker], [worker]), tokens_per_min=100_000)
    resp = gw.handle(_req(prompt_tokens=100, max_new_tokens=100, timeout_s=0.01))
    assert resp.status == 429
    assert resp.reason == "deadline_unmeetable"
    assert "estimate_s" in resp.body["error"]


def test_place_score_trades_prefix_against_load() -> None:
    light = place_score(matched=18_000, prompt=20_000, load=score_load(1, 1, 0.1))
    heavy = place_score(matched=0, prompt=20_000, load=score_load(40, 8, 0.9))
    assert light > heavy
    assert queue_bound(50, budget_s=1, floor=1) == 50
