from __future__ import annotations

import os
import time
import urllib.error
import urllib.request
from typing import Any

from router.kvbus import KVBus
from gateway.signals import MAX_MODEL_LEN, ReplicaSample
from gateway.types import KV_SATURATION, Request, SliceOOM, Snapshot, request_messages
from store.cache import get_store

PREFILL_CHUNK = 64
DECODE_PACK = 8

SCRAPE_INTERVAL_S = 1.0

_GAUGE_FIRST = {
    "vllm:kv_cache_usage_perc": "kv_cache_usage",
    "vllm:gpu_cache_usage_perc": "gpu_cache_usage",
    "vllm:num_requests_waiting": "waiting",
    "vllm:num_requests_running": "running",
}
_COUNTER_SUM = {
    "vllm:num_requests_waiting_by_reason": "waiting_by_reason",
    "vllm:prefix_cache_queries_total": "prefix_queries",
    "vllm:prefix_cache_hits_total": "prefix_hits",
    "vllm:request_queue_time_seconds_sum": "queue_time_sum",
    "vllm:request_queue_time_seconds_count": "queue_time_count",
    "vllm:time_to_first_token_seconds_sum": "ttft_sum",
    "vllm:time_to_first_token_seconds_count": "ttft_count",
    "vllm:inter_token_latency_seconds_sum": "itl_sum",
    "vllm:inter_token_latency_seconds_count": "itl_count",
}


def parse_vllm_metrics(text: str) -> dict[str, float]:
    first: dict[str, float] = {}
    totals: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        try:
            value = float(line.rsplit(None, 1)[-1])
        except ValueError:
            continue
        if name in _GAUGE_FIRST and name not in first:
            first[name] = value
        elif name in _COUNTER_SUM:
            totals[name] = totals.get(name, 0.0) + value
    out: dict[str, float] = {}
    for src, dest in _GAUGE_FIRST.items():
        if src in first:
            out[dest] = first[src]
    for src, dest in _COUNTER_SUM.items():
        if src in totals:
            out[dest] = totals[src]
    usage = out.get("kv_cache_usage", out.get("gpu_cache_usage"))
    if usage is not None and usage > 1.0:
        usage = usage / 100.0
        if "kv_cache_usage" in out:
            out["kv_cache_usage"] = usage
        if "gpu_cache_usage" in out:
            out["gpu_cache_usage"] = usage
    if "gpu_cache_usage" not in out and usage is not None:
        out["gpu_cache_usage"] = usage
    if "kv_cache_usage" not in out and usage is not None:
        out["kv_cache_usage"] = usage
    return out

class FakeWorker:

    def __init__(
        self,
        id: str,
        *,
        kv_capacity: int = 50_000,
        bus: KVBus | None = None,
    ) -> None:
        self.id = id
        self.kv_capacity = kv_capacity
        self.bus = bus or KVBus()
        self.healthy = True
        self.saturating = False
        self.age_override: float | None = None
        self.soak_weight = 1.0
        self.preempted = False
        self.last_error: str | None = None
        self.decode_tokens_emitted = 0
        self._kv_by_req: dict[str, int] = {}
        self._phase_by_req: dict[str, str] = {}
        self._prefill_left: dict[str, int] = {}
        self._decode_left: dict[str, int] = {}
        self._reqs: dict[str, Request] = {}

    @property
    def kv_used(self) -> int:
        return int(sum(self._kv_by_req.values()))

    def enqueue(self, req: Request, phase: str = "both") -> dict | None:
        if req.aborted:
            return
        cached = self.bus.cached(self.id, req.prefix_hash)
        need = 0
        if phase in ("prefill", "both"):
            need += max(0, int(req.prompt_tokens) - int(cached))
        if phase in ("decode", "both"):
            need += int(req.max_new_tokens)
        if self.kv_used + need > self.kv_capacity:
            self.last_error = "slice_oom"
            raise SliceOOM("slice_oom")
        self._reqs[req.id] = req
        self._phase_by_req[req.id] = phase
        if phase in ("prefill", "both"):
            uncached = max(0, int(req.prompt_tokens) - int(cached))
            self._prefill_left[req.id] = uncached

            self._kv_by_req[req.id] = 0
            self.bus.record(self.id, req.prefix_hash, req.prompt_tokens)
            self._drain_prefill(req.id)
        else:
            self._kv_by_req.setdefault(req.id, 0)
        if phase in ("decode", "both"):
            self._decode_left[req.id] = int(req.max_new_tokens)
        return None

    def step(self) -> None:
        ready = [
            rid
            for rid, left in self._decode_left.items()
            if left > 0 and rid not in self._prefill_left
        ]
        packed = 0
        for rid in ready:
            if packed >= DECODE_PACK:
                break
            take = min(DECODE_PACK - packed, self._decode_left[rid])
            self._decode_left[rid] -= take
            self._kv_by_req[rid] = self._kv_by_req.get(rid, 0) + take
            self.decode_tokens_emitted += take
            packed += take
            if self._decode_left[rid] == 0:
                del self._decode_left[rid]

    def run_until_idle(self) -> None:
        while self._prefill_left or self._decode_left:
            if self._prefill_left:
                for rid in list(self._prefill_left):
                    self._drain_prefill(rid)
            if self._decode_left:
                self.step()

    def abort(self, req_id: str) -> None:
        self._kv_by_req.pop(req_id, None)
        self._prefill_left.pop(req_id, None)
        self._decode_left.pop(req_id, None)
        self._phase_by_req.pop(req_id, None)
        req = self._reqs.pop(req_id, None)
        if req is not None:
            req.aborted = True

    def snapshot(self) -> Snapshot:
        used = self.kv_used
        free = 1.0 - (used / self.kv_capacity) if self.kv_capacity else 0.0
        free = max(0.0, min(1.0, free))
        n = len(self._reqs)
        in_flight = used
        uncached = int(sum(self._prefill_left.values()))
        saturating = self.saturating or (free < (1.0 - KV_SATURATION))
        return Snapshot(
            pod_id=self.id,
            age_s=0.0 if self.age_override is None else float(self.age_override),
            healthy=self.healthy,
            saturating=saturating,
            kv_free_ratio=free,
            tokens_in_flight=in_flight,
            uncached_prefill_tokens=uncached,
            active_requests=n,
            queue_depth=len(self._prefill_left) + len(self._decode_left),
            waiting=len(self._prefill_left),
            running=n,
            prefix_tokens=self.bus.prefixes_for(self.id),
            soak_weight=self.soak_weight,
        )

    def _drain_prefill(self, req_id: str) -> None:
        left = self._prefill_left.get(req_id, 0)
        while left > 0:
            take = min(PREFILL_CHUNK, left)
            self._kv_by_req[req_id] = self._kv_by_req.get(req_id, 0) + take
            left -= take
        self._prefill_left.pop(req_id, None)

class VLLMWorker:

    def __init__(
        self,
        id: str,
        base_url: str,
        *,
        timeout_s: float = 8.0,
        bus: KVBus | None = None,
        model: str = "",
    ) -> None:
        self.id = id
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.bus = bus or KVBus()
        self.model = model or os.environ.get("LOCAL_MODEL", "lab")
        self._last: Snapshot | None = None
        self.healthy = True
        self.saturating = False
        self.kv_capacity = 0

    def enqueue(self, req: Request, phase: str = "both") -> dict | None:
        import json

        payload = {
            "model": self.model,
            "messages": request_messages(req),
            "max_tokens": max(1, int(req.max_new_tokens)),
        }
        raw = self._post("/v1/chat/completions", payload)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return {"choices": [{"message": {"content": raw[:240]}}]}
        if not isinstance(data, dict):
            return {"choices": [{"message": {"content": str(data)[:240]}}]}
        return data

    def snapshot(self) -> Snapshot:
        store = get_store()
        now = time.time()
        cached = store.get_replica(self.id)
        if cached is not None and cached.from_engine and now - cached.scraped_at <= SCRAPE_INTERVAL_S:
            snap = _snapshot_from_sample(cached, store.prefix_map(self.id), self.saturating)
            self._last = snap
            return snap
        try:
            raw = self._get("/metrics", timeout_s=3.0)
        except urllib.error.HTTPError:
            return Snapshot(pod_id=self.id, age_s=0.0, healthy=self.healthy, saturating=self.saturating)
        except (urllib.error.URLError, TimeoutError, OSError):
            return Snapshot(pod_id=self.id, age_s=0.0, healthy=False, saturating=self.saturating)
        sample = _sample_from_parsed(self.id, parse_vllm_metrics(raw), now)
        store.put_replica(sample)
        snap = _snapshot_from_sample(sample, store.prefix_map(self.id), self.saturating)
        self._last = snap
        return snap

    def abort(self, req_id: str) -> None:
        return None

    def _get(self, path: str, timeout_s: float | None = None) -> str:
        url = self.base_url + path
        with urllib.request.urlopen(url, timeout=timeout_s or self.timeout_s) as resp:
            return resp.read().decode("utf-8")

    def _post(self, path: str, payload: dict[str, Any]) -> str:
        import json

        url = self.base_url + path
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8")
            if exc.code >= 500:
                raise
            return raw

def _rewrite_url(url: str) -> str:
    return url.replace("YOUR_LAMBDA_IP", "127.0.0.1")

def _urls(env_name: str) -> list[str]:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return []
    return [_rewrite_url(u.strip()) for u in raw.split(",") if u.strip()]

def build_pools(n_fake: int = 2, bus: KVBus | None = None) -> tuple[list[Any], list[Any]]:

    prefill_urls = _urls("PREFILL_URLS")
    if not prefill_urls:
        bus = bus or KVBus()
        prefill = [FakeWorker(f"prefill-{i}", bus=bus) for i in range(n_fake)]
        decode = [FakeWorker(f"decode-{i}", bus=bus) for i in range(n_fake)]
        return prefill, decode

    decode_urls = _urls("DECODE_URLS")
    topology = os.environ.get("LAB_TOPOLOGY", "disaggregated")
    same = (not decode_urls) or decode_urls == prefill_urls or topology == "aggregated"
    bus = bus or KVBus()
    text_model = os.environ.get("TEXT_MODEL", os.environ.get("LOCAL_MODEL", "Qwen/Qwen2.5-3B-Instruct"))
    vision_model = os.environ.get("VISION_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
    if same:
        engines = [VLLMWorker(f"engine-{i}", url, bus=bus, model=text_model) for i, url in enumerate(prefill_urls)]
        return engines, engines

    text = [VLLMWorker(f"text-{i}", url, bus=bus, model=text_model) for i, url in enumerate(prefill_urls)]
    vision = [VLLMWorker(f"vision-{i}", url, bus=bus, model=vision_model) for i, url in enumerate(decode_urls)]
    return text, vision


def _sample_from_parsed(pod_id: str, parsed: dict[str, float], now: float) -> ReplicaSample:
    usage = parsed.get("kv_cache_usage", parsed.get("gpu_cache_usage"))
    return ReplicaSample(
        pod_id=pod_id,
        scraped_at=now,
        running=float(parsed.get("running") or 0),
        waiting=float(parsed.get("waiting") or 0),
        waiting_by_reason=float(parsed.get("waiting_by_reason") or 0),
        kv_cache_usage=None if usage is None else float(usage),
        prefix_queries=float(parsed.get("prefix_queries") or 0),
        prefix_hits=float(parsed.get("prefix_hits") or 0),
        queue_time_sum=float(parsed.get("queue_time_sum") or 0),
        queue_time_count=float(parsed.get("queue_time_count") or 0),
        ttft_sum=float(parsed.get("ttft_sum") or 0),
        ttft_count=float(parsed.get("ttft_count") or 0),
        itl_sum=float(parsed.get("itl_sum") or 0),
        itl_count=float(parsed.get("itl_count") or 0),
        max_model_len=MAX_MODEL_LEN,
        healthy=True,
        from_engine=True,
    )


def _snapshot_from_sample(sample: ReplicaSample, prefixes: dict[str, int], saturating: bool) -> Snapshot:
    usage = sample.kv_cache_usage
    kv_free = None if usage is None else max(0.0, 1.0 - usage)
    waiting_i = int(sample.waiting)
    running_i = int(sample.running)
    active = waiting_i + running_i
    age = max(0.0, time.time() - sample.scraped_at)
    return Snapshot(
        pod_id=sample.pod_id,
        age_s=age,
        healthy=sample.healthy,
        saturating=saturating or bool(kv_free is not None and kv_free < (1.0 - KV_SATURATION)),
        kv_free_ratio=kv_free,
        tokens_in_flight=active,
        uncached_prefill_tokens=None,
        active_requests=active,
        queue_depth=waiting_i,
        waiting=waiting_i,
        running=running_i,
        prefix_tokens=dict(prefixes) if prefixes else None,
        soak_weight=1.0,
    )
