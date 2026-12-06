from __future__ import annotations

import time
import urllib.error

from gateway.queue import enqueue
from gateway.metrics import METRICS
from gateway.signals import (
    QUEUE_BUDGET_S,
    QUEUE_FLOOR,
    ReplicaSample,
    estimate_total,
    queue_bound,
    shed_status,
    should_shed,
)
from router.router import Router
from gateway.types import Request, Response, Shed, SliceOOM, Snapshot
from store.cache import get_store

class Gateway:

    def __init__(self, router: Router, tokens_per_min: int = 10_000) -> None:
        self.router = router
        self.tokens_per_min = tokens_per_min

    def refresh_metrics(self) -> None:
        METRICS.refresh_from_router(self.router)

    def handle(self, req: Request) -> Response:
        t0 = time.perf_counter()
        now = time.time()
        METRICS.inc_requests()
        if self._over_cap(req, now):
            return self._refused(req, "tenant_tokens", t0, now, "tenant tokens/min cap")

        fleet = self._publish_fleet(now)
        estimate = estimate_total(fleet, req.prompt_tokens, req.max_new_tokens) if fleet.replicas else None
        if fleet.replicas:
            reason = should_shed(fleet, req.prompt_tokens + req.max_new_tokens)
            if reason is None and estimate is not None and estimate > req.timeout_s:
                reason = "deadline_unmeetable"
            if reason:
                return self._refused(req, reason, t0, now, reason, estimate)
        queued = self._queue_gate(req, now)
        if queued:
            return self._refused(req, queued, t0, now, queued, estimate)

        result = self.router.place(req)
        if isinstance(result, Shed):
            self._drop_queue(req.id)
            METRICS.inc_shed(result.reason, result.status)
            self._log(req, result.reason, result.status, now, result.retry_after_s)
            self.refresh_metrics()
            METRICS.observe_duration("gateway", time.perf_counter() - t0)
            return result.to_response()
        try:
            hop, completion = enqueue(result, req)
        except SliceOOM:
            self._drop_queue(req.id)
            self._log(req, "slice_oom", 503, now, None)
            METRICS.observe_duration("gateway", time.perf_counter() - t0)
            return Response(
                status=503,
                error="slice_oom",
                body={"error": {"type": "slice_oom", "message": "gpumem slice exceeded"}},
            )
        except (OSError, TimeoutError, urllib.error.URLError):
            self._drop_queue(req.id)
            METRICS.inc_shed("no_eligible_pod", 503)
            self._log(req, "no_eligible_pod", 503, now, 1)
            METRICS.observe_duration("gateway", time.perf_counter() - t0)
            return Shed(
                status=503,
                error="server_is_overloaded",
                reason="no_eligible_pod",
                message="worker unreachable",
            ).to_response()
        self._drop_queue(req.id)
        self._remember(result, req)
        if req.evict_after and hop:
            bus = getattr(result.prefill, "bus", None) or getattr(result.decode, "bus", None)
            if bus is not None and hasattr(bus, "evict"):
                bus.evict(hop.get("src") or result.prefill.id, req.prefix_hash)
                bus.evict(hop.get("dst") or result.decode.id, req.prefix_hash)
        METRICS.inc_completed()
        METRICS.inc_place(req.capability or "text")
        self.refresh_metrics()
        METRICS.observe_duration("gateway", time.perf_counter() - t0)
        body: dict = {"id": req.id}
        if hop:
            body["kv_hop"] = hop
        if isinstance(completion, dict):
            for key in ("choices", "model", "usage"):
                if key in completion:
                    body[key] = completion[key]
            if completion.get("id"):
                body["completion_id"] = completion["id"]
        return Response(status=200, handoff=result, body=body)

    def _over_cap(self, req: Request, now: float) -> bool:
        cost = int(req.prompt_tokens) + int(req.max_new_tokens)
        refill = self.tokens_per_min / 60.0
        return not get_store().try_take(req.tenant, cost, self.tokens_per_min, refill, now)

    def _publish_fleet(self, now: float):
        store = get_store()
        seen: set[str] = set()
        for worker in [*self.router.prefill, *self.router.decode]:
            if worker.id in seen:
                continue
            seen.add(worker.id)
            snap = worker.snapshot()
            current = store.get_replica(worker.id)
            if current is not None and current.from_engine:
                continue
            store.put_replica(_sample_from_snapshot(snap, now))
        store.retain(seen)
        return store.fleet(now)

    def _queue_gate(self, req: Request, now: float) -> str | None:
        store = get_store()
        for item in store.queue_items():
            if float(item["deadline"]) <= now:
                store.drop_queue(str(item["request_id"]))
                self._log(req, "deadline_unmeetable", 429, now, None, float(item.get("estimate_s") or 0))
        rate = store.note_arrival(now)
        if store.queue_items() and len(store.queue_items()) + 1 > queue_bound(rate, QUEUE_BUDGET_S, QUEUE_FLOOR):
            return "queue_depth"
        store.push_queue(
            {
                "request_id": req.id,
                "tenant": req.tenant,
                "deadline": now + req.timeout_s,
                "enqueued_at": now,
                "n_in": req.prompt_tokens,
                "n_out": req.max_new_tokens,
                "prefix_hash": req.prefix_hash,
            }
        )
        return None

    def _drop_queue(self, request_id: str) -> None:
        get_store().drop_queue(request_id)

    def _remember(self, result, req: Request) -> None:
        if not req.prefix_hash:
            return
        store = get_store()
        for worker in (result.prefill, result.decode):
            store.remember_prefix(worker.id, req.prefix_hash, req.prompt_tokens)

    def _refused(
        self,
        req: Request,
        reason: str,
        t0: float,
        now: float,
        message: str,
        estimate: float | None = None,
    ) -> Response:
        status, retry, error = shed_status(reason)
        METRICS.inc_shed(reason, status)
        self._log(req, reason, status, now, retry, estimate)
        METRICS.observe_duration("gateway", time.perf_counter() - t0)
        body: dict = {"error": {"type": error, "message": message}}
        if estimate is not None:
            body["error"]["estimate_s"] = round(estimate, 4)
        headers: dict[str, str] = {}
        if retry is not None:
            headers["Retry-After"] = str(int(retry))
        return Response(status=status, error=error, reason=reason, headers=headers, body=body)

    def _log(
        self,
        req: Request,
        reason: str,
        status: int,
        now: float,
        retry: float | None,
        estimate: float | None = None,
    ) -> None:
        event = {
            "ts": now,
            "status": int(status),
            "reason": reason,
            "tenant": req.tenant,
            "request_id": req.id,
            "retry_after": retry,
        }
        if estimate is not None:
            event["estimate_s"] = round(float(estimate), 4)
        get_store().log_error(event)


def _sample_from_snapshot(snap: Snapshot, now: float) -> ReplicaSample:
    age = max(0.0, float(snap.age_s))
    usage = None if snap.kv_free_ratio is None else max(0.0, 1.0 - float(snap.kv_free_ratio))
    return ReplicaSample(
        pod_id=snap.pod_id,
        scraped_at=now - age,
        running=float(snap.running or 0),
        waiting=float(snap.waiting or 0),
        kv_cache_usage=usage,
        healthy=bool(snap.healthy) and age <= 5.0,
    )
