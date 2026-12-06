from __future__ import annotations

import json
import os
import time
from typing import Protocol

from gateway.signals import (
    Fleet,
    ReplicaSample,
    effective_deadline,
)

FLEET = "class7:fleet"
ERRORS = "class7:logs:errors"
QUEUE = "class7:queue"
ARRIVALS = "class7:arrivals"
PREFIX = "class7:prefix:"
BUCKET = "class7:bucket:"
KV = "class7:kv"
SPILL = "class7:spill"
ERROR_CAP = 500
ARRIVAL_WINDOW_S = 60.0


class SignalStore(Protocol):
    def replace_fleet(self, samples: list[ReplicaSample]) -> None: ...
    def put_replica(self, sample: ReplicaSample) -> None: ...
    def retain(self, pod_ids: set[str]) -> None: ...
    def get_replica(self, pod_id: str) -> ReplicaSample | None: ...
    def fleet(self, now: float | None = None) -> Fleet: ...
    def remember_prefix(self, pod_id: str, prefix_hash: str, tokens: int) -> None: ...
    def prefix_map(self, pod_id: str) -> dict[str, int]: ...
    def try_take(self, tenant: str, n: int, capacity: int, refill_per_s: float, now: float) -> bool: ...
    def push_queue(self, item: dict) -> None: ...
    def queue_items(self) -> list[dict]: ...
    def drop_queue(self, request_id: str) -> None: ...
    def pop_next(self, now: float) -> dict | None: ...
    def note_arrival(self, now: float) -> float: ...
    def log_error(self, event: dict) -> None: ...
    def recent_errors(self, n: int = 50) -> list[dict]: ...
    def put_kv(self, hop: dict) -> None: ...
    def kv_values(self) -> list[dict]: ...
    def put_spill(self, row: dict) -> None: ...
    def spill_values(self) -> list[dict]: ...
    def reset(self) -> None: ...


class MemoryStore:
    def __init__(self) -> None:
        self._fleet: dict[str, ReplicaSample] = {}
        self._prefix: dict[str, dict[str, int]] = {}
        self._buckets: dict[str, tuple[float, float]] = {}
        self._queue: dict[str, dict] = {}
        self._arrivals: list[float] = []
        self._errors: list[dict] = []
        self._kv: dict[str, dict] = {}
        self._spill: dict[str, dict] = {}

    def replace_fleet(self, samples: list[ReplicaSample]) -> None:
        self._fleet = {sample.pod_id: sample for sample in samples}

    def put_replica(self, sample: ReplicaSample) -> None:
        self._fleet[sample.pod_id] = sample

    def retain(self, pod_ids: set[str]) -> None:
        self._fleet = {pod_id: sample for pod_id, sample in self._fleet.items() if pod_id in pod_ids}

    def get_replica(self, pod_id: str) -> ReplicaSample | None:
        return self._fleet.get(pod_id)

    def fleet(self, now: float | None = None) -> Fleet:
        return Fleet(replicas=list(self._fleet.values()), now=time.time() if now is None else now)

    def remember_prefix(self, pod_id: str, prefix_hash: str, tokens: int) -> None:
        if not prefix_hash:
            return
        held = self._prefix.setdefault(pod_id, {})
        held[prefix_hash] = max(int(tokens), held.get(prefix_hash, 0))

    def prefix_map(self, pod_id: str) -> dict[str, int]:
        return dict(self._prefix.get(pod_id, {}))

    def try_take(self, tenant: str, n: int, capacity: int, refill_per_s: float, now: float) -> bool:
        tokens, ts = self._buckets.get(tenant, (float(capacity), now))
        tokens = min(float(capacity), tokens + max(0.0, now - ts) * refill_per_s)
        if tokens < n:
            self._buckets[tenant] = (tokens, now)
            return False
        self._buckets[tenant] = (tokens - n, now)
        return True

    def push_queue(self, item: dict) -> None:
        self._queue[str(item["request_id"])] = dict(item)

    def queue_items(self) -> list[dict]:
        return [dict(item) for item in self._queue.values()]

    def drop_queue(self, request_id: str) -> None:
        self._queue.pop(str(request_id), None)

    def pop_next(self, now: float) -> dict | None:
        if not self._queue:
            return None
        nxt = min(
            self._queue.values(),
            key=lambda item: effective_deadline(float(item["deadline"]), now, float(item["enqueued_at"])),
        )
        self.drop_queue(str(nxt["request_id"]))
        return dict(nxt)

    def note_arrival(self, now: float) -> float:
        self._arrivals = [ts for ts in self._arrivals if now - ts <= ARRIVAL_WINDOW_S]
        self._arrivals.append(now)
        return len(self._arrivals) / ARRIVAL_WINDOW_S

    def log_error(self, event: dict) -> None:
        self._errors.insert(0, dict(event))
        del self._errors[ERROR_CAP:]

    def recent_errors(self, n: int = 50) -> list[dict]:
        return [dict(event) for event in self._errors[:n]]

    def put_kv(self, hop: dict) -> None:
        saved = _kv_record(hop)
        if saved is None:
            return
        key, record = saved
        self._kv[key] = record

    def kv_values(self) -> list[dict]:
        return [dict(hop) for hop in self._kv.values()]

    def put_spill(self, row: dict) -> None:
        saved = _kv_record(row)
        if saved is None:
            return
        key, record = saved
        self._spill[key] = record

    def spill_values(self) -> list[dict]:
        return [dict(row) for row in self._spill.values()]

    def reset(self) -> None:
        self.__init__()


class RedisStore:
    def __init__(self, url: str) -> None:
        import redis

        self.redis = redis.Redis.from_url(url, decode_responses=True)

    def ping(self) -> None:
        self.redis.ping()

    def replace_fleet(self, samples: list[ReplicaSample]) -> None:
        pipe = self.redis.pipeline()
        pipe.delete(FLEET)
        if samples:
            pipe.hset(FLEET, mapping={sample.pod_id: json.dumps(sample.to_dict()) for sample in samples})
        pipe.execute()

    def put_replica(self, sample: ReplicaSample) -> None:
        self.redis.hset(FLEET, sample.pod_id, json.dumps(sample.to_dict()))

    def retain(self, pod_ids: set[str]) -> None:
        current = set(self.redis.hkeys(FLEET))
        stale = [pod_id for pod_id in current if pod_id not in pod_ids]
        if stale:
            self.redis.hdel(FLEET, *stale)

    def get_replica(self, pod_id: str) -> ReplicaSample | None:
        raw = self.redis.hget(FLEET, pod_id)
        if not raw:
            return None
        return ReplicaSample.from_dict(json.loads(raw))

    def fleet(self, now: float | None = None) -> Fleet:
        raw = self.redis.hgetall(FLEET)
        samples = [ReplicaSample.from_dict(json.loads(value)) for value in raw.values()]
        return Fleet(replicas=samples, now=time.time() if now is None else now)

    def remember_prefix(self, pod_id: str, prefix_hash: str, tokens: int) -> None:
        if not prefix_hash:
            return
        key = PREFIX + pod_id
        current = int(self.redis.hget(key, prefix_hash) or 0)
        self.redis.hset(key, prefix_hash, max(int(tokens), current))

    def prefix_map(self, pod_id: str) -> dict[str, int]:
        raw = self.redis.hgetall(PREFIX + pod_id)
        return {prefix: int(tokens) for prefix, tokens in raw.items()}

    def try_take(self, tenant: str, n: int, capacity: int, refill_per_s: float, now: float) -> bool:
        key = BUCKET + tenant
        raw = self.redis.hgetall(key)
        tokens = float(raw.get("tokens", capacity))
        ts = float(raw.get("ts", now))
        tokens = min(float(capacity), tokens + max(0.0, now - ts) * refill_per_s)
        if tokens < n:
            self.redis.hset(key, mapping={"tokens": tokens, "ts": now})
            return False
        self.redis.hset(key, mapping={"tokens": tokens - n, "ts": now})
        return True

    def push_queue(self, item: dict) -> None:
        self.redis.hset(QUEUE, str(item["request_id"]), json.dumps(item))

    def queue_items(self) -> list[dict]:
        raw = self.redis.hgetall(QUEUE)
        return [json.loads(value) for value in raw.values()]

    def drop_queue(self, request_id: str) -> None:
        self.redis.hdel(QUEUE, str(request_id))

    def pop_next(self, now: float) -> dict | None:
        items = self.queue_items()
        if not items:
            return None
        nxt = min(
            items,
            key=lambda item: effective_deadline(float(item["deadline"]), now, float(item["enqueued_at"])),
        )
        self.drop_queue(str(nxt["request_id"]))
        return nxt

    def note_arrival(self, now: float) -> float:
        self.redis.lpush(ARRIVALS, str(now))
        self.redis.ltrim(ARRIVALS, 0, 999)
        stamps = [float(value) for value in self.redis.lrange(ARRIVALS, 0, -1)]
        live = [ts for ts in stamps if now - ts <= ARRIVAL_WINDOW_S]
        return len(live) / ARRIVAL_WINDOW_S

    def log_error(self, event: dict) -> None:
        self.redis.lpush(ERRORS, json.dumps(event, sort_keys=True))
        self.redis.ltrim(ERRORS, 0, ERROR_CAP - 1)

    def recent_errors(self, n: int = 50) -> list[dict]:
        raw = self.redis.lrange(ERRORS, 0, max(0, n - 1))
        return [json.loads(line) for line in raw]

    def put_kv(self, hop: dict) -> None:
        saved = _kv_record(hop)
        if saved is None:
            return
        key, record = saved
        self.redis.hset(KV, key, json.dumps(record, sort_keys=True))

    def kv_values(self) -> list[dict]:
        raw = self.redis.hgetall(KV)
        return [json.loads(value) for value in raw.values()]

    def put_spill(self, row: dict) -> None:
        saved = _kv_record(row)
        if saved is None:
            return
        key, record = saved
        self.redis.hset(SPILL, key, json.dumps(record, sort_keys=True))

    def spill_values(self) -> list[dict]:
        raw = self.redis.hgetall(SPILL)
        return [json.loads(value) for value in raw.values()]

    def reset(self) -> None:
        keys = [FLEET, ERRORS, QUEUE, ARRIVALS, KV, SPILL]
        prefix_keys = list(self.redis.scan_iter(PREFIX + "*"))
        bucket_keys = list(self.redis.scan_iter(BUCKET + "*"))
        self.redis.delete(*(keys + prefix_keys + bucket_keys))


def _kv_record(hop: dict) -> tuple[str, dict] | None:
    key = str(hop.get("req_id") or hop.get("src") or "")
    if not key:
        return None
    return key, json.loads(json.dumps(hop))


_STORE: SignalStore | None = None


def get_store() -> SignalStore:
    global _STORE
    if _STORE is not None:
        return _STORE
    url = os.environ.get("REDIS_URL", "").strip()
    if url:
        try:
            store = RedisStore(url)
            store.ping()
            _STORE = store
            return store
        except Exception:
            _STORE = MemoryStore()
            return _STORE
    _STORE = MemoryStore()
    return _STORE


def reset_store() -> None:
    global _STORE
    if _STORE is not None:
        try:
            _STORE.reset()
        except Exception:
            pass
    _STORE = None
