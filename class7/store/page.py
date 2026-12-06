"""One-page view of the Class 7 Redis keys. python -m store.page"""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from store.cache import ERRORS, FLEET, PREFIX, QUEUE

INDEX = Path(__file__).with_name("index.html")
HOST = os.environ.get("REDIS_PAGE_HOST", "127.0.0.1")
PORT = int(os.environ.get("REDIS_PAGE_PORT", "6390"))


def _load(raw: str):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def snapshot(url: str) -> dict:
    import redis

    client = redis.Redis.from_url(url, decode_responses=True)
    try:
        client.ping()
        fleet = []
        for pod_id, raw in client.hgetall(FLEET).items():
            sample = _load(raw)
            if isinstance(sample, dict):
                sample.setdefault("pod_id", pod_id)
                fleet.append(sample)
            else:
                fleet.append({"pod_id": pod_id})
        fleet.sort(key=lambda row: row.get("pod_id", ""))
        errors = []
        for raw in client.lrange(ERRORS, 0, 19):
            event = _load(raw)
            errors.append(event if isinstance(event, dict) else {"reason": event})
        queue = []
        for raw in client.hvals(QUEUE):
            item = _load(raw)
            queue.append(item if isinstance(item, dict) else {"request_id": item})
        prefix = []
        for key in client.scan_iter(PREFIX + "*"):
            pod = key.removeprefix(PREFIX)
            for prefix_hash, tokens in client.hgetall(key).items():
                prefix.append({"pod": pod, "prefix": prefix_hash, "tokens": tokens})
        return {
            "ok": True,
            "redis_url": url,
            "fleet": fleet,
            "errors": errors,
            "queue": queue,
            "prefix": prefix,
        }
    except Exception as exc:
        return {
            "ok": False,
            "redis_url": url,
            "error": str(exc),
            "fleet": [],
            "errors": [],
            "queue": [],
            "prefix": [],
        }
    finally:
        client.close()


def serve(url: str | None = None) -> None:
    redis_url = url or os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/0")
    page = INDEX.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
                return
            if path == "/snapshot":
                body = json.dumps(snapshot(redis_url)).encode("utf-8")
                self._send(200, body, "application/json")
                return
            self._send(404, b"not found", "text/plain")

    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"redis page on http://{HOST}:{PORT}")
    httpd.serve_forever()


if __name__ == "__main__":
    serve()
