from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).with_name("mooncake.html")

class Store:
    def __init__(self) -> None:
        self.blocks: dict[str, dict] = {}
        self.hops: list[dict] = []
        self.spills: list[dict] = []

    def reset(self) -> None:
        self.blocks.clear()
        self.hops.clear()
        self.spills.clear()

    def put(self, hop: dict) -> None:
        self.hops.append(hop)
        key = hop.get("req_id") or hop.get("src")
        if key:
            self.blocks[str(key)] = hop

    def put_spill(self, row: dict) -> None:
        self.spills.append(row)

    def tokens(self) -> int:
        return sum(int(h.get("tokens") or 0) for h in self.hops)

    def _xfer_counts(self) -> tuple[int, int, int]:
        nvlink = rdma = cpu = 0
        for hop in self.hops:
            xfer = hop.get("xfer")
            if xfer == "shm":
                nvlink += 1
            elif xfer in {"gdr", "ucx"}:
                rdma += 1
            elif xfer == "cpu":
                cpu += 1
        return nvlink, rdma, cpu

    def render_metrics(self) -> str:
        nvlink, rdma, cpu = self._xfer_counts()
        return (
            "# TYPE mooncake_hops_total counter\n"
            f"mooncake_hops_total {len(self.hops)}\n"
            "# TYPE mooncake_blocks gauge\n"
            f"mooncake_blocks {len(self.blocks)}\n"
            "# TYPE mooncake_hop_tokens_total counter\n"
            f"mooncake_hop_tokens_total {self.tokens()}\n"
            "# TYPE mooncake_nixl_nvlink_total counter\n"
            f"mooncake_nixl_nvlink_total {nvlink}\n"
            "# TYPE mooncake_nixl_rdma_total counter\n"
            f"mooncake_nixl_rdma_total {rdma}\n"
            "# TYPE mooncake_nixl_cpu_total counter\n"
            f"mooncake_nixl_cpu_total {cpu}\n"
            "# TYPE mooncake_spills gauge\n"
            f"mooncake_spills {len(self.spills)}\n"
        )

STORE = Store()


def transfer_kv(hop: dict) -> dict:
    """Prefill pool hands the block to decode through NIXL, then the store remembers it."""
    from router.nixl import transfer

    moved = transfer(hop)
    recorded = dict(hop)
    recorded.update(moved)
    STORE.put(recorded)
    return recorded


def accept(hop: dict) -> dict:
    if hop.get("xfer"):
        STORE.put(hop)
        return hop
    return transfer_kv(hop)


def remember_spill(row: dict) -> dict:
    STORE.put_spill(row)
    return row


def _published() -> dict:
    override = os.environ.get("KV_MOONCAKE_FILE", "").strip()
    path = Path(override) if override else Path(__file__).resolve().parents[1] / "traces" / "mooncake.json"
    if not path.is_file():
        return {"hops": [], "spills": []}
    try:
        raw = json.loads(path.read_text())
    except json.JSONDecodeError:
        return {"hops": [], "spills": []}
    if not isinstance(raw, dict):
        return {"hops": [], "spills": []}
    hops = raw.get("hops") if isinstance(raw.get("hops"), list) else []
    spills = raw.get("spills") if isinstance(raw.get("spills"), list) else []
    return {
        "hops": [row for row in hops if isinstance(row, dict)],
        "spills": [row for row in spills if isinstance(row, dict)],
    }


def view() -> dict:
    hops = list(STORE.hops)
    spills = list(STORE.spills)
    source = "store"
    note = ""
    if not hops and not spills:
        saved = _published()
        hops = saved["hops"]
        spills = saved["spills"]
        if hops or spills:
            source = "file"
            note = "Showing traces/mooncake.json."
    spills = sorted(spills, key=lambda row: int(row.get("n") or 0))
    return {
        "ok": True,
        "hops": hops,
        "spills": spills,
        "blocks": len(STORE.blocks) or len(hops),
        "source": source,
        "note": note,
    }

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._json(200, {"ok": True, "backend": "mooncake", "hops": len(STORE.hops)})
            return
        if path in ("/", "/index.html"):
            body = PAGE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/snapshot":
            self._json(200, view())
            return
        if path == "/hops":
            seen = view()
            self._json(200, {"hops": seen["hops"], "spills": seen["spills"], "blocks": seen["blocks"]})
            return
        if path == "/metrics":
            body = STORE.render_metrics().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path not in ("/put", "/spill"):
            self.send_error(404)
            return
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n)
        hop = json.loads(raw or b"{}")
        if path == "/spill":
            remember_spill(hop)
            self._json(200, {"ok": True, "n": len(STORE.spills)})
            return
        accept(hop)
        self._json(200, {"ok": True, "n": len(STORE.hops)})

    def _json(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

def main(host: str = "0.0.0.0", port: int = 50051) -> None:
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"mooncake store on http://{host}:{port}  (GET / /hops /metrics)")
    server.serve_forever()

if __name__ == "__main__":
    main()
