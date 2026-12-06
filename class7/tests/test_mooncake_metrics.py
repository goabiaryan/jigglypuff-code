from __future__ import annotations

import json

from router.mooncake import STORE, Store, view

def test_mooncake_metrics_count_hops_and_tokens() -> None:
    store = Store()
    store.put({"req_id": "a", "src": "p0", "dst": "d0", "tokens": 16})
    store.put({"req_id": "b", "src": "p0", "dst": "d0", "tokens": 8})
    text = store.render_metrics()
    assert "mooncake_hops_total 2" in text
    assert "mooncake_blocks 2" in text
    assert "mooncake_hop_tokens_total 24" in text
    assert "mooncake_spills 0" in text


def test_page_view_prefers_the_live_store_over_the_file(monkeypatch, tmp_path) -> None:
    saved = tmp_path / "mooncake.json"
    saved.write_text(json.dumps({
        "hops": [{"req_id": "from-file", "src": "prefill-0", "dst": "decode-0"}],
        "spills": [{"n": 11, "device": "cpu", "src": "gpu-0", "dst": "cpu"}],
    }))
    monkeypatch.setenv("KV_MOONCAKE_FILE", str(saved))
    STORE.reset()
    empty = view()
    assert empty["source"] == "file"
    assert empty["spills"][0]["device"] == "cpu"
    STORE.put({"req_id": "live", "src": "prefill-0", "dst": "decode-0", "xfer": "shm", "moved_at": 1})
    STORE.put_spill({"req_id": "live:evict", "n": 1, "device": "cpu", "src": "gpu-0", "dst": "cpu"})
    seen = view()
    assert seen["source"] == "store"
    assert seen["hops"][0]["req_id"] == "live"
    assert seen["spills"][0]["n"] == 1
    assert seen["spills"][0]["dst"] == "cpu"
    assert "mooncake_spills 1" in STORE.render_metrics()
