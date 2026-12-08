"""Adversarial security, concurrency, deserialization, and cross-platform reliability tests."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path
from typing import Any
from urllib.error import HTTPError

import pytest

from memory_chunks import MemoryChunks, OpenAICompatProvider, clear_index_caches
from memory_chunks.index import _DISK_CACHE_MEM, _sidecar_path
from memory_chunks.mcp_server import dispatch_rpc


def test_provider_blocks_ssrf_schemes_and_redacts_key() -> None:
    for bad in ("file:///etc/passwd", "ftp://example.com/v1", "gopher://127.0.0.1:6379/", "not-a-url"):
        with pytest.raises(ValueError, match="http://"):
            OpenAICompatProvider(api_key="top-secret-token", base_url=bad, model="m")

    p = OpenAICompatProvider(api_key="top-secret-token", base_url="https://api.example.com", model="m")
    assert "top-secret-token" not in repr(p)
    assert "***" in repr(p)


def test_provider_retries_transient_http_errors(monkeypatch: Any) -> None:
    p = OpenAICompatProvider(api_key="dummy", base_url="https://api.example.com/v1", model="m", max_retries=2)
    attempts = [0]

    def flaky_post(payload: dict[str, Any]) -> dict[str, Any]:
        attempts[0] += 1
        if attempts[0] < 2:
            raise HTTPError(p.endpoint, 503, "Service Unavailable", {}, None)  # type: ignore[arg-type]
        return {"choices": [{"message": {"content": '{"decision":"answer","found":false,"answer":"ok","evidence":[]}'}}], "usage": {}}

    monkeypatch.setattr(p, "_post_json", flaky_post)
    monkeypatch.setattr("memory_chunks.providers.time.sleep", lambda _: None)
    out = asyncio.run(p("sys", "usr"))
    assert '"ok"' in out and attempts[0] == 2


def test_l0_same_length_media_summary_update_invalidates_cache(tmp_path: Path) -> None:
    clear_index_caches()
    _DISK_CACHE_MEM.clear()
    db = tmp_path / "msum_l0.sqlite3"
    room = "chat:group:msum_l0"
    t0 = 1764000000.0

    with MemoryChunks(db, disk_cache=True) as mem:
        mem.backend.store.update_settings(room, {"block_tokens": 200})
        m_img = mem.ingest(room, uid="1001", name="Alice", text="[Image]", msg_type="image", media_summary="RTX 4080", created_at=t0)
        for i in range(15):
            mem.ingest(room, uid="1002", name="Bob", text=f"padding message number {i} to force zone rotation " * 3, created_at=t0 + i + 1)
        assert any(h["id"] == m_img for h in mem.search(room, "4080"))

        # Same-length update ("RTX 4080" -> "RTX 4090", both 8 chars) MUST invalidate L0 solid cache!
        assert mem.backfill_media_summary(room, "RTX 4090", msg_id=m_img) is True
        clear_index_caches()
        _DISK_CACHE_MEM.clear()
        assert any(h["id"] == m_img for h in mem.search(room, "4090"))


def test_l0_rejects_corrupted_tampered_and_bomb_sidecars(tmp_path: Path) -> None:
    clear_index_caches()
    _DISK_CACHE_MEM.clear()
    db = tmp_path / "l0_sec.sqlite3"
    room = "chat:group:l0_sec"
    t0 = 1764000000.0

    with MemoryChunks(db, disk_cache=True) as mem:
        mem.backend.store.update_settings(room, {"block_tokens": 180})
        m_key = mem.ingest(room, uid="1001", name="Alice", text="Target device is STM32H743", created_at=t0)
        for i in range(14):
            mem.ingest(room, uid="1002", name="Bob", text=f"zone filler line {i} " * 5, created_at=t0 + i + 1)
        assert any(h["id"] == m_key for h in mem.search(room, "STM32H743"))

    sp = _sidecar_path(str(db.resolve()))
    assert sp is not None and sp.is_file()

    # 1. Bit-flipped HMAC-SHA256 / payload must be rejected before JSON decode and rebuilt cleanly
    orig = bytearray(sp.read_bytes())
    orig[-1] ^= 0xFF
    sp.write_bytes(bytes(orig))
    clear_index_caches(); _DISK_CACHE_MEM.clear()
    with MemoryChunks(db, disk_cache=True) as mem:
        assert any(h["id"] == m_key for h in mem.search(room, "STM32H743"))

    # 2. Decompression bomb (small zlib expanding >128MB) must be rejected fast without OOM
    bomb = b"MC4HL" + (b"\x00" * 32) + zlib.compress(b"\x00" * (140 * 1024 * 1024), level=9)
    sp.write_bytes(bomb)
    clear_index_caches(); _DISK_CACHE_MEM.clear()
    t_b0 = time.perf_counter()
    with MemoryChunks(db, disk_cache=True) as mem:
        assert any(h["id"] == m_key for h in mem.search(room, "STM32H743"))
    assert (time.perf_counter() - t_b0) < 2.0


def test_recall_sync_fails_fast_inside_running_event_loop(tmp_path: Path) -> None:
    clear_index_caches()

    async def inner() -> dict[str, Any]:
        with MemoryChunks(tmp_path / "loop.sqlite3") as mem:
            m = mem.ingest("chat:group:lp", uid="1001", name="Alice", text="My keyboard is Wooting 60HE")

            async def ok_llm(sp: str, up: str, **kw: Any) -> str:
                return json.dumps({
                    "decision": "answer", "found": True,
                    "answer": "Wooting 60HE",
                    "evidence": [{"ref": f"m:{m}", "quote": "Wooting 60HE"}],
                })

            with pytest.raises(RuntimeError, match="await mem.recall"):
                mem.recall_sync("chat:group:lp", "keyboard", llm_call=ok_llm)
            return await mem.recall("chat:group:lp", "keyboard", llm_call=ok_llm)

    res = asyncio.run(inner())
    assert res["found"] is True and "Wooting 60HE" in res["text"]


def test_reader_handles_malformed_llm_types_and_bad_ints(tmp_path: Path) -> None:
    clear_index_caches()
    room = "chat:group:fuzz"
    with MemoryChunks(tmp_path / "fuzz.sqlite3") as mem:
        mem.ingest(room, uid="1001", name="Alice", text="GPU is RTX 4080 Super")
        for i in range(45):
            mem.ingest(room, uid="1002", name="Bob", text=f"filler conversation message number {i} chatting about books")

        bad_payloads = [
            "",
            "plain text not json",
            '{"decision": "more", "requests": [{"kind": "timeline", "date": "2025-11-01", "offset": "ten"}]}',
            '{"decision": "more", "requests": [{"kind": "neighbor", "ref": "m:1", "radius": "wide"}]}',
            '{"decision": "more", "requests": [{"kind": "keyword", "queries": ["GPU"], "offset": "20条"}]}',
            '{"decision": "answer", "found": true, "answer": "hi", "evidence": "not-a-list"}',
        ]
        for bp in bad_payloads:
            async def bad_llm(sp: str, up: str, _bp: str = bp, **kw: Any) -> str:
                return _bp

            res = mem.recall_sync(room, "GPU", llm_call=bad_llm)
            assert res["ok"] is True


def test_negative_and_nan_timestamps_safe_on_windows(tmp_path: Path) -> None:
    clear_index_caches()
    room = "chat:group:ts_edge"
    with MemoryChunks(tmp_path / "ts.sqlite3") as mem:
        m1 = mem.ingest(room, uid="1001", name="Alice", text="Negative timestamp test", created_at=-9999.0)
        m2 = mem.ingest(room, uid="1001", name="Alice", text="NaN timestamp test", created_at=float("nan"))
        assert m1 > 0 and m2 > 0
        pk = mem.pack_context(room, "timestamp test")
        assert "Negative timestamp test" in pk["context"] and "NaN timestamp test" in pk["context"]


def test_concurrent_multithread_ingest_and_async_recall_no_race(tmp_path: Path) -> None:
    clear_index_caches()
    room = "chat:group:conc"
    errs: list[Exception] = []
    with MemoryChunks(tmp_path / "conc.sqlite3") as mem:
        def worker(tid: int) -> None:
            try:
                for i in range(12):
                    mem.ingest(room, uid=str(1000 + tid), name=f"U{tid}", text=f"thread {tid} item {i} sensor alpha")
                    if i % 4 == 0:
                        mem.search(room, f"thread {tid}")
            except Exception as exc:
                errs.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
        for t in threads: t.start()
        for t in threads: t.join()
        assert not errs

        # Concurrent recalls with different fast_first overrides must not mutate shared mcfg
        async def noop_llm(sp: str, up: str, **kw: Any) -> str:
            return json.dumps({"decision": "answer", "found": False, "answer": "none", "evidence": []})

        async def run_both() -> None:
            r1, r2 = await asyncio.gather(
                mem.recall(room, "sensor", llm_call=noop_llm, fast_first=True),
                mem.recall(room, "sensor", llm_call=noop_llm, fast_first=False),
            )
            assert r1["ok"] and r2["ok"]

        asyncio.run(run_both())
        assert mem.backend.service.mcfg.fast_first is True


def test_mcp_subprocess_utf8_under_cp1252_and_validation(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "cp1252"
    proc = subprocess.Popen(
        [sys.executable, "-m", "memory_chunks.mcp_server", "--db", str(tmp_path / "mcp_sub.sqlite3")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env=env,
    )
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "ingest_message", "arguments": {"chat_id": "chat:group:1", "uid": "1001", "name": "林晓", "text": "中文与表情测试🚀"}},
        },
        {
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "search_memory", "arguments": {"chat_id": "chat:group:1", "query": "中文"}},
        },
        {
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "ingest_message", "arguments": {"chat_id": "chat:group:1"}},
        },
    ]
    raw_in = ("\n".join(json.dumps(r, ensure_ascii=False) for r in reqs) + "\n").encode("utf-8")
    out_b, err_b = proc.communicate(raw_in, timeout=15)
    assert proc.returncode == 0, f"stderr={err_b.decode('utf-8', 'replace')}"
    lines = [json.loads(ln) for ln in out_b.decode("utf-8").splitlines() if ln.strip()]
    assert len(lines) == 4  # notifications/* produces no response
    assert "中文与表情测试🚀" in lines[2]["result"]["content"][0]["text"]
    assert lines[3]["result"]["isError"] is True
