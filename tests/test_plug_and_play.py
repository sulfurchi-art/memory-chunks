"""Tests for the plug-and-play outer layer: `MemoryChunks`, `OpenAICompatProvider`, and `mcp_server`."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from memory_chunks import MemoryChunks, OpenAICompatProvider, clear_index_caches
from memory_chunks.mcp_server import dispatch_rpc


def test_memory_chunks_facade_offline_and_recall(tmp_path: Path) -> None:
    clear_index_caches()
    room = "chat:group:demo_9001"
    t0 = 1764000000.0
    calls: list[tuple[str, str | None]] = []

    async def fake_llm(sys_p: str, user_p: str, *, tier_hint: str | None = None) -> str:
        calls.append((user_p, tier_hint))
        return json.dumps(
            {
                "decision": "answer",
                "found": True,
                "answer": "Alice switched to RTX 4080 Super.",
                "evidence": [{"ref": f"m:{m_gpu}", "quote": "RTX 4080 Super"}],
            },
            ensure_ascii=False,
        )

    with MemoryChunks(tmp_path / "demo.sqlite3", llm_call=fake_llm, mempack=True, disk_cache=True) as mem:
        mem.link_identity("10001", display_name="Alice", aliases=["AliOld"])
        m_gpu = mem.ingest(room, uid="10001", name="Alice", text="Upgraded GPU to RTX 4080 Super", created_at=t0)
        m_img = mem.ingest(room, uid="10002", name="Bob", text="[Image]", msg_type="image", created_at=t0 + 20)
        assert mem.backfill_media_summary(room, "Bench chart showing 144fps at 4K", msg_id=m_img) is True

        # Offline search finds backfilled image summary & cross-alias GPU message
        assert any(h["id"] == m_img for h in mem.search(room, "144fps"))
        packed = mem.pack_context(room, "What GPU does AliOld use?", use_mempack=True)
        assert "RTX 4080 Super" in packed["context"] and packed["mempack"] is True

        # Live recall through MemoryChunks facade (with Smart Gate tier_hint propagation)
        res = mem.recall_sync(room, "What GPU does AliOld use?", asker_uid="10002", asker_name="Bob")
        assert res["found"] is True and "RTX 4080 Super" in res["text"]
        assert len(calls) == 1 and calls[0][1] in ("fast", "high")
        assert mem.stats()["backend"] == "dual_attention"


def test_openai_compat_provider_endpoint_and_usage(monkeypatch: Any) -> None:
    p1 = OpenAICompatProvider(api_key="dummy-test-key", base_url="https://api.example.com", model="test-model")
    assert p1.endpoint == "https://api.example.com/v1/chat/completions"

    p2 = OpenAICompatProvider(api_key="dummy-test-key", base_url="https://api.example.com/v1", model="test-model")
    assert p2.endpoint == "https://api.example.com/v1/chat/completions"

    captured: list[dict[str, Any]] = []

    def fake_post(payload: dict[str, Any]) -> dict[str, Any]:
        captured.append(payload)
        return {
            "choices": [{"message": {"content": '{"decision":"answer","found":false,"answer":"none","evidence":[]}'}}],
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 60,
                "total_tokens": 1260,
                "prompt_cache_hit_tokens": 800,
                "completion_tokens_details": {"reasoning_tokens": 15},
            },
        }

    monkeypatch.setattr(p2, "_post_json", fake_post)
    out = asyncio.run(p2("sys", "usr", tier_hint="fast"))
    assert '"found":false' in out
    assert captured[0]["reasoning_effort"] == "none"
    assert p2.usage.calls == 1 and p2.usage.cache_hit_tokens == 800 and p2.usage.reasoning_tokens == 15


def test_mcp_server_stdio_dispatch(tmp_path: Path) -> None:
    clear_index_caches()
    with MemoryChunks(tmp_path / "mcp.sqlite3", mempack=True) as mem:
        init_resp = dispatch_rpc(mem, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init_resp is not None and init_resp["result"]["serverInfo"]["name"] == "memory-chunks"

        list_resp = dispatch_rpc(mem, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        names = {t["name"] for t in list_resp["result"]["tools"]}
        assert {"ingest_message", "search_memory", "recall_memory", "backfill_media_summary"}.issubset(names)

        ing = dispatch_rpc(
            mem,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "ingest_message",
                    "arguments": {
                        "chat_id": "chat:group:mcp_1",
                        "uid": "10001",
                        "name": "Alice",
                        "text": "Our MCU is nRF52840",
                    },
                },
            },
        )
        ing_data = json.loads(ing["result"]["content"][0]["text"])
        assert ing_data["ok"] is True and isinstance(ing_data["msg_id"], int)

        srch = dispatch_rpc(
            mem,
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "search_memory",
                    "arguments": {"chat_id": "chat:group:mcp_1", "query": "What MCU?", "use_mempack": True},
                },
            },
        )
        srch_data = json.loads(srch["result"]["content"][0]["text"])
        assert "nRF52840" in srch_data["context"]
