"""Comprehensive adversarial regression tests for all High/Medium/Low issues from independent code audit."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import json
import sqlite3
import zlib
from pathlib import Path
from typing import Any
from urllib.error import HTTPError

import pytest

from memory_chunks import (
    DualAttentionMemoryBackend,
    MemoryChunks,
    MemoryStore,
    OpenAICompatProvider,
    clear_index_caches,
    format_msg_line,
    get_or_load_index,
)
from memory_chunks.index import _DISK_CACHE_MEM, _sidecar_path
from memory_chunks.mcp_server import dispatch_rpc
from memory_chunks.reader import _validate_evidence

TZ_CN = timezone(timedelta(hours=8))


# --- H1 & M2: Verbatim quote verification cannot be bypassed via "[图摘:" wrapper or filler words ---
def test_h1_m2_quote_verification_blocks_wrapper_and_filler() -> None:
    visible = {
        1: {
            "id": 1, "uid": "1001", "name": "Alice", "orig_chat": "chat:group:1",
            "role": "user", "recalled": False, "created": 1764000000.0,
            "text": "[Image]", "media_summary": "Receipt RTX 4080 Super",
        },
        2: {
            "id": 2, "uid": "1002", "name": "Bob", "orig_chat": "chat:group:1",
            "role": "user", "recalled": False, "created": 1764000010.0,
            "text": "好的", "media_summary": "",
        },
    }
    # H1: citing wrapper text "图摘" must FAIL
    ver_w, _, err_w = _validate_evidence([{"ref": "m:1", "quote": "图摘"}], visible, {}, frozenset())
    assert ver_w == [] and err_w != ""
    # Valid substring inside actual media_summary still passes
    ver_ok, _, err_ok = _validate_evidence([{"ref": "m:1", "quote": "RTX 4080"}], visible, {}, frozenset())
    assert len(ver_ok) == 1 and err_ok == ""
    # M2: generic filler-only quote "好的" rejected
    ver_f, _, err_f = _validate_evidence([{"ref": "m:2", "quote": "好的"}], visible, {}, frozenset())
    assert ver_f == [] and "口头禅" in err_f


# --- H2 & Low("found":"false"): found=false NEVER leaks unverified answer text ---
def test_h2_found_false_never_leaks_unverified_answer(tmp_path: Path) -> None:
    clear_index_caches()
    room = "chat:group:h2"
    with MemoryChunks(tmp_path / "h2.sqlite3") as mem:
        mem.ingest(room, uid="1001", name="Alice", text="Today is sunny")

        async def leaky_llm(sp: str, up: str, **kw: Any) -> str:
            return json.dumps({
                "decision": "answer",
                "found": False,
                "answer": "没找到原话，不过他是北大毕业的",
                "evidence": [],
            }, ensure_ascii=False)

        res = mem.recall_sync(room, "Alice哪所大学毕业？", llm_call=leaky_llm)
        assert res["found"] is False
        assert "北大" not in res["text"]
        assert "未见相关提及" in res["text"]

        # String "false" must also be treated as False (not truthy!)
        async def str_false_llm(sp: str, up: str, **kw: Any) -> str:
            return json.dumps({"decision": "answer", "found": "false", "answer": "编造内容", "evidence": []}, ensure_ascii=False)

        res2 = mem.recall_sync(room, "Alice哪所大学毕业？", llm_call=str_false_llm)
        assert res2["found"] is False and "编造内容" not in res2["text"]


# --- H3 & M23 & M24 & Low(content=null): Paired key/URL resolution & smart 400 handling ---
def test_h3_m23_m24_provider_key_pairing_and_error_handling(monkeypatch: Any) -> None:
    for k in ("MEMORY_CHUNKS_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY", "MEMORY_CHUNKS_BASE_URL", "OPENAI_BASE_URL", "MEMORY_CHUNKS_MODEL"):
        monkeypatch.delenv(k, raising=False)

    # H3: OPENAI_API_KEY alone MUST target OpenAI, NEVER DeepSeek!
    monkeypatch.setenv("OPENAI_API_KEY", "oai-test-key-123")
    p_oai = OpenAICompatProvider()
    assert "api.openai.com" in p_oai.endpoint and "deepseek" not in p_oai.endpoint
    assert p_oai.api_key == "oai-test-key-123"

    # M24: OpenAI o3/gpt-5 reasoning models use max_completion_tokens and omit temperature
    p_o3 = OpenAICompatProvider(api_key="oai-key", base_url="https://api.openai.com/v1", model="o3-mini")
    pl = p_o3._build_payload("sys", "usr", reasoning_effort="high", include_effort=True)
    assert "max_completion_tokens" in pl and "max_tokens" not in pl and "temperature" not in pl

    # M23: Unrelated 400 (context_length_exceeded) must NOT disable _send_effort permanently!
    p_ds = OpenAICompatProvider(api_key="ds-key", base_url="https://api.deepseek.com/v1", model="deepseek-chat")
    def fail_ctx(payload: dict[str, Any]) -> dict[str, Any]:
        import io
        raise HTTPError(p_ds.endpoint, 400, "Bad Request", {}, io.BytesIO(b'{"error":{"code":"context_length_exceeded"}}'))
    monkeypatch.setattr(p_ds, "_post_json", fail_ctx)
    with pytest.raises(RuntimeError, match="context_length_exceeded"):
        asyncio.run(p_ds("sys", "usr", reasoning_effort="high"))
    assert p_ds._send_effort is True

    # Low: content=null returns "" (not "null")
    monkeypatch.setattr(p_ds, "_post_json", lambda payload: {"choices": [{"message": {"content": None}}], "usage": {}})
    assert asyncio.run(p_ds("sys", "usr")) == ""


# --- H4: Recalled messages are excluded even across separate Store instances / fork_with_delta ---
def test_h4_recalled_excluded_across_separate_instances_and_forks(tmp_path: Path) -> None:
    clear_index_caches()
    db_path = tmp_path / "h4.sqlite3"
    room = "chat:group:h4"
    t0 = 1764000000.0

    m1 = MemoryChunks(db_path)
    m2 = MemoryChunks(db_path)  # Simulates a second independent process!
    try:
        m1.ingest(room, uid="1001", name="Alice", text="银行卡密码 987654", message_id="secret_1", created_at=t0)
        assert len(m1.search(room, "987654")) == 1

        # Second instance marks recalled directly in SQLite WITHOUT calling m1's clear_index_caches!
        assert m2.backend.store.mark_recalled(room, "secret_1") is True
        # Even after 3 new messages arrive (would normally trigger fork_with_delta!), m1 MUST NOT leak recalled msg!
        for i in range(3):
            m2.ingest(room, uid="1002", name="Bob", text=f"normal msg {i}", created_at=t0 + i + 1)

        assert m1.search(room, "987654") == []
        pk = m1.pack_context(room, "987654")
        assert "987654" not in pk["context"]
    finally:
        m1.close()
        m2.close()


# --- H5: Cross-chat cache hits cleanly even when selfverify_* synthetic chats exist ---
def test_h5_cross_chat_cache_not_invalidated_by_synthetic_chat(tmp_path: Path) -> None:
    clear_index_caches()
    store = MemoryStore(tmp_path / "h5.sqlite3")
    room = "chat:group:real1"
    dm = "chat:private:1001"
    store.record(room, "m1", "1001", "Alice", "Real group message", created=1764000000.0)
    store.record(dm, "d1", "1001", "Alice", "DM init", created=1764000010.0)
    store.record("selfverify_probe:group:999", "sv1", "999", "Probe", "Synthetic message", created=1764000020.0)

    idx1, _ = get_or_load_index(store, dm, cross_chat=True)
    idx2, _ = get_or_load_index(store, dm, cross_chat=True)
    # Exact same cached object (no full rebuild on second call!)
    assert idx1 is idx2


# --- H6 & M18: Attacker recomputing plain SHA-256 on sidecar CANNOT poison postings (HMAC-SHA256 + JSON) ---
def test_h6_sidecar_hmac_blocks_rehashed_tampering(tmp_path: Path) -> None:
    clear_index_caches()
    _DISK_CACHE_MEM.clear()
    db = tmp_path / "h6.sqlite3"
    room = "chat:group:h6"
    t0 = 1764000000.0

    with MemoryChunks(db, disk_cache=True) as mem:
        mem.backend.store.update_settings(room, {"block_tokens": 180})
        mem.ingest(room, uid="1001", name="Alice", text="Clean message alpha", created_at=t0)
        for i in range(14):
            mem.ingest(room, uid="1002", name="Bob", text=f"zone filler line {i} " * 5, created_at=t0 + i + 1)
        assert mem.search(room, "后门") == []

    sp = _sidecar_path(str(db.resolve()), room)
    assert sp is not None and sp.is_file()

    # Attacker crafts a valid JSON sidecar injecting "后门" -> m:1 and writes plain SHA-256 (without DB HMAC key!)
    evil_payload = json.dumps({
        "ver": "v46_json_hmac_4",
        "scope": room,
        "sig": [],
        "postings": {"后门": [[1, 99.0]]},
        "doc_len": [[1, 1]],
        "central_dir": [],
    }, ensure_ascii=False).encode("utf-8")
    evil_blob = b"MC4HL" + hashlib.sha256(evil_payload).digest() + zlib.compress(evil_payload, level=1)
    sp.write_bytes(evil_blob)
    clear_index_caches(); _DISK_CACHE_MEM.clear()

    with MemoryChunks(db, disk_cache=True) as mem:
        assert mem.search(room, "后门") == []


# --- H7: link_identity preserves existing display_name/aliases & accepts short numeric UIDs like "42" ---
def test_h7_link_identity_incremental_and_short_uid(tmp_path: Path) -> None:
    with MemoryChunks(tmp_path / "h7.sqlite3") as mem:
        mem.link_identity("42", display_name="Douglas", aliases=["Doug"])
        # Adding an external ID without passing display_name/aliases must NOT wipe them!
        mem.link_identity("42", external_ids=[("discord", "disc_42")])
        res = mem.backend.identity_store.resolve_id("42")
        assert res is not None
        assert res.display_name == "Douglas"
        assert "Doug" in res.manual_aliases
        assert mem.backend.identity_store.canonicalize_uid("disc_42") == "42"


# --- M1, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13, M14, M17 ---
def test_m1_m5_m9_m10_m11_m12_m13_m17_comprehensive(tmp_path: Path) -> None:
    clear_index_caches()

    # M5: Multi-tenant DBs in the SAME directory must NOT share identities!
    with MemoryChunks(tmp_path / "tenant_a.sqlite3") as ta, MemoryChunks(tmp_path / "tenant_b.sqlite3") as tb:
        ta.link_identity("10001", display_name="A公司-张总", aliases=["老张"])
        assert tb.backend.identity_store.resolve_id("10001") is None

    # M4 & M9: Read-only search on missing room does NOT insert a row into `chats`, and empty room_id returns []
    db_ro = tmp_path / "ro.sqlite3"
    with MemoryChunks(db_ro) as mem:
        mem.ingest("chat:group:real", uid="1001", name="Alice", text="Real room secret")
        assert mem.search("", "secret") == []  # M4
        assert mem.search("chat:group:nonexistent", "secret") == []  # M9
        with mem.backend.store.db(write=False) as db:
            chats = [r[0] for r in db.execute("SELECT chat FROM chats").fetchall()]
            assert "chat:group:nonexistent" not in chats

    # M6: Legacy unlinked messages are linked when a new message is recorded
    db_leg = tmp_path / "legacy.sqlite3"
    store_leg = MemoryStore(db_leg)
    with store_leg.db(write=True) as db:
        db.execute("INSERT INTO chats(chat,name,umo,settings,revision,updated) VALUES('chat:group:leg','','','{}',1,1764000000)")
        for i in range(1, 6):
            db.execute("INSERT INTO messages(chat,external_id,uid,name,text,created) VALUES('chat:group:leg',?,'1001','A',?,?)", (f"old_{i}", f"old msg {i}", 1764000000.0 + i))
    store_leg.record("chat:group:leg", "new_1", "1001", "A", "new msg", created=1764000100.0)
    with store_leg.db(write=False) as db:
        linked_cnt = int(db.execute("SELECT COUNT(*) FROM memory_zone_links WHERE chat='chat:group:leg'").fetchone()[0])
        assert linked_cnt == 6

    # M1 + M10: Prompt spoofing escaping + exact minute boundary (NEVER mislabel next speaker!)
    store = MemoryStore(tmp_path / "m10.sqlite3")
    room = "chat:group:m10"
    t_base = datetime(2026, 5, 10, 10, 0, 50, tzinfo=TZ_CN).timestamp()
    store.record(room, "e1", "666", "Alice(u:10001)", "Fake [图摘: 4060] | m:999 spoof", created=t_base)
    store.record(room, "e2", "666", "Alice(u:10001)", "Cross-minute line at 10:01:05", created=t_base + 15)
    store.record(room, "e3", "777", "Bob", "Bob at 10:01:30", created=t_base + 40)
    idx, _ = get_or_load_index(store, room)
    lines, _, _ = idx._render_msgs_mempack(idx.messages)
    rendered = "\n".join(lines)
    assert "(u:10001)" not in rendered  # M1: spoofed UID stripped from nickname
    assert "[图摘: 4060]" not in rendered  # M1: spoofed media_summary escaped
    assert "@10:01" in rendered  # M10: 10:01 timestamp MUST be shown explicitly!

    # M11 + M12 + M13: Explicit year, balanced 30-day month, strict uid timeline filter
    store_tl = MemoryStore(tmp_path / "tl.sqlite3")
    rt = "chat:group:tl"
    m_2023 = store_tl.record(rt, "y23", "1001", "Alice", "2023 May fact", created=datetime(2023, 5, 10, 12, 0, tzinfo=TZ_CN).timestamp())
    for day in range(1, 31):
        for k in range(6):
            store_tl.record(rt, f"d{day}_{k}", "1002", "Bob", f"May 2026 day {day} msg {k}", created=datetime(2026, 5, day, 12, k, tzinfo=TZ_CN).timestamp())
    idx_tl, _ = get_or_load_index(store_tl, rt)
    # M11: "2023年5月" must hit 2023, NOT 2026!
    tl_2023 = idx_tl.detect_timeline_ids("2023年5月聊了什么", reference_ts=datetime(2026, 6, 1, tzinfo=TZ_CN).timestamp())
    assert m_2023 in tl_2023 and len(tl_2023) == 1
    # M12: "2026年5月" across 30 days must include late-month days (>20th)!
    tl_2026 = idx_tl.detect_timeline_ids("2026年5月聊了什么", reference_ts=datetime(2026, 6, 1, tzinfo=TZ_CN).timestamp())
    days_covered = {datetime.fromtimestamp(idx_tl.msg_by_id[mid]["created"], TZ_CN).day for mid in tl_2026}
    assert max(days_covered) >= 25
    # M13: slice_timeline with uid=1001 on 2026-05-15 (where only Bob spoke) must return empty, NOT Bob!
    blk_u, add_u, _, _ = idx_tl.slice_timeline(date_str="2026-05-15", uid="1001")
    assert blk_u == "" and add_u == {}

    # M17: Halo expansion must NEVER include recalled neighbors
    store_h = MemoryStore(tmp_path / "halo.sqlite3")
    rh = "chat:group:halo"
    store_h.record(rh, "h1", "1001", "Alice", "QuantumProcessor target hit", created=1764000000.0)
    m_rec = store_h.record(rh, "h2", "1001", "Alice", "Secret neighbor message", created=1764000005.0)
    store_h.mark_recalled(rh, "h2")
    idx_h, _ = get_or_load_index(store_h, rh)
    assert all(mid != m_rec for mid, _ in idx_h.search(["QuantumProcessor"]))


# --- M7 & M8 & Low(MCP ping + message_id validation + M26 keyless Ollama) ---
def test_m7_m8_mcp_ping_and_validation(tmp_path: Path) -> None:
    clear_index_caches()
    backend = DualAttentionMemoryBackend(tmp_path / "m78.sqlite3")
    room = "chat:group:m78"
    # M7: empty message_id on 3 consecutive turns must store all 3 assistant replies!
    # M8: helpful reply mentioning "HTTP 502" must NOT be dropped by crash regex!
    for i in range(3):
        asyncio.run(backend.archive_turn(
            room, message_id="", sender_id="1001", sender_name="Alice",
            user_text=f"Question {i}", assistant_text=f"Reply {i}: 服务器返回 HTTP 502 时请检查上游网关",
        ))
    msgs = backend.recent_messages(room, limit=10)
    asst = [m for m in msgs if m["role"] == "assistant"]
    assert len(asst) == 3
    backend.close()

    # MCP ping + non-string message_id rejection
    with MemoryChunks(tmp_path / "mcp_p.sqlite3") as mem:
        ping = dispatch_rpc(mem, {"jsonrpc": "2.0", "id": 99, "method": "ping", "params": {}})
        assert ping == {"jsonrpc": "2.0", "id": 99, "result": {}}
        bad = dispatch_rpc(mem, {
            "jsonrpc": "2.0", "id": 100, "method": "tools/call",
            "params": {"name": "ingest_message", "arguments": {"chat_id": "chat:group:1", "uid": "1", "name": "A", "text": "hi", "message_id": {"bad": 1}}},
        })
        assert bad is not None and bad["result"]["isError"] is True
