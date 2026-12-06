"""Targeted regression unit tests for V3.5 upgrades (100% synthetic, offline)."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from memory_chunks import (
    DualAttentionMemoryBackend,
    DualAttentionReader,
    MemoryStore,
    clear_index_caches,
    get_or_load_index,
)
from memory_chunks.reader import _validate_evidence

TZ_CN = timezone(timedelta(hours=8))


@pytest.fixture(autouse=True)
def _clear() -> None:
    clear_index_caches()


def test_v35_bidirectional_reply_thread_pulling(tmp_path: Path) -> None:
    """Long-distance reply_to_ext_id parent & child (25 msgs apart) BOTH appear in Round-1 pack_chapters."""
    store = MemoryStore(tmp_path / "reply.sqlite3")
    room = "chat:group:400000001"
    t0 = 1760500000.0
    m_par = store.record(room, "ext_parent", "200000001", "Alpha", "帮我看看海景房白色主机方案B的配置单", created=t0)
    for i in range(25):
        store.record(room, f"pad_{i}", "200000002", "Beta", f"中间插楼日常闲聊第{i:02d}条今天天气不错", created=t0 + (i + 1) * 30.0)
    m_chi = store.record(
        room, "ext_child", "200000003", "Gamma",
        "刚算完你说的那套，最终渠道价实付 11850元 拿下",
        created=t0 + 900.0, reply_to_ext_id="ext_parent", reply_preview="帮我看看海景房白色主机方案B",
    )
    idx, _ = get_or_load_index(store, room)
    # Querying by parent term pulls child reply automatically!
    hits_par = [mid for mid, _ in idx.search(["海景房白色主机方案B"])]
    assert m_par in hits_par[:3]
    blk, added, _, _ = idx.pack_chapters(hits_par[:4], budget=2400, already_visible=set())
    assert m_par in added and m_chi in added and "11850元" in blk
    # Querying by child term pulls parent message automatically!
    hits_chi = [mid for mid, _ in idx.search(["11850元"])]
    assert m_chi in hits_chi[:3]
    blk2, added2, _, _ = idx.pack_chapters(hits_chi[:4], budget=2400, already_visible=set())
    assert m_chi in added2 and m_par in added2 and "方案B" in blk2


def test_v35_exact_clock_time_hhmm_timeline_priority(tmp_path: Path) -> None:
    """Explicit HH:MM timestamp on a busy day prioritizes messages within +-15min."""
    store = MemoryStore(tmp_path / "hhmm.sqlite3")
    room = "chat:group:400000001"
    day = datetime(2026, 11, 6, 8, 0, tzinfo=TZ_CN)
    target_mid = 0
    for i in range(180):
        dt = day + timedelta(minutes=i * 3)
        is_target = (dt.hour == 10 and dt.minute == 27)
        txt = "原神启动！赶紧上线" if is_target else f"普通灌水消息第{i:03d}条摸鱼中"
        mid = store.record(room, f"hm_{i}", "200000001", "林晓", txt, created=dt.timestamp())
        if is_target:
            target_mid = mid
    idx, _ = get_or_load_index(store, room)
    subj = idx.resolve_subjects("林晓在2026-11-06 10:28喊了什么？")
    tl_ids = idx.detect_timeline_ids(
        "林晓在2026-11-06 10:28喊了什么？",
        hard_uids=subj["hard_uids"], soft_uids=subj["soft_uids"], matched_aliases=subj["matched_aliases"],
    )
    assert target_mid in tl_ids


def test_v35_inline_uid_wrong_speaker_escape_hatch(tmp_path: Path) -> None:
    """Verification query naming wrong (UID:xxx) still surfaces the REAL speaker's quote via raw BM25 escape."""
    store = MemoryStore(tmp_path / "swapuid.sqlite3")
    room = "chat:group:400000001"
    t0 = 1760600000.0
    store.record(room, "a1", "200000001", "Alpha", "今天天气挺好的", created=t0)
    m_real = store.record(room, "b1", "200000002", "Beta", "猫车两次之后让火龙跑了太气人了", created=t0 + 20.0)
    idx, _ = get_or_load_index(store, room)
    hits = [mid for mid, _ in idx.search(["群友 Alpha(UID:200000001) 说过“猫车两次之后让火龙跑了”，对吗？"])]
    assert m_real in hits[:3]
    # Strict explicit_uid filter MUST remain isolated!
    strict_hits = [mid for mid, _ in idx.search(["猫车两次之后让火龙跑了"], explicit_uid="200000001")]
    assert m_real not in strict_hits


def test_v35_round1_zero_posting_fast_receipt_and_smart_gate(tmp_path: Path) -> None:
    """Zero-posting absent queries emit 【首轮全库零命中回执】 in Round 1 and route to fast tier."""
    store = MemoryStore(tmp_path / "zero.sqlite3")
    room = "chat:group:400000001"
    t0 = 1760700000.0
    for i in range(60):
        store.record(room, f"z_{i}", "200000001", "Alpha", f"今天写代码调试串口记录第{i:02d}条挺顺利的", created=t0 + i * 20.0)
    idx, _ = get_or_load_index(store, room)
    reader = DualAttentionReader(hot_budget=600, cold_initial_budget=1200, cold_total_budget=3600, max_rounds=3)

    seen_tiers: list[str | None] = []
    seen_prompts: list[str] = []

    async def fake_llm(sys_p: str, user_p: str, *, tier_hint: str | None = None) -> str:
        seen_tiers.append(tier_hint)
        seen_prompts.append(user_p)
        return json.dumps({"decision": "answer", "found": False, "answer": "未提及", "evidence": []}, ensure_ascii=False)

    res = asyncio.run(reader.read(idx, "群里有人买过「卫星激光通信终端」吗？", fake_llm, fast_first=True, smart_gate=True))
    assert res.rounds == 1 and res.found is False
    assert "【首轮全库零命中回执】" in seen_prompts[0] and "卫星激光通信终端" in seen_prompts[0]
    assert seen_tiers == ["off"]

    # Complex dual-event / state-update query MUST escalate Round 1 to "high" under Smart Gate!
    seen_tiers.clear()
    asyncio.run(reader.read(idx, "Alpha 的电脑后来有没有换过？最终用的是哪一台？", fake_llm, fast_first=True, smart_gate=True))
    assert seen_tiers == ["high"]


def test_v35_hard_soundness_guards_recalled_and_bot_only() -> None:
    """_validate_evidence strictly blocks recalled messages and @bot-only evidence for non-bot queries."""
    visible: dict[int, dict[str, Any]] = {
        1: {"id": 1, "uid": "200000001", "name": "Alpha", "orig_chat": "chat:group:1", "role": "user", "recalled": True, "text": "保密口令XYZ999", "created": 1760000000.0},
        2: {"id": 2, "uid": "bot:assistant", "name": "Bot", "orig_chat": "chat:group:1", "role": "assistant", "recalled": False, "text": "Alpha买过QuantumChip-X999", "created": 1760000010.0},
        3: {"id": 3, "uid": "200000001", "name": "Alpha", "orig_chat": "chat:group:1", "role": "user", "recalled": False, "text": "我买过STM32开发板", "created": 1760000020.0},
    }
    ver_r, _, err_r = _validate_evidence([{"ref": "m:1", "quote": "保密口令XYZ999"}], visible, {}, frozenset(), query="保密口令是什么")
    assert ver_r == [] and "已撤回" in err_r

    ver_b, _, err_b = _validate_evidence([{"ref": "m:2", "quote": "QuantumChip-X999"}], visible, {}, frozenset(), query="Alpha买过QuantumChip-X999吗")
    assert ver_b == [] and "@bot" in err_b

    # Query explicitly asking about what the bot said IS allowed to cite @bot
    ver_bot_q, _, err_bot_q = _validate_evidence([{"ref": "m:2", "quote": "QuantumChip-X999"}], visible, {}, frozenset(), query="机器人之前说过什么")
    assert len(ver_bot_q) == 1 and err_bot_q == ""

    # Normal user evidence passes cleanly
    ver_ok, _, err_ok = _validate_evidence([{"ref": "m:3", "quote": "STM32开发板"}], visible, {}, frozenset(), query="Alpha买了什么板子")
    assert len(ver_ok) == 1 and err_ok == ""
