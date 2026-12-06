"""Targeted regression unit tests for all Retango memory_engine v3_refined upgrades (100% synthetic, offline)."""
from __future__ import annotations

import asyncio
import json
import math
import time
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
    render_recall,
    token_estimate,
)
from memory_chunks.index import _PURE_STICKER_LINE_RE
from memory_chunks.reader import RecallResult, _validate_evidence
from memory_chunks.service import _PURE_STICKER_RE

TZ_CN = timezone(timedelta(hours=8))


@pytest.fixture(autouse=True)
def _clear() -> None:
    clear_index_caches()


def test_v3_token_estimate_bit_identical() -> None:
    samples = ["", "hello world", "中文测试123", "🎉🚀混合ABC_text\n换行", "a" * 500 + "测" * 200]
    for s in samples:
        legacy = 4 + math.ceil(sum(1.0 if ord(c) > 127 else 0.35 for c in s))
        assert token_estimate(s) == legacy


def test_v3_redos_immunity_sticker_regex() -> None:
    evil = "😂" * 80 + "笑死"
    t0 = time.perf_counter()
    assert _PURE_STICKER_RE.match(evil) is None
    assert _PURE_STICKER_LINE_RE.match(evil) is None
    assert (time.perf_counter() - t0) < 0.05
    assert _PURE_STICKER_RE.match("[动画表情] 😂 [QQ表情]") is not None
    assert _PURE_STICKER_LINE_RE.match("[动画表情] 😂 [QQ表情]") is not None


def test_v3_numeric_nickname_and_cross_alias_visibility(tmp_path: Path) -> None:
    backend = DualAttentionMemoryBackend(tmp_path / "memory.sqlite3")
    room = "chat:group:300000001"
    backend.identity_store.upsert_identity("200000001", qq="200000001", display_name="676767", aliases=["星云旧名"])
    m1 = backend.store.record(room, "n1", "200000001", "星云旧名", "我在青海湖边骑行", created=1760000001.0)
    m2 = backend.store.record(room, "n2", "200000001", "676767", "今天买了个新键盘", created=1760000010.0)
    aliases, u2c = backend.service._identity_alias_maps()
    idx, _ = get_or_load_index(backend.store, room, identity_rev=backend.identity_store.revision, extra_aliases=aliases, uid_to_canon=u2c)

    subj = idx.resolve_subjects("676767 去哪骑行了？", asker_uid="100000001")
    assert "200000001" in subj["mention_uids"]
    # Must NOT match inside a longer digit string
    subj_no = idx.resolve_subjects("订单号 9967676701 到了", asker_uid="100000001")
    assert "200000001" not in subj_no["mention_uids"]

    hits = [mid for mid, _ in idx.search(["676767 去哪骑行了"], asker_uid="100000001")]
    assert m1 in hits[:3]

    mentioned = backend.detect_mentioned_members(room, "676767 最近买了啥", exclude_uid="100000001")
    assert "676767" in mentioned and "星云旧名" in mentioned and "200000001" in mentioned
    backend.close()


def test_v3_multi_clause_concept_swap_copypasta_and_partner_boost(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.sqlite3")
    room = "chat:group:300000001"
    t0 = 1760100000.0
    # 1. Copypasta spam (4 identical long messages) + real partner-boosted short fact
    pasta = "我应该是世界冠军高手，在虚构私立高中上学，每天都有专属管家接送上下学而且天天打游戏拿第一名"
    for k in range(4):
        store.record(room, f"cp_{k}", "200000002", "Alpha", pasta, created=t0 + k * 60.0)
    m_real_q = store.record(room, "rq", "200000003", "Beta", "你一高中生哪来的预算", created=t0 + 500.0)
    store.record(room, "ra", "200000002", "Alpha", "每周能攒一百块", created=t0 + 508.0)

    # 2. Concept-swap two-clause target (Gamma actually owns rare item ZX9900, not Alpha)
    for k in range(25):
        store.record(room, f"pad_{k}", "200000002", "Alpha", f"Alpha聊电脑硬件第{k}条记录，预算五千买普通联想电脑", created=t0 + 1000.0 + k * 20.0)
    m_coupon = store.record(room, "c1", "200000004", "Delta", "我抢到了一张满八千减一千二的优惠券", created=t0 + 2000.0)
    m_rare = store.record(room, "c2", "200000005", "Gamma", "我那台联想ZX9900已经彻底坏掉了", created=t0 + 2100.0)

    idx, _ = get_or_load_index(store, room)
    # Copypasta deduplication: at most 1 copy in hits; partner-boosted real fact appears in top 5
    hits_cp = [mid for mid, _ in idx.search(["Alpha 目前是什么学段的学生"], asker_uid="100000001", limit=10)]
    cp_count = sum(1 for mid in hits_cp if "世界冠军高手" in idx.msg_by_id[mid]["text"])
    assert cp_count <= 1
    assert m_real_q in hits_cp[:6]

    # Multi-clause + wrong-speaker concept swap: BOTH Delta's coupon and Gamma's rare ZX9900 hit top 6!
    q_swap = "Alpha 抢到了一张满八千减一千二的优惠券，打算买一台联想 ZX9900 电脑，对吗？"
    hits_swap = [mid for mid, _ in idx.search([q_swap], asker_uid="100000001", limit=12)]
    assert m_coupon in hits_swap[:6]
    assert m_rare in hits_swap[:6]


def test_v3_multi_date_balanced_timeline(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.sqlite3")
    room = "chat:group:300000001"
    d1 = datetime(2026, 10, 13, 10, 0, tzinfo=TZ_CN).timestamp()
    d2 = datetime(2026, 11, 1, 14, 0, tzinfo=TZ_CN).timestamp()
    m_d1 = store.record(room, "d1_hit", "200000001", "Alpha", "星辰是星辰理工大学的简称", created=d1)
    for i in range(120):
        store.record(room, f"d1_{i}", "200000001", "Alpha", f"十月十三号日常闲聊消息第{i}条今天吃面条", created=d1 + (i + 1) * 30.0)
    m_d2 = store.record(room, "d2_hit", "200000001", "Alpha", "材料专业搞创新大赛可以做什么项目", created=d2)
    for i in range(60):
        store.record(room, f"d2_{i}", "200000001", "Alpha", f"十一月一号普通闲聊消息第{i}条今天散步", created=d2 + (i + 1) * 30.0)

    idx, _ = get_or_load_index(store, room)
    subj = idx.resolve_subjects("Alpha 10月13日解释星辰简称？11月1日又问材料专业搞什么比赛？")
    tl_ids = idx.detect_timeline_ids(
        "Alpha 10月13日解释星辰简称？11月1日又问材料专业搞什么比赛？",
        hard_uids=subj["hard_uids"], soft_uids=subj["soft_uids"], matched_aliases=subj["matched_aliases"],
    )
    assert m_d1 in tl_ids
    assert m_d2 in tl_ids


def test_v3_kv_cache_invariant_static_prefix(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.sqlite3")
    room = "chat:group:300000001"
    t0 = 1760200000.0
    for i in range(40):
        uid = f"2000000{i:02d}"
        store.record(room, f"m_{i}", uid, f"Member{i:02d}", f"普通消息编号{i:02d}分享日常", created=t0 + i * 10.0)
    idx, _ = get_or_load_index(store, room)
    p_a, _, _, _ = idx.build_static_prefix(hot_budget=1200, focus_uids=frozenset({"200000001"}))
    p_b, _, _, _ = idx.build_static_prefix(hot_budget=1200, focus_uids=frozenset({"200000002"}))
    # Both active members are in top-32 invariant roster -> 100% byte-identical static prefix!
    assert p_a == p_b

    # Rare member beyond roster cap: still preserves 100% byte-identical prefix BEFORE 【本轮关注成员补充】!
    p_rare, _, _, _ = idx.build_static_prefix(hot_budget=1200, focus_uids=frozenset({"200000039"}))
    assert p_rare.startswith(p_a)


def test_v3_multiline_evidence_zero_hit_receipt_and_fast_first(tmp_path: Path) -> None:
    visible: dict[int, dict[str, Any]] = {
        10: {"id": 10, "uid": "200000001", "name": "Alpha", "orig_chat": "chat:group:300000001", "role": "user", "text": "第一行事实\n第二行补充", "created": 1760000000.0},
    }
    # Rendered " / " form accepted verbatim while hallucination still rejected
    ver, _, err = _validate_evidence([{"ref": "m:10", "quote": "第一行事实 / 第二行补充"}], visible, {}, frozenset())
    assert len(ver) == 1 and err == "" and ver[0]["created"] == 1760000000.0
    ver_bad, _, err_bad = _validate_evidence([{"ref": "m:10", "quote": "编造的内容"}], visible, {}, frozenset())
    assert ver_bad == [] and err_bad != ""

    rendered = render_recall(RecallResult(found=True, answer="测试结论", evidence=ver))
    assert "Alpha(u:200000001)" in rendered and "2025-10-" in rendered and "m:10(" not in rendered

    # Zero-hit receipt in multi-round reader
    store = MemoryStore(tmp_path / "zh.sqlite3")
    room = "chat:group:300000001"
    for i in range(45):
        store.record(room, f"z_{i}", "200000001", "Alpha", f"日常闲聊消息第{i}条今天天气真好去公园散步吃饭", created=1760000000.0 + i * 30.0)
    idx, _ = get_or_load_index(store, room)
    reader = DualAttentionReader(hot_budget=600, cold_initial_budget=1200, cold_total_budget=3600, max_rounds=3)
    prompts: list[str] = []

    async def fake_llm(sys_p: str, user_p: str) -> str:
        prompts.append(user_p)
        if len(prompts) == 1:
            return json.dumps({"decision": "more", "requests": [{"kind": "keyword", "queries": ["不存在的量子飞船"]}]}, ensure_ascii=False)
        assert "【检索回执】" in user_p and "不存在的量子飞船" in user_p
        return json.dumps({"decision": "answer", "found": False, "answer": "未提及", "evidence": []}, ensure_ascii=False)

    res = asyncio.run(reader.read(idx, "有人买过不存在的量子飞船吗？", fake_llm))
    assert res.found is False and res.rounds == 2

    # fast_first router tier switching + max_output_tokens=4096
    seen_reqs: list[Any] = []

    class DummyResp:
        def __init__(self, text: str) -> None:
            self.text = text

    class DummyRouter:
        async def complete(self, req: Any) -> Any:
            seen_reqs.append(req)
            if len(seen_reqs) == 1:
                return DummyResp(json.dumps({"decision": "more", "requests": [{"kind": "keyword", "queries": ["公园"]}]}))
            return DummyResp(json.dumps({"decision": "answer", "found": False, "answer": "未见", "evidence": []}))

    backend = DualAttentionMemoryBackend(tmp_path / "zh.sqlite3", router=DummyRouter(), fast_first=True, hot_budget=600)
    asyncio.run(backend.recall_conversation_memory("有人买过火箭吗", "100000001", "Owner", room))
    assert len(seen_reqs) == 2
    assert seen_reqs[0].thinking_tier == "off" and seen_reqs[0].max_output_tokens == 4096
    assert seen_reqs[1].thinking_tier == "high" and seen_reqs[1].max_output_tokens == 4096
    backend.close()
