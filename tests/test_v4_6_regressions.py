"""Dedicated item-by-item regression tests for EVERY V4.6 Smart upgrade:
  #1 @Mention structured parsing + directed edge (spk, tgt) -> mids
  #2 Query-time Burst BM25 (<=30s split-fact joint scoring) + filler skipping
  #3 Two-Stage Skeleton-First chapter packing + Truncated Radar
  #4 Deterministic Multi-Date / Multi-Clause Round-1 Completeness Gate
  #5 Lossless render_recall handoff ([-> Target] & (回复:...))
  #6 Relative time anchor + >7d earliest/latest dual anchor
  #7 A-B-A thread markers ([回复 m:xxx] / [-> Target])
  #8 Multimodal media_summary backfill + indexing + verbatim citation
  L0/L2 Solid disk cache sidecar & Central Directory
  L1 MemPack lossless codec (same-minute elision, colliding-name UID safety, LZSS dedup, burst folding)
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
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
)
from memory_chunks.index import _sidecar_path, extract_lead_mentions, token_estimate
from memory_chunks.reader import RecallResult, _validate_evidence

TZ_CN = timezone(timedelta(hours=8))


@pytest.fixture(autouse=True)
def _clear() -> None:
    clear_index_caches()


def test_v46_01_mention_parsing_and_directed_edges(tmp_path: Path) -> None:
    tgts, body = extract_lead_mentions("@周明(100001001) 晚点可以来实验室找我")
    assert tgts == [("周明", "100001001")]
    assert body == "晚点可以来实验室找我"
    assert extract_lead_mentions("普通消息不以@开头") == ([], "普通消息不以@开头")

    store = MemoryStore(tmp_path / "dir.sqlite3")
    room = "chat:group:700000001"
    t0 = 1763000000.0
    m_dir = store.record(room, "d1", "1001", "林晓", "@陈舟(1002) 周末我请你去星辰餐厅吃自助餐", created=t0)
    store.record(room, "d2", "1002", "陈舟", "太好了谢谢林晓", created=t0 + 10.0)
    idx, _ = get_or_load_index(store, room, disk_cache=False)
    assert m_dir in idx.directed_edges[("1001", "1002")]
    hits = [mid for mid, _ in idx.search(["林晓请陈舟去哪吃饭？"], limit=5)]
    assert hits[0] == m_dir


def test_v46_02_burst_bm25_and_filler_skipping(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "burst.sqlite3")
    room = "chat:group:700000001"
    t0 = 1763100000.0
    for k in range(10):
        store.record(room, f"f_pre_{k}", "1009", "水友", "哈哈" if k % 2 == 0 else "草", created=t0 + k * 2.0)
    m1 = store.record(room, "b1", "1001", "陆泽", "刚换新显卡了", created=t0 + 30.0)
    m2 = store.record(room, "b2", "1001", "陆泽", "昨天拆封上机", created=t0 + 35.0)
    m3 = store.record(room, "b3", "1001", "陆泽", "华硕 RTX 5070 Ti", created=t0 + 40.0)
    m4 = store.record(room, "b4", "1001", "陆泽", "实付6299元拿下", created=t0 + 45.0)
    for k in range(12):
        store.record(room, f"f_post_{k}", "1009", "水友", "？" if k % 2 == 0 else "6", created=t0 + 50.0 + k * 2.0)
    m_real_after = store.record(room, "after_real", "1002", "林知夏", "这价格性价比挺高的", created=t0 + 100.0)

    idx, _ = get_or_load_index(store, room, disk_cache=False)
    hits = [mid for mid, _ in idx.search(["陆泽新换显卡的型号和价格是多少"], limit=8)]
    assert m1 in hits[:4] and m4 in hits[:5]
    blk, added, _, _ = idx.pack_chapters([m1], budget=1600, already_visible=set(), use_mempack=True)
    # Filler flood skipped so real neighbor message & burst all fit!
    assert m1 in added and m3 in added and m4 in added and m_real_after in added
    assert " | m:" in blk  # Same-speaker <=30s burst line folding active!


def test_v46_03_skeleton_first_and_truncated_radar(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "skel.sqlite3")
    room = "chat:group:700000001"
    t0 = 1763200000.0
    targets = []
    for ch in range(12):
        for k in range(10):
            mid = store.record(
                room, f"c{ch}_{k}", "1001", "Alpha",
                f"第{ch}个独立主题讨论详细记录段落编号{k}，内容包含完整上下文说明文字" * 2,
                created=t0 + ch * 86400.0 + k * 60.0,
            )
            if k == 4:
                targets.append(mid)
    idx, _ = get_or_load_index(store, room, disk_cache=False)
    # Tight budget (1200) fits >=8 independent clusters via Pass 1 Skeleton + MemPack;
    # Extreme budget (550) still guarantees Top-4+ skeletons AND fires 【截断雷达】 for dropped clusters!
    blk, added, _, _ = idx.pack_chapters(targets, budget=1200, already_visible=set(), use_mempack=True)
    assert "【记忆章节 | 区间】" in blk and "距最新记录" in blk
    assert sum(1 for t in targets if t in added) >= 8
    blk_tight, added_tight, _, _ = idx.pack_chapters(targets, budget=550, already_visible=set(), use_mempack=True)
    assert "【截断雷达】" in blk_tight
    assert sum(1 for t in targets[:6] if t in added_tight) >= 4


def test_v46_04_completeness_gate_prevents_premature_round1_stop(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "comp46.sqlite3")
    room = "chat:group:700000001"
    d1 = datetime(2025, 8, 12, 15, 0, tzinfo=TZ_CN).timestamp()
    d2 = datetime(2025, 11, 19, 20, 10, tzinfo=TZ_CN).timestamp()
    m1 = store.record(room, "e1", "1001", "许星河", "我刚买了一台拓竹 A1 Mini 打印机", created=d1)
    for k in range(60):
        store.record(room, f"pad_{k}", "1002", "路人", f"日常普通闲聊消息编号{k:02d}天气真好去散步", created=d1 + (k + 1) * 3600.0)
    m2 = store.record(room, "e2", "1001", "许星河", "后来把工作站内存升级到了 128GB ECC", created=d2)
    idx, _ = get_or_load_index(store, room, disk_cache=False)
    reader = DualAttentionReader(hot_budget=600, cold_initial_budget=2400, cold_total_budget=4800, max_rounds=3)

    calls: list[str] = []

    async def fake_llm(sys_p: str, user_p: str) -> str:
        calls.append(user_p)
        if len(calls) == 1:
            # Prematurely answer ONLY 8月12日!
            return json.dumps({
                "decision": "answer", "found": True,
                "answer": "许星河8月12日买了拓竹 A1 Mini",
                "evidence": [{"ref": f"m:{m1}", "quote": "拓竹 A1 Mini"}],
            }, ensure_ascii=False)
        assert "11月19日" in user_p and "rejected_result" in user_p
        return json.dumps({
            "decision": "answer", "found": True,
            "answer": "8月12日买了拓竹 A1 Mini，11月19日把内存升到了 128GB ECC",
            "evidence": [
                {"ref": f"m:{m1}", "quote": "拓竹 A1 Mini"},
                {"ref": f"m:{m2}", "quote": "128GB ECC"},
            ],
        }, ensure_ascii=False)

    res = asyncio.run(reader.read(idx, "许星河8月12日买过什么打印机，以及11月19日把工作站内存升到了多大？", fake_llm))
    assert res.found is True and res.rounds == 2 and len(res.evidence) == 2


def test_v46_05_lossless_render_recall_handoff() -> None:
    visible: dict[int, dict[str, Any]] = {
        42: {
            "id": 42, "uid": "100001003", "name": "林晓", "orig_chat": "chat:group:1",
            "role": "user", "recalled": False, "created": 1762846440.0,
            "text": "@陈舟(100001002) 周末我请你去星辰餐厅吃自助餐",
            "reply_preview": "今晚吃啥好",
        },
    }
    ver, _, err = _validate_evidence([{"ref": "m:42", "quote": "周末我请你去星辰餐厅吃自助餐"}], visible, {}, frozenset())
    assert err == "" and len(ver) == 1
    rendered = render_recall(RecallResult(found=True, answer="林晓要请陈舟去星辰餐厅吃自助餐", evidence=ver))
    assert "→ 陈舟(100001002)" in rendered
    assert "回复:今晚吃啥好" in rendered


def test_v46_06_mempack_safety_exact_minute_and_duplicate_nickname_uid(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "mp_safe.sqlite3")
    room = "chat:group:700000001"
    dt = datetime(2025, 10, 18, 14, 21, 0, tzinfo=TZ_CN)
    m1 = store.record(room, "t1", "1001", "陈墨白", "准备点下午茶了", created=dt.timestamp())
    m2 = store.record(room, "t2", "1001", "陈墨白", "抢到霸王茶姬免单券", created=(dt + timedelta(minutes=1, seconds=5)).timestamp())
    m3 = store.record(room, "t3", "1001", "陈墨白", "又下单生椰拿铁挂耳", created=(dt + timedelta(minutes=2, seconds=8)).timestamp())
    # Duplicate nickname distinct UIDs in same chapter!
    m4 = store.record(room, "s1", "2001", "星辰大海", "我在深圳做自动驾驶算法", created=(dt + timedelta(minutes=3)).timestamp())
    m5 = store.record(room, "s2", "2002", "星辰大海", "我在厦门开独立精酿酒馆", created=(dt + timedelta(minutes=3, seconds=15)).timestamp())
    m6 = store.record(room, "b1", "bot:assistant", "助手Bot", "机器人自动播报", role="assistant", created=(dt + timedelta(minutes=3, seconds=30)).timestamp())

    idx, _ = get_or_load_index(store, room, disk_cache=False)
    lines, _, _ = idx._render_msgs_mempack([idx.msg_by_id[k] for k in (m1, m2, m3, m4, m5, m6)], protected_ids={m2})
    joined = "\n".join(lines)
    # 1. Exact HH:MM preserved across every minute boundary (no delta math!)
    assert "@14:21" in joined and "@14:22" in joined and "@14:23" in joined
    # 2. Colliding duplicate nicknames MUST keep inline (u:UID) — NEVER compressed to ambiguous short name!
    assert "星辰大海(u:2001)" in joined and "星辰大海(u:2002)" in joined
    # 3. @bot MUST keep (@bot) inline!
    assert "(@bot)" in joined
    # 4. Non-colliding speaker stripped to #D header dictionary!
    assert "#D " in joined and "陈墨白(u:1001)" in joined


def test_v46_08_multimodal_media_summary_backfill_and_recall(tmp_path: Path) -> None:
    backend = DualAttentionMemoryBackend(tmp_path / "mm.sqlite3", disk_cache=False)
    room = "chat:group:700000001"
    m_img = backend.store.record(room, "img_01", "1001", "陆泽", "[图片]", msg_type="image", created=1763300000.0)
    rev_before = backend.store.chat_info(room)["revision"]
    assert backend.backfill_media_summary(room, "img_01", "高铁电子客票截图：G1204次杭州东至北京南05车12F") is True
    # Must NOT bump chat.revision!
    assert backend.store.chat_info(room)["revision"] == rev_before

    idx, _ = get_or_load_index(backend.store, room, disk_cache=False)
    hits = [mid for mid, _ in idx.search(["G1204 座位号"])]
    assert hits and hits[0] == m_img
    ver, _, err = _validate_evidence([{"ref": f"m:{m_img}", "quote": "G1204次杭州东至北京南05车12F"}], idx.msg_by_id, {}, frozenset())
    assert err == "" and len(ver) == 1
    backend.close()


def test_v46_L0_L2_solid_disk_cache_and_central_directory(tmp_path: Path) -> None:
    db_path = tmp_path / "l0.sqlite3"
    store = MemoryStore(db_path)
    room = "chat:group:700000001"
    # Force a small block_tokens limit so zone 1 becomes 'dormant' quickly!
    store.update_settings(room, {"block_tokens": 300})
    t0 = 1763400000.0
    for i in range(40):
        store.record(room, f"z_{i}", "1001", "Alpha", f"测试冷区持久化固实块消息编号{i:02d}包含稀有型号ZX{i:03d}测试内容", created=t0 + i * 60.0)
    clear_index_caches()
    idx1, _ = get_or_load_index(store, room, disk_cache=True)
    sp = _sidecar_path(store.db_key)
    assert sp is not None and sp.is_file()
    assert len(idx1.central_directory) >= 2
    assert any(d["state"] == "dormant" for d in idx1.central_directory)

    # Clear RAM caches (simulate process restart) and reload strictly from L0 disk sidecar!
    clear_index_caches()
    idx2, _ = get_or_load_index(store, room, disk_cache=True)
    assert idx2.total_docs == idx1.total_docs
    hits1 = idx1.search(["ZX005"])
    hits2 = idx2.search(["ZX005"])
    assert hits1 == hits2 and hits2
