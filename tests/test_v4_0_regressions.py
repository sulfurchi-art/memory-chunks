"""Targeted regression tests for V4.0 upgrades (Information-Theoretic Speaker Salience,
multi-term co-occurrence, chronological chapter ordering, zero-overlap multi-hop recall)."""
from __future__ import annotations

from pathlib import Path
import pytest

from memory_chunks import MemoryStore, clear_index_caches, get_or_load_index


@pytest.fixture(autouse=True)
def _clear() -> None:
    clear_index_caches()


def test_v40_speaker_salience_recalls_zero_overlap_facts_in_noisy_db(tmp_path: Path) -> None:
    """In a noisy DB with 400+ repetitive chatter lines, Speaker Salience surfaces rare personal facts
    even when the query shares ZERO lexical terms with the target message."""
    store = MemoryStore(tmp_path / "salience.sqlite3")
    room = "chat:group:500000001"
    t0 = 1761000000.0
    chatter = [
        "今天早高峰通勤堵了四十分钟差点迟到",
        "周末天气预报晴转多云适合出去溜达",
        "刚修完上周外拍的一百张照片硬盘又红了",
        "需求评审又改了三版打工人实惨",
    ]
    for i in range(420):
        uid = "300000001" if (i % 4 == 0) else f"3000000{2 + (i % 6):02d}"
        nm = "旅者11" if uid == "300000001" else f"群友{uid[-2:]}"
        store.record(room, f"bg_{i}", uid, nm, chatter[i % len(chatter)], created=t0 + i * 60.0)

    # Plant two zero-overlap personal facts for 旅者11 (query will ask about "旅拍国家与天数" -> 0 word overlap!)
    m_iceland = store.record(room, "fact_1", "300000001", "旅者11", "攒了一年年假终于圆梦去冰岛一号公路追极光了", created=t0 + 5000.0)
    m_14d = store.record(room, "fact_2", "300000001", "旅者11", "整趟行程安排了 14天自驾 顺时针环岛震撼到失语", created=t0 + 18000.0)

    idx, _ = get_or_load_index(store, room)
    hits = [mid for mid, _ in idx.search(["旅者11在群里分别提过关于「旅拍国家与天数」的哪两项具体信息？"], limit=12)]
    assert m_iceland in hits[:8]
    assert m_14d in hits[:8]


def test_v40_exact_quoted_phrase_and_cooccurrence_precision(tmp_path: Path) -> None:
    """Quoted phrase & multi-term co-occurrence rank the exact multi-term match #1 above partial single-term hits."""
    store = MemoryStore(tmp_path / "cooc.sqlite3")
    room = "chat:group:500000001"
    t0 = 1761100000.0
    for i in range(40):
        store.record(room, f"p_{i}", "300000002", "Beta", f"今天讨论批次号常规流程检查第{i}次", created=t0 + i * 10.0)
    m_exact = store.record(room, "ex", "300000003", "Gamma", "核对出厂标定批次号 K904 温湿度数据", created=t0 + 600.0)
    idx, _ = get_or_load_index(store, room)
    hits = [mid for mid, _ in idx.search(["关于「出厂标定批次号 K904」大家怎么说？"], limit=6)]
    assert hits[0] == m_exact


def test_v40_chronological_temporal_chapters(tmp_path: Path) -> None:
    """chronological_chapters=True orders chapters oldest -> newest so state updates read in causal order."""
    store = MemoryStore(tmp_path / "chrono.sqlite3")
    room = "chat:group:500000001"
    t0 = 1761200000.0
    m_old = store.record(room, "old", "300000001", "Alpha", "我以前主力鼠标是罗技 GPW2", created=t0)
    for i in range(30):
        store.record(room, f"gap_{i}", "300000002", "Beta", f"普通日常灌水消息{i}", created=t0 + (i + 1) * 3600.0)
    m_new = store.record(room, "new", "300000001", "Alpha", "现在主力鼠标彻底换成雷蛇毒蝰 V3 Pro 了", created=t0 + 200000.0)
    idx, _ = get_or_load_index(store, room)
    # Pass newer hit first (as recency-weighted BM25 does), verify chronological_chapters sorts old before new!
    blk, added, _, _ = idx.pack_chapters([m_new, m_old], budget=3000, already_visible=set(), chronological_chapters=True)
    assert m_old in added and m_new in added
    assert blk.index("GPW2") < blk.index("毒蝰 V3 Pro")
