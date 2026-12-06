"""Targeted regression tests for V4.5 polish upgrades (short-msg dedup, dual-channel salience fusion,
composite topic label zero-posting guard, Smart Gate v2 date preamble handling, compact tail packing)."""
from __future__ import annotations

from pathlib import Path
import pytest

from memory_chunks import DualAttentionReader, MemoryStore, clear_index_caches, get_or_load_index


@pytest.fixture(autouse=True)
def _clear() -> None:
    clear_index_caches()


def test_v45_short_chatter_dedup_and_salience_fusion(tmp_path: Path) -> None:
    """20 repeated 16-char chatter messages mentioning '机械键盘' MUST NOT bury the unique factual message 'Wooting 60HE+'."""
    store = MemoryStore(tmp_path / "dedup45.sqlite3")
    room = "chat:group:600000001"
    t0 = 1762000000.0
    for i in range(40):
        store.record(room, f"ch_{i}", "300000001", "水冷漏液", "机械键盘润完轴手感像换了一把新的", created=t0 + i * 60.0)
    for i in range(80):
        store.record(room, f"bg_{i}", "300000002", "Beta", f"今天晚上排位打得挺顺第{i}把", created=t0 + 5000.0 + i * 30.0)
    m_real = store.record(room, "real_kb", "300000001", "水冷漏液", "打瓦换了磁轴 Wooting 60HE+，急停触发灵敏得离谱", created=t0 + 1200.0)

    idx, _ = get_or_load_index(store, room)
    hits = [mid for mid, _ in idx.search(["水冷漏液在群里提到自己的机械键盘是什么？"], limit=10)]
    chatter_cnt = sum(1 for mid in hits if "润完轴" in idx.msg_by_id[mid]["text"])
    assert chatter_cnt <= 1
    assert m_real in hits[:3]


def test_v45_composite_topic_label_never_triggers_false_zero_posting(tmp_path: Path) -> None:
    """Composite quoted topic labels like 「外设与桌搭」 or 「兼职与时薪」 MUST NOT fire Round-1 zero-posting receipt."""
    store = MemoryStore(tmp_path / "comp.sqlite3")
    room = "chat:group:600000001"
    t0 = 1762100000.0
    for i in range(40):
        store.record(room, f"m_{i}", "300000001", "Alpha", f"平时日常闲聊第{i}条今天天气不错", created=t0 + i * 30.0)
    store.record(room, "f1", "300000001", "Alpha", "书房换了张乐歌E5电动升降桌", created=t0 + 2000.0)
    idx, _ = get_or_load_index(store, room)
    z_comp, ok_comp = idx.diagnose_zero_postings("Alpha在群里分别提过关于「外设与桌搭」的哪两项具体信息？")
    assert z_comp == [] and ok_comp is True
    # Concrete non-existent entity on an existence query STILL fires cleanly!
    z_real, ok_real = idx.diagnose_zero_postings("群里有人聊过购买「卫星激光通信终端」吗？")
    assert "卫星激光通信终端" in z_real and ok_real is False


def test_v45_smart_gate_v2_date_preamble_stays_fast() -> None:
    """Single-date single-fact query ('2025年9月10日那天，X关于Y说了什么') should NOT be misclassified as multi-clause."""
    q = "2025年9月10日那天，时钟树在群里关于固件发布说了什么具体内容？"
    subj = {"ambiguous_aliases": [], "matched_aliases": ["时钟树"]}
    assert DualAttentionReader.should_use_fast_round1(
        q, subj, has_tl=True, r1_scored=[(1, 15.0)], has_zero_receipt=False
    ) is True
    # True dual-event query still escalates to high!
    q_dual = "时钟树在群里分别提过关于「工位与电脑」的哪两项具体信息？"
    assert DualAttentionReader.should_use_fast_round1(
        q_dual, subj, has_tl=False, r1_scored=[(1, 15.0)], has_zero_receipt=False
    ) is False


def test_v45_compact_tail_chapters_fit_many_distinct_hits(tmp_path: Path) -> None:
    """Progressive compact window (before=1, after=2 for rank>=7) fits >=10 distinct scattered chapters within 4800 tok."""
    store = MemoryStore(tmp_path / "compact.sqlite3")
    room = "chat:group:600000001"
    t0 = 1762200000.0
    targets = []
    for ch in range(12):
        for k in range(12):
            mid = store.record(room, f"c{ch}_{k}", "300000001", "Alpha", f"章节{ch}消息{k}日常讨论内容测试记录一二三四五六七八", created=t0 + (ch * 20 + k) * 60.0)
            if k == 5:
                targets.append(mid)
    idx, _ = get_or_load_index(store, room)
    _, added, _, _ = idx.pack_chapters(targets, budget=4800, already_visible=set())
    hit_cnt = sum(1 for t in targets if t in added)
    assert hit_cnt >= 10
