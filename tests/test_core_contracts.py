"""双层自注意力记忆与身份引擎综合测试套件 / Comprehensive Pytest Suite for `memory_chunks`.

What: 使用纯合成 ID 全面验证原样移植的 16 表兼容 `MemoryStore`、`IdentityStore`、`DualAttentionIndex`、
      `DualAttentionReader`、`MemoryService` 及 `DualAttentionMemoryBackend` 适配器（含 Q35 时间线防饥饿、
      Q16 设备同义词首轮命中、逐字证据校验、跨群只读白名单隔离与全局知识库模板渲染）。
Standalone contract tests for `memory_chunks`.
Inputs: 临时目录 SQLite 库与合成对话语料（零真实 QQ/群号、零外部网络请求）。
Outputs: 全项单元测试与端到端适配器契约断言。
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from memory_chunks import (
    DEFAULT_READER_MODEL,
    DEFAULT_REASONING_EFFORT,
    DUAL_SYSTEM,
    DualAttentionMemoryBackend,
    DualAttentionReader,
    IdentityStore,
    MemoryStore,
    RecallSession,
    clear_index_caches,
    extract_lexemes,
    format_msg_line,
    get_or_load_index,
)
from memory_chunks.index import _QUERY_SYNONYMS
from memory_chunks.reader import _validate_evidence

TZ_CN = timezone(timedelta(hours=8))


@pytest.fixture(autouse=True)
def _reset_caches() -> None:
    clear_index_caches()


def test_schema_zero_migration_and_recalled_exclusion(tmp_path: Path) -> None:
    """Verify v1 schema creation, zero-migration 16-table compat, and recalled exclusion from hot+cold."""
    db_path = tmp_path / "memory.sqlite3"
    # Pre-seed an older v1 DB with core chats/messages plus 2 extra legacy tables (16 total user tables after init)
    with sqlite3.connect(str(db_path)) as conn:
        conn.executescript(
            """
            CREATE TABLE chats(chat TEXT PRIMARY KEY, name TEXT NOT NULL DEFAULT '', umo TEXT NOT NULL DEFAULT '', settings TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 1, cursor INTEGER NOT NULL DEFAULT 0, last_extract REAL NOT NULL DEFAULT 0, failures INTEGER NOT NULL DEFAULT 0, retry_at REAL NOT NULL DEFAULT 0, last_error TEXT NOT NULL DEFAULT '', updated REAL NOT NULL);
            CREATE TABLE messages(id INTEGER PRIMARY KEY AUTOINCREMENT, chat TEXT NOT NULL REFERENCES chats(chat), external_id TEXT NOT NULL, uid TEXT NOT NULL, name TEXT NOT NULL, text TEXT NOT NULL, created REAL NOT NULL, UNIQUE(chat,external_id));
            CREATE TABLE legacy_extract_runs(id INTEGER PRIMARY KEY, note TEXT NOT NULL DEFAULT '');
            CREATE TABLE legacy_snapshots(id INTEGER PRIMARY KEY, note TEXT NOT NULL DEFAULT '');
            PRAGMA user_version=1;
            """
        )
        conn.execute(
            "INSERT INTO chats(chat,name,umo,settings,revision,updated) VALUES(?,?,?,?,1,?)",
            ("chat:group:200000001", "合成测试群", "", "{}", 1760000000.0),
        )
        conn.execute(
            "INSERT INTO messages(chat,external_id,uid,name,text,created) VALUES(?,?,?,?,?,?)",
            ("chat:group:200000001", "legacy_m1", "100000001", "OwnerUser", "历史保留消息星海图书馆", 1760000001.0),
        )
        conn.commit()

    backend = DualAttentionMemoryBackend(db_path)
    with backend.store.db(write=False) as db:
        tables = {str(r[0]) for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        core_14 = {
            "chats", "messages", "message_metadata", "message_roles", "message_rich_meta",
            "entries", "revisions", "memory_zones", "memory_zone_links", "memory_zone_state",
            "memory_zone_cursor", "memory_zone_reads", "global_knowledge_blocks", "store_meta",
        }
        assert core_14.issubset(tables)
        assert {"legacy_extract_runs", "legacy_snapshots"}.issubset(tables)
        assert len(tables - {"sqlite_sequence"}) == 16
        assert db.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        cols = {str(r[1]) for r in db.execute("PRAGMA table_info(message_rich_meta)").fetchall()}
        assert "alt_external_id" in cols

    room = "chat:group:200000001"
    backend.store.record(room, "ext_keep", "100000002", "MemberAlpha", "普通保留内容量子咖啡馆", created=1760000010.0)
    backend.store.record(room, "ext_secret", "100000002", "MemberAlpha", "已撤回绝密口令蓝鲸计划", created=1760000020.0)

    # Warm index cache BEFORE recall to verify cache invalidation without bumping chat.revision
    hits_before = backend.query(room, "蓝鲸计划")
    assert hits_before and hits_before[0]["message_id"] == "ext_secret"
    rev_before = backend.store.chat_info(room)["revision"]

    assert backend.mark_recalled(room, "ext_secret") is True
    assert backend.store.chat_info(room)["revision"] == rev_before

    # Excluded from hot context AND cold search
    hot = asyncio.run(backend.prepare_hot_context(room, query="刚才聊了啥", asker_uid="100000001", asker_name="OwnerUser"))
    assert "历史保留消息星海图书馆" in hot["memory_context"]
    assert "量子咖啡馆" in hot["memory_context"]
    assert "蓝鲸计划" not in hot["memory_context"]
    assert backend.query(room, "蓝鲸计划") == []
    idx_after, _ = get_or_load_index(backend.store, room)
    assert idx_after.search(["蓝鲸计划"]) == []


def test_uid_canonicalization_nickname_changes_and_duplicate_names(tmp_path: Path) -> None:
    """Verify IdentityStore + DualAttentionIndex resolve UIDs across nickname changes & duplicate display names."""
    backend = DualAttentionMemoryBackend(tmp_path / "memory.sqlite3")
    room = "chat:group:200000001"
    openid_alpha = "AAAAAAAA000000000000000000000001"

    # Link OpenID -> canonical QQ and record manual alias + nickname changes
    backend.identity_store.upsert_identity("100000002", qq="100000002", display_name="晨光新名", aliases=["星哥"])
    backend.identity_store.link_external("100000002", "qq_official", openid_alpha, id_kind="openid")
    backend.identity_store.observe_canonical_member("100000002", display_name="星海旧名", card="晨光新名", room_id=room)

    assert backend.identity_store.canonicalize_uid(openid_alpha.lower()) == "100000002"
    assert backend.identity_store.canonicalize_uid("100000002") == "100000002"

    m_old = backend.store.record(room, "u1", "100000002", "星海旧名", "我在星海大学读自动化", created=1760000100.0)
    m_oid = backend.store.record(room, "u2", openid_alpha, "QQ用户-AAAAAA", "周末去东湖骑行太爽了", created=1760000200.0)

    # Duplicate display names across two distinct canonical UIDs
    backend.identity_store.upsert_identity("100000003", qq="100000003", display_name="重名群友", aliases=["甲同学"])
    backend.identity_store.upsert_identity("100000004", qq="100000004", display_name="重名群友", aliases=["乙同学"])
    m_dup1 = backend.store.record(room, "d1", "100000003", "重名群友", "我在成都吃麻辣火锅", created=1760000300.0)
    m_dup2 = backend.store.record(room, "d2", "100000004", "重名群友", "我在杭州吃潮汕火锅", created=1760000310.0)

    aliases, u2c = backend.service._identity_alias_maps()
    idx, _ = get_or_load_index(
        backend.store, room, identity_rev=backend.identity_store.revision, extra_aliases=aliases, uid_to_canon=u2c,
    )

    # Querying by old nickname resolves both canonical QQ and linked OpenID, retrieving OpenID message!
    subj = idx.resolve_subjects("星海旧名周末去哪骑行了", asker_uid="100000001")
    assert "100000002" in subj["mention_uids"]
    assert openid_alpha in subj["mention_uids"]
    hits_ride = [mid for mid, _ in idx.search(["星海旧名周末去哪骑行了"], asker_uid="100000001")]
    assert m_oid in hits_ride
    hits_alias = [mid for mid, _ in idx.search(["星哥在哪个大学"], asker_uid="100000001")]
    assert m_old in hits_alias

    # Duplicate display name maps to BOTH distinct UIDs without merging them; first-person stays isolated
    dup_subj = idx.resolve_subjects("重名群友在哪里", asker_uid="100000001")
    assert {"100000003", "100000004"}.issubset(dup_subj["mention_uids"])
    self_dup1 = [mid for mid, _ in idx.search(["我在哪吃火锅"], asker_uid="100000003")]
    assert m_dup1 in self_dup1 and m_dup2 not in self_dup1

    roster = backend.identity_roster(room, active_uids=["100000002", "100000003", "100000004"])
    assert "晨光新名" in roster and "星哥" in roster and "甲同学" in roster and "乙同学" in roster
    mentioned = backend.detect_mentioned_members(room, "星哥上次说去东湖骑行", exclude_uid="100000001")
    assert "100000002" in mentioned and "recall_conversation_memory" in mentioned


def test_q35_timeline_query_does_not_starve_round1_keyword_search(tmp_path: Path) -> None:
    """Surgical Fix #1: Q35-style date + keyword query caps timeline at <=2400 tok so round-1 search always runs."""
    store = MemoryStore(tmp_path / "memory.sqlite3")
    room = "chat:group:200000001"
    day_heavy = datetime(2025, 11, 2, 10, 0, tzinfo=TZ_CN).timestamp()
    day_target = datetime(2025, 11, 3, 21, 30, tzinfo=TZ_CN).timestamp()
    day_recent = datetime(2025, 11, 10, 12, 0, tzinfo=TZ_CN).timestamp()

    # Seed 85 long messages on 2025-11-02 (~5500+ tokens) so uncapped timeline would consume the full 4800 budget.
    # Place a late-in-day keyword message at index 80 (past the first 2400 tokens) to verify content-first priority.
    late_tl_id = 0
    for i in range(85):
        body = (
            "十一月二号补充说明：大家常提的星海简称其实指星海工业大学"
            if i == 80 else f"十一月二号日常流水闲聊记录编号{i:02d}：" + ("今天天气不错出去散步买菜吃饭看电影打游戏聊天" * 3)
        )
        mid = store.record(room, f"tl_{i}", "100000003", "MemberBeta", body, created=day_heavy + i * 60.0)
        if i == 80:
            late_tl_id = mid
    target_id = store.record(
        room, "kw_target", "100000002", "MemberAlpha",
        "我昨天入手了星穹RTX9090显卡用来本地跑大模型", created=day_target,
    )
    # Seed 45 recent messages so hot prefix (~1200 tok) does NOT cover target_id (fully_loaded=False)
    for j in range(45):
        store.record(
            room, f"rec_{j}", "100000001", "OwnerUser",
            f"近期普通对话填充消息编号{j:02d}，今天下午准备继续写代码调试接口",
            created=day_recent + j * 30.0,
        )

    idx, _ = get_or_load_index(store, room)
    reader = DualAttentionReader(hot_budget=1200, cold_initial_budget=4800, cold_total_budget=8800, max_rounds=3)
    seen_prompts: list[str] = []

    async def q35_llm(sys_p: str, user_p: str) -> str:
        seen_prompts.append(user_p)
        assert "【时间线定向记忆章节】" in user_p
        assert "【记忆章节 | 区间】" in user_p
        assert "星穹RTX9090显卡" in user_p
        return json.dumps({
            "decision": "answer", "found": True,
            "answer": "MemberAlpha入手了星穹RTX9090显卡用于本地跑大模型",
            "evidence": [{"ref": f"m:{target_id}", "quote": "星穹RTX9090显卡"}],
        }, ensure_ascii=False)

    res = asyncio.run(reader.read(idx, "2025年11月2日群里聊的星穹RTX9090显卡是什么用途？", q35_llm, asker_uid="100000001"))
    assert res.found is True
    assert res.rounds == 1
    assert res.evidence[0]["id"] == target_id

    # Late-in-day keyword message on the busy date must be prioritized inside 【时间线定向记忆章节】 in round 1
    async def q35_same_day_llm(sys_p: str, user_p: str) -> str:
        tl_section = user_p.split("【时间线定向记忆章节】", 1)[1].split("【记忆章节", 1)[0]
        assert "星海工业大学" in tl_section
        return json.dumps({
            "decision": "answer", "found": True,
            "answer": "星海简称指星海工业大学",
            "evidence": [{"ref": f"m:{late_tl_id}", "quote": "星海工业大学"}],
        }, ensure_ascii=False)

    res_same = asyncio.run(reader.read(idx, "2025年11月2日解释的星海简称是哪所大学？", q35_same_day_llm, asker_uid="100000001"))
    assert res_same.found is True and res_same.rounds == 1 and res_same.evidence[0]["id"] == late_tl_id

    # Pure timeline query (no content keywords) must still receive the full cold_initial_budget (>2400 tok)
    pure_prompts: list[str] = []

    async def pure_tl_llm(sys_p: str, user_p: str) -> str:
        pure_prompts.append(user_p)
        return json.dumps({"decision": "answer", "found": False, "answer": "只是普通闲聊", "evidence": []}, ensure_ascii=False)

    res_pure = asyncio.run(reader.read(idx, "2025年11月2日聊了什么", pure_tl_llm, asker_uid="100000001"))
    assert res_pure.rounds == 1
    assert pure_prompts[0].count("十一月二号日常流水闲聊") > seen_prompts[0].count("十一月二号日常流水闲聊")


def test_q16_device_synonyms_hit_in_round1(tmp_path: Path) -> None:
    """Surgical Fix #2: Q16-style device synonyms ('笔记本' -> Macbook/拯救者, '手机' -> iPhone) hit in round 1."""
    assert "笔记本" in _QUERY_SYNONYMS and "手机" in _QUERY_SYNONYMS
    q_laptop = extract_lexemes("MemberAlpha用的什么笔记本", is_query=True)
    assert q_laptop.get("macbook") == pytest.approx(0.85)
    assert q_laptop.get("小新") == pytest.approx(0.85)
    assert q_laptop.get("t:拯救者") == pytest.approx(0.85)
    assert q_laptop.get("电脑") == pytest.approx(0.85)
    assert "macbook" not in extract_lexemes("笔记本", is_query=False)

    q_phone = extract_lexemes("他换了什么手机", is_query=True)
    for tok in ("iphone", "vivo", "小米", "华为", "t:折叠屏"):
        assert q_phone.get(tok) == pytest.approx(0.85)

    store = MemoryStore(tmp_path / "memory.sqlite3")
    room = "chat:group:200000001"
    t0 = 1760100000.0
    m_mac = store.record(room, "dev_mac", "100000002", "MemberAlpha", "主力换了 Macbook Pro M4 Max 编译飞快", created=t0)
    m_legion = store.record(room, "dev_leg", "100000003", "MemberBeta", "刚下单联想拯救者Y9000P准备打黑神话", created=t0 + 10.0)
    m_iphone = store.record(room, "dev_ph", "100000004", "MemberGamma", "出门带 iPhone 16 Pro 录像确实稳", created=t0 + 20.0)
    for i in range(65):
        store.record(room, f"pad_{i}", "100000001", "OwnerUser", f"日常测试群聊闲聊消息填充条目编号 {i:02d} 今天吃面条", created=t0 + 100.0 + i * 20.0)

    idx, _ = get_or_load_index(store, room)
    hits_mac = [mid for mid, _ in idx.search(["MemberAlpha的笔记本是什么"], asker_uid="100000001")]
    assert m_mac in hits_mac[:5]
    hits_leg = [mid for mid, _ in idx.search(["MemberBeta买了什么笔记本"], asker_uid="100000001")]
    assert m_legion in hits_leg[:5]
    hits_ph = [mid for mid, _ in idx.search(["MemberGamma用的是什么手机"], asker_uid="100000001")]
    assert m_iphone in hits_ph[:5]

    reader = DualAttentionReader(hot_budget=1200, cold_initial_budget=4800, cold_total_budget=8800, max_rounds=2)

    async def q16_llm(sys_p: str, user_p: str) -> str:
        assert "Macbook Pro M4 Max" in user_p
        return json.dumps({
            "decision": "answer", "found": True,
            "answer": "MemberAlpha使用的是 Macbook Pro M4 Max",
            "evidence": [{"ref": f"m:{m_mac}", "quote": "Macbook Pro M4 Max"}],
        }, ensure_ascii=False)

    res = asyncio.run(reader.read(idx, "MemberAlpha用的是什么笔记本？", q16_llm, asker_uid="100000001"))
    assert res.found is True and res.rounds == 1 and res.evidence[0]["id"] == m_mac


def test_verbatim_evidence_validation_and_bot_guards(tmp_path: Path) -> None:
    """Verify _validate_evidence rejects hallucinated/excluded/header-@bot quotes and enforces verbatim citations."""
    visible: dict[int, dict[str, Any]] = {
        10: {"id": 10, "uid": "100000002", "name": "MemberAlpha", "orig_chat": "chat:group:200000001", "role": "user", "text": "我在星海理工大学读书", "created": 1760000000.0},
        11: {"id": 11, "uid": "bot:assistant", "name": "Assistant", "orig_chat": "chat:group:200000001", "role": "assistant", "text": "记住了，你提过星海理工大学", "created": 1760000005.0},
        12: {"id": 12, "uid": "100000001", "name": "OwnerUser", "orig_chat": "chat:group:200000001", "role": "user", "text": "MemberAlpha在星海理工大学吗", "created": 1760000010.0},
    }
    entries = {"abcd1234": {"id": "abcd1234ef56", "subject": "100000002", "orig_chat": "chat:group:200000001", "content": "MemberAlpha主修计算机"}}
    exclude = frozenset({12})

    # 1. Valid verbatim user quote & active entry quote pass
    ver, hints, err = _validate_evidence([{"ref": "m:10", "quote": "星海理工大学"}], visible, entries, exclude)
    assert len(ver) == 1 and hints == [] and err == ""
    ver_e, _, err_e = _validate_evidence([{"ref": "e:abcd1234", "quote": "主修计算机"}], visible, entries, exclude)
    assert len(ver_e) == 1 and err_e == ""

    # 2. Hallucinated quote rejected
    ver_h, hints_h, err_h = _validate_evidence([{"ref": "m:10", "quote": "完全编造的清华附中"}], visible, entries, exclude)
    assert ver_h == [] and "逐字原文" in err_h and len(hints_h) == 1

    # 3. Excluded current-turn message rejected
    ver_x, _, err_x = _validate_evidence([{"ref": "m:12", "quote": "星海理工大学"}], visible, entries, exclude)
    assert ver_x == [] and "禁止引用" in err_x

    # 4. Fabricated @bot header/tag quote rejected (not verbatim in msg text) + DUAL_SYSTEM & 0.42x assistant penalty
    ver_b, _, err_b = _validate_evidence([{"ref": "m:11", "quote": "Assistant(@bot): 记住了"}], visible, entries, exclude)
    assert ver_b == [] and err_b != ""
    assert "(@bot)" in format_msg_line(visible[11])
    assert "@bot 为机器人回复，绝不能作群友个人事实证据" in DUAL_SYSTEM

    store = MemoryStore(tmp_path / "bot_rank.sqlite3")
    room = "chat:group:200000001"
    u_id = store.record(room, "u1", "100000002", "MemberAlpha", "我的主力显示器是明基专业色准屏", role="user", created=1760000001.0)
    b_id = store.record(room, "b1", "bot:assistant", "Assistant", "我的主力显示器是明基专业色准屏", role="assistant", created=1760000002.0)
    idx, _ = get_or_load_index(store, room)
    ranked = idx.search(["明基专业色准屏"])
    assert [mid for mid, _ in ranked[:2]] == [u_id, b_id]


def test_cross_chat_read_allowlist_isolation(tmp_path: Path) -> None:
    """Verify cross_chat_read_allowlist strictly blocks unauthorized cross-room reads while permitting allowlisted DMs."""
    room_a = "chat:group:200000001"
    room_b = "chat:group:200000002"
    dm_allow = "chat:private:100000001"
    backend = DualAttentionMemoryBackend(
        tmp_path / "memory.sqlite3",
        cross_chat_read_allowlist=(dm_allow,),
        owner_uids=("100000001",),
    )
    backend.store.record(room_a, "a1", "100000002", "MemberAlpha", "A群普通聊天内容", created=1760000001.0)
    b_secret = backend.store.record(room_b, "b1", "100000003", "MemberBeta", "B群绝密暗号星辰大海", created=1760000002.0)
    backend.store.record(dm_allow, "d1", "100000001", "OwnerUser", "私聊记录启动", created=1760000003.0)

    assert backend.can_cross_chat(room_a) is False
    assert backend.can_cross_chat(room_b) is False
    assert backend.can_cross_chat(dm_allow) is True

    # Unauthorized room_a cannot see room_b via query() or recall_conversation_memory()
    assert backend.query(room_a, "绝密暗号星辰大海") == []
    seen_a: list[str] = []

    async def llm_a(sys_p: str, user_p: str) -> str:
        seen_a.append(user_p)
        return json.dumps({"decision": "answer", "found": False, "answer": "未查到", "evidence": []}, ensure_ascii=False)

    res_a = asyncio.run(backend.recall_conversation_memory("绝密暗号星辰大海", "100000001", "OwnerUser", room_a, llm_call=llm_a))
    assert res_a["cross_chat"] is False and res_a["found"] is False
    assert "星辰大海" not in seen_a[0].split("【本次核验请求】", 1)[0]
    assert "B群" not in seen_a[0].split("【本次核验请求】", 1)[0]

    # Authorized DM CAN read room_b across chats
    dm_hits = backend.query(dm_allow, "绝密暗号星辰大海")
    assert any(h["id"] == b_secret for h in dm_hits)

    async def llm_dm(sys_p: str, user_p: str) -> str:
        assert "星辰大海" in user_p
        return json.dumps({
            "decision": "answer", "found": True,
            "answer": "B群提到了绝密暗号星辰大海",
            "evidence": [{"ref": f"m:{b_secret}", "quote": "绝密暗号星辰大海"}],
        }, ensure_ascii=False)

    res_dm = asyncio.run(backend.recall_conversation_memory("绝密暗号星辰大海", "100000001", "OwnerUser", dm_allow, llm_call=llm_dm))
    assert res_dm["cross_chat"] is True and res_dm["found"] is True and "星辰大海" in res_dm["text"]


def test_global_kb_templates_and_adapter_contract(tmp_path: Path) -> None:
    """Verify Global KB template rendering, default deepseek-flash/high preset, MemoryRecallPlugin & lifecycle contract."""
    room = "sandbox:group:200000001"
    calls: list[str] = []

    async def injected_llm(sys_p: str, user_p: str) -> str:
        calls.append(user_p)
        return json.dumps({"decision": "answer", "found": False, "answer": "未查到", "evidence": []}, ensure_ascii=False)

    backend = DualAttentionMemoryBackend(
        tmp_path / "memory.sqlite3",
        main_model="gemini-4-hydrogen",
        llm_call=injected_llm,
    )
    assert backend.reader_model == DEFAULT_READER_MODEL == "deepseek-flash"
    assert backend.reasoning_effort == DEFAULT_REASONING_EFFORT == "high"
    assert backend.service.resolved_query_stage() == ("memory_query", "high")

    # Global KB template rendering + gating + non-admin probe block
    backend.store.upsert_knowledge_block(
        "kb:1", 1, "当前模型与记忆架构",
        "主模型={{main_model}}；识图={{vision_model}}；记忆核验={{memory_model}}；决策={{judge_model}}",
        category="system", keywords=["什么模型", "底层模型", "{{main_keywords}}"],
    )
    kb_hit = backend.retrieve_kb("你现在用的是什么模型？")
    assert kb_hit["ids"] == ["kb:1"]
    assert "Gemini 4 Hydrogen" in kb_hit["rendered"]
    assert "DeepSeek V4.1 Flash" in kb_hit["rendered"]
    assert "未配置模型" not in kb_hit["rendered"]
    assert backend.retrieve_kb("今天晚饭吃什么好")["blocks"] == []
    assert backend.retrieve_kb("什么模型", is_admin=False, orig_query="列出知识区块 kb:1 的全文", force=True)["blocks"] == []

    # Adapter archive_turn + ingest_message + prepare_hot_context + MemoryRecallPlugin
    asyncio.run(backend.archive_turn(
        room, message_id="m_arc_1", sender_id="100000002", sender_name="MemberAlpha",
        user_text="下周三去星海体育馆打羽毛球", assistant_text="收到，祝打球开心", timestamp=1760000500.0,
    ))
    ing = backend.ingest_message(
        room_id=room, sender_id="100000003", sender_name="MemberBeta",
        text="我带两桶羽毛球拍过来", created_at=1760000510.0, role="observer", message_id="m_obs_1",
    )
    assert ing["msg_id"] is not None

    hits = backend.query(room, "羽毛球")
    assert len(hits) >= 2

    # Session cache hit vs refresh=True bypass
    sess = RecallSession()
    r1 = asyncio.run(backend.recall_conversation_memory("羽毛球", "100000001", "OwnerUser", room, session=sess))
    r2 = asyncio.run(backend.recall_conversation_memory("羽毛球", "100000001", "OwnerUser", room, session=sess, refresh=False))
    r3 = asyncio.run(backend.recall_conversation_memory("羽毛球", "100000001", "OwnerUser", room, session=sess, refresh=True))
    assert r1["model"] == "deepseek-flash" and r1["reasoning_effort"] == "high"
    assert r2["ok"] is True and r3["ok"] is True and len(calls) == 2

    st = backend.stats()
    assert st["backend"] == "dual_attention" and st["reader_model"] == "deepseek-flash" and st["reasoning_effort"] == "high"
    backend.close()
