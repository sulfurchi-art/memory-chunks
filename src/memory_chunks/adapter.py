"""双层自注意力记忆与身份统一适配层 / Thin Native Dual-Attention Memory & Identity Backend Adapter.

What: 在原样移植的 `MemoryStore`、`DualAttentionIndex`、`DualAttentionReader`、`MemoryService` 与
      `IdentityStore` 之上提供极薄原生适配器 `DualAttentionMemoryBackend`，同时兼容 `MemoryRecallPlugin`
      (`MemoryBackend` 协议) 与 `PipelineRunner` (`ingest_message`/`close`)，并暴露完整的异步核验回忆、
      热区上下文组装、回合归档、撤回同步、群成员名录与门控全局知识库接口。
Upstream Ref: Memory Chunks `MemoryBackend` protocol + verbatim Dual-Attention memory & identity engine。
Inputs: `memory.sqlite3` 路径、`identities.sqlite3` 路径、跨群只读白名单、读者模型预设 (`deepseek-flash`/`high`) 与可注入 `llm_call`。
Outputs: 结构化回忆结论字典、热区上下文包、名册/提及提示与 `MemoryRecallPlugin` 兼容匹配列表。
"""

from __future__ import annotations

import asyncio, logging, time, uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .compat import Block, IncomingMessage, MemoryCfg, ProviderCfg, Room, StageCfg, TurnContext, User, V2Config
from .identity import IdentityStore, is_hex_openid, is_qq_number
from .index import clear_index_caches, get_or_load_index, token_estimate
from .reader import LLMCallFn, render_recall
from .service import MemoryService, RecallSession, _CRASH_FALLBACK_TEXT_RE
from .store import MemoryStore, chat_id, is_synthetic_chat

logger = logging.getLogger(__name__)
DEFAULT_READER_MODEL = "deepseek-flash"
DEFAULT_REASONING_EFFORT = "high"


def _norm_room_id(room_id: str | None) -> str:
    """Normalize a room_id into canonical `<platform>:<kind>:<id>` chat_id format."""
    raw = str(room_id or "").strip()
    if not raw:
        return "chat:room:default"
    try:
        return chat_id(raw)
    except ValueError:
        safe = raw.replace(":", "_").replace("/", "_").replace("\\", "_").replace(" ", "_")
        return chat_id(f"chat:room:{safe}")


class DualAttentionMemoryBackend:
    """Thin native adapter combining verbatim Dual-Attention MemoryService and IdentityStore."""

    name: str = "dual_attention"

    def __init__(
        self, db_path: str | Path, *, identity_db_path: str | Path | None = None,
        reader_model: str = DEFAULT_READER_MODEL, reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        main_model: str = "deepseek-chat", bot_name: str = "Assistant", bot_qq: str = "",
        cross_chat_read_allowlist: Sequence[str] = (), owner_uids: Sequence[str] = (),
        llm_call: LLMCallFn | None = None, router: Any = None, room_index: Any = None,
        hot_budget: int = 1200, cold_initial_budget: int = 4800, cold_total_budget: int = 8800,
        max_recall_rounds: int = 3, fast_first: bool = False, smart_gate: bool = True,
        mempack: bool = True, disk_cache: bool = True, kb_enabled: bool = True, kb_max_blocks: int = 3, history_window: int = 30,
    ) -> None:
        self.db_path = Path(db_path)
        if identity_db_path is not None:
            self.identity_db_path = Path(identity_db_path)
        else:
            # Fix M5: derive per-DB identity store to prevent multi-tenant leaks (keep legacy memory.sqlite3 + identities.sqlite3 compat!)
            legacy_id = self.db_path.with_name("identities.sqlite3")
            if self.db_path.name == "memory.sqlite3" and legacy_id.exists():
                self.identity_db_path = legacy_id
            else:
                self.identity_db_path = self.db_path.with_name(f"{self.db_path.stem}_identities.sqlite3")
        self.reader_model = str(reader_model or DEFAULT_READER_MODEL).strip()
        self.reasoning_effort = str(reasoning_effort or DEFAULT_REASONING_EFFORT).strip()
        self._llm_call: LLMCallFn | None = llm_call
        norm_allow = tuple(_norm_room_id(c) for c in cross_chat_read_allowlist if str(c or "").strip())
        norm_owners = tuple(str(u).strip() for u in owner_uids if str(u or "").strip())
        self.v2_config = V2Config(
            bot_name=bot_name or "Assistant", bot_qq=str(bot_qq or "").strip(),
            providers={"main": ProviderCfg(id="main", kind="gemini", model=main_model), "memory_query": ProviderCfg(id="memory_query", kind="openai_chat", model=self.reader_model, thinking_tier=self.reasoning_effort)},
            stages={"main": StageCfg(provider_id="main"), "memory_query": StageCfg(provider_id="memory_query", thinking_tier=self.reasoning_effort)},
            memory=MemoryCfg(enabled=True, db_path=str(self.db_path), cross_chat_read_allowlist=norm_allow, hot_budget=hot_budget, cold_initial_budget=cold_initial_budget, cold_total_budget=cold_total_budget, max_recall_rounds=max_recall_rounds, fast_first=bool(fast_first), smart_gate=bool(smart_gate), mempack=bool(mempack), disk_cache=bool(disk_cache), kb_enabled=kb_enabled, kb_max_blocks=kb_max_blocks, history_window=history_window, owner_uids=norm_owners),
        )
        self.store = MemoryStore(self.db_path)
        self.identity_store = IdentityStore(self.identity_db_path, bot_ids=[b for b in (bot_qq, "bot:assistant", "assistant_bot") if b])
        self.service = MemoryService(self.store, self.v2_config, router=router, cross_chat_read_allowlist=norm_allow, owner_uids=norm_owners, identity_store=self.identity_store, room_index=room_index)

    def set_llm_call(self, llm_call: LLMCallFn | None) -> None:
        """Bind or replace the async `(system_prompt, user_prompt) -> str` reader callable."""
        self._llm_call = llm_call

    def can_cross_chat(self, room_id: str) -> bool:
        """Return True iff room_id is explicitly authorized in cross_chat_read_allowlist."""
        return self.service.can_cross_chat(_norm_room_id(room_id))

    async def recall_conversation_memory(
        self, query: str, asker_uid: str = "", asker_name: str = "", room_id: str = "",
        exclude_ids: frozenset[int] | Sequence[int] = frozenset(), refresh: bool = False,
        *, orig_query: str = "", session: RecallSession | None = None, llm_call: LLMCallFn | None = None,
        fast_first: bool | None = None, smart_gate: bool | None = None,
    ) -> dict[str, Any]:
        """Run multi-round verified Dual-Attention recall with strict evidence verification."""
        chat = _norm_room_id(room_id)
        info = await asyncio.to_thread(self.store.chat_info, chat)
        st = info["settings"] if info else {}
        if not self.service.mcfg.enabled or (info and not (st.get("enabled", True) and st.get("inject", True) and st.get("agent_enabled", True))):
            return {"ok": False, "found": False, "room_id": chat, "text": "当前会话未启用长期记忆回查。", "evidence": []}
        tq, oq = str(query or "").strip(), str(orig_query or "").strip()
        if not tq and not oq:
            return {"ok": False, "found": False, "room_id": chat, "text": "请提供要核验的具体问题或实体。", "evidence": []}
        canon_uid = self.identity_store.canonicalize_uid(asker_uid) if str(asker_uid or "").strip() else ""
        eff_q, hint = (oq, tq[:120]) if (tq and oq and tq in oq and len(tq) < len(oq)) else (tq or oq, tq[:120])
        res = await self.service.query_memory(
            chat, eff_q, asker_uid=canon_uid, asker_name=str(asker_name or "").strip(),
            search_hint=hint, exclude_ids=frozenset(int(i) for i in exclude_ids),
            refresh=bool(refresh), session=session, llm_call=llm_call or self._llm_call,
            fast_first=fast_first, smart_gate=smart_gate,
        )
        # Fix H2: NEVER leak unverified res.answer into rendered handoff text OR returned dict when found=False!
        safe_miss = "在当前已检索并阅读的聊天记录片段中未见相关提及，无法确认。"
        text = render_recall(res) if res.found else safe_miss
        if not text:
            text = safe_miss
        safe_answer = res.answer if res.found else safe_miss
        return {
            "ok": True, "backend": self.name, "room_id": chat, "model": self.reader_model, "reasoning_effort": self.reasoning_effort,
            "found": res.found, "answer": safe_answer, "text": text, "evidence": res.evidence if res.found else [], "rounds": res.rounds,
            "exhausted": res.exhausted, "cross_chat": res.cross_chat, "index_ms": round(res.index_ms, 2),
            "recall_ms": round(res.recall_ms, 2), "tokens_budget_used": res.tokens_budget_used,
        }

    async def prepare_hot_context(
        self, room_id: str, *, query: str = "", asker_uid: str = "", asker_name: str = "",
        room_kind: str = "group", room_name: str = "", current_message_id: str = "",
        extra_external_ids: Sequence[str] = (), is_admin: bool = False,
    ) -> dict[str, Any]:
        """Assemble hot group/DM context, active entries, gated KB, identity roster, and recall tool spec."""
        chat = _norm_room_id(room_id)
        canon_uid = self.identity_store.canonicalize_uid(asker_uid) if str(asker_uid or "").strip() else ""
        room = Room(id=chat, kind=room_kind, name=room_name)
        sender = User(id=canon_uid or asker_uid, name=asker_name, qq_uid=canon_uid if is_qq_number(canon_uid) else "", role="owner" if is_admin else "member")
        msg = IncomingMessage(id=current_message_id, room=room, sender=sender, blocks=[Block(type="text", text=query)] if query else [], raw_text=query, extra={"external_ids": list(extra_external_ids)})
        ctx = TurnContext(turn_id=f"hot_{current_message_id or 'turn'}", message=msg, room=room, sender=sender)
        await self.service.prepare(ctx)
        hot_speakers = [str(u).strip() for u in (ctx.extra.get("hot_speaker_uids") or ()) if str(u).strip()]
        active = list(dict.fromkeys(([canon_uid] if canon_uid else []) + hot_speakers))
        roster = await asyncio.to_thread(self.identity_roster, chat, active)
        mentioned = await asyncio.to_thread(self.detect_mentioned_members, chat, query, active_uids=active, exclude_uid=canon_uid)
        return {
            "room_id": chat, "memory_context": ctx.memory_context, "kb_context": ctx.kb_context,
            "kb_ids": list(ctx.extra.get("kb_ids", ())), "history_messages": [{"role": m.role, "content": m.content} for m in ctx.history_messages],
            "exclude_ids": ctx.extra.get("memory_exclude_ids", frozenset()), "cross_chat": bool(ctx.extra.get("memory_cross_chat", False)),
            "identity_roster": roster, "mentioned_members": mentioned,
            "session": ctx.extra.get("memory_session"), "tool_spec": ctx.tools[-1] if ctx.tools else None,
        }

    async def archive_turn(
        self, room_id: str, *, message_id: str, sender_id: str, sender_name: str, user_text: str,
        assistant_text: str = "", room_kind: str = "group", room_name: str = "",
        platform: str = "chat", timestamp: float | None = None, status: str = "completed",
        alt_external_id: str = "", bot_external_id: str = "", skip_user_archive: bool = False,
        media_refs: Sequence[dict[str, Any]] = (), reply_to_id: str = "", msg_type: str = "text",
        assistant_media_refs: Sequence[dict[str, Any]] = (), assistant_msg_type: str = "text",
    ) -> None:
        """Archive user + assistant turn into memory.sqlite3 preserving media_refs and sender identity."""
        chat = _norm_room_id(room_id)
        canon_uid = self.identity_store.canonicalize_uid(sender_id) if (not skip_user_archive and str(sender_id or "").strip()) else ""
        if not skip_user_archive and canon_uid and sender_name:
            await asyncio.to_thread(self.identity_store.observe_canonical_member, canon_uid, display_name=sender_name, room_id=chat)
        if not self.service.mcfg.enabled:
            return
        eff_user, bot_ext = ("" if skip_user_archive else str(user_text or "")), str(bot_external_id or "").strip()
        refs = [] if skip_user_archive else [dict(r) for r in media_refs if isinstance(r, dict)]
        if eff_user.strip() or refs:
            eff_type = str(msg_type or "text").strip() or "text"
            if eff_type == "text" and refs:
                eff_type = str(refs[0].get("type") or refs[0].get("kind") or "image").strip() or "image"
            await asyncio.to_thread(
                self.store.record, chat, message_id, canon_uid or sender_id, sender_name or sender_id, eff_user,
                role="user", created=float(timestamp) if timestamp is not None else None, chat_name=room_name,
                source_channel=platform or "legacy", msg_type=eff_type, reply_to_ext_id=str(reply_to_id or ""),
                media_refs=refs or None, alt_external_id=str(alt_external_id or "").strip(),
            )
        arefs = [dict(r) for r in assistant_media_refs if isinstance(r, dict)]
        if status == "completed" and (assistant_text.strip() or arefs) and not _CRASH_FALLBACK_TEXT_RE.search(assistant_text):
            atype = str(assistant_msg_type or "text").strip() or "text"
            if atype == "text" and arefs:
                atype = str(arefs[0].get("type") or arefs[0].get("kind") or "image").strip() or "image"
            a_ext = bot_ext or (f"assistant:{message_id}" if str(message_id or "").strip() else f"assistant:auto:{uuid.uuid4().hex[:12]}")
            await asyncio.to_thread(
                self.store.record, chat, a_ext, "bot:assistant",
                self.v2_config.bot_name, assistant_text.strip(), role="assistant", chat_name=room_name,
                source_channel=platform or "legacy", msg_type=atype, media_refs=arefs or None,
            )

    async def archive_assistant_only(
        self, room_id: str, *, external_id: str, text: str, room_name: str = "",
        platform: str = "qq_official", timestamp: float | None = None,
        media_refs: Sequence[dict[str, Any]] = (), msg_type: str = "text",
        extra: dict[str, Any] | None = None, bypass_crash_filter: bool = True,
    ) -> dict[str, Any]:
        """Archive an operator-passthrough assistant message without touching identities or user rows."""
        chat = _norm_room_id(room_id)
        if not self.service.mcfg.enabled:
            return {"recorded": False, "frozen": False, "msg_id": None, "external_id": external_id, "warnings": ["memory_disabled"]}
        if self.store.is_frozen():
            return {"recorded": False, "frozen": True, "msg_id": None, "external_id": external_id, "warnings": ["memory_frozen"]}
        refs = [dict(r) for r in media_refs if isinstance(r, dict)]
        clean_txt = str(text or "").strip()
        if not clean_txt and not refs:
            return {"recorded": False, "frozen": False, "msg_id": None, "external_id": external_id, "warnings": ["empty_content"]}
        warnings: list[str] = []
        if clean_txt and _CRASH_FALLBACK_TEXT_RE.search(clean_txt):
            if not bypass_crash_filter:
                return {"recorded": False, "frozen": False, "msg_id": None, "external_id": external_id, "warnings": ["crash_filter_skipped"]}
            warnings.append("crash_filter_hot_hidden")
        eff_type = str(msg_type or "text").strip() or "text"
        if eff_type == "text" and refs:
            eff_type = str(refs[0].get("type") or refs[0].get("kind") or "image").strip() or "image"
        rec_extra = {**dict(extra or {}), "origin": "operator_passthrough"}
        mid = await asyncio.to_thread(
            self.store.record, chat, str(external_id or "").strip(), "bot:assistant", self.v2_config.bot_name,
            clean_txt, role="assistant", created=float(timestamp) if timestamp is not None else None,
            chat_name=room_name, source_channel=platform or "qq_official", msg_type=eff_type,
            media_refs=refs or None, extra=rec_extra,
        )
        return {"recorded": mid is not None, "frozen": self.store.is_frozen(), "msg_id": mid, "external_id": external_id, "warnings": warnings}

    def recent_messages(self, room_id: str, limit: int = 20) -> list[dict[str, Any]]:
        return self.store.recent_messages(_norm_room_id(room_id), limit=limit)

    def mark_recalled(self, room_id: str, external_id: str, *, recalled_at: float | None = None) -> bool:
        ok = self.store.mark_recalled(_norm_room_id(room_id), external_id, recalled_at=recalled_at)
        if ok: clear_index_caches()
        return ok

    def backfill_media_summary(self, room_id: str, external_id: str, summary: str) -> bool:
        """Persist lightweight multimodal summary for an archived image/card and refresh index cache."""
        ok = self.store.backfill_media_summary(_norm_room_id(room_id), external_id, summary)
        if ok: clear_index_caches()
        return ok

    def identity_roster(self, room_id: str, active_uids: Sequence[str] = ()) -> str:
        return self.service.build_room_identity_roster(_norm_room_id(room_id), active_uids)

    def detect_mentioned_members(self, room_id: str, text: str, *, active_uids: Sequence[str] = (), exclude_uid: str = "") -> str:
        return self.service.detect_mentioned_members(_norm_room_id(room_id), text, active_uids=active_uids, exclude_uid=exclude_uid)

    def retrieve_kb(self, query: str, *, is_admin: bool = False, orig_query: str = "", force: bool = False) -> dict[str, Any]:
        blocks = self.service.retrieve_knowledge_blocks(query, is_admin=is_admin, orig_query=orig_query, force=force)
        return {"blocks": blocks, "rendered": self.service.render_kb_context(blocks), "ids": [b["id"] for b in blocks]}

    def ingest_message(
        self, *, room_id: str, sender_id: str, sender_name: str, text: str, created_at: float | None = None,
        role: str = "user", message_id: str = "", reply_to_id: str = "", attachments_text: str = "",
        source_channel: str = "", alt_external_id: str = "", msg_type: str = "text",
        media_refs: Sequence[dict[str, Any]] = (), **_extra: Any,
    ) -> dict[str, Any]:
        """PipelineRunner-compatible incremental ingestion hook writing into memory.sqlite3."""
        _ = attachments_text
        chat, norm_role = _norm_room_id(room_id), ("assistant" if role == "assistant" else "user")
        src = str(source_channel or "").strip() or ("napcat_observer" if role == "observer" else "noreply")
        refs = [dict(r) for r in media_refs if isinstance(r, dict)]
        eff_type = str(msg_type or "text").strip() or "text"
        if eff_type == "text" and refs:
            eff_type = str(refs[0].get("type") or refs[0].get("kind") or "text").strip() or "text"
        canon_uid = self.identity_store.canonicalize_uid(sender_id) if (norm_role != "assistant" and sender_id) else str(sender_id or "")
        if norm_role != "assistant" and canon_uid and sender_name:
            self.identity_store.observe_canonical_member(canon_uid, display_name=sender_name, room_id=chat)
        mid = self.store.record(
            chat, message_id, canon_uid, sender_name, str(text or ""), role=norm_role, created=created_at,
            source_channel=src, msg_type=eff_type, reply_to_ext_id=reply_to_id,
            media_refs=refs or None, alt_external_id=str(alt_external_id or "").strip(),
        )
        return {"msg_id": mid, "room_id": chat}

    def _default_chat(self) -> str:
        with self.store.db(write=False) as db:
            for row in db.execute("SELECT chat FROM chats ORDER BY updated DESC").fetchall():
                if not is_synthetic_chat(row["chat"]):
                    return str(row["chat"])
        return ""

    def query(
        self, room_id: str | None, query: str, *, token_budget: int = 1200, limit: int = 6,
        speaker: str | None = None, since_ts: float | None = None, until_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        """MemoryRecallPlugin-compatible synchronous BM25/Dual-Attention search respecting cross-chat allowlist."""
        # Fix M4: NEVER fall back to another room's messages when room_id is empty!
        if not str(room_id or "").strip():
            return []
        chat = _norm_room_id(room_id)
        aliases, u2c = self.service._identity_alias_maps()
        idx, _ = get_or_load_index(self.store, chat, cross_chat=self.service.can_cross_chat(chat), identity_rev=self.service.identity_revision(), extra_aliases=aliases or None, uid_to_canon=u2c or None, disk_cache=bool(self.v2_config.memory.disk_cache))
        sp = str(speaker or "").strip()
        exp_uid = self.identity_store.canonicalize_uid(sp) if (sp and (is_qq_number(sp) or is_hex_openid(sp))) else ""
        eff_q = f"{sp} {query}".strip() if (sp and not exp_uid) else str(query or "").strip()
        if not eff_q and not exp_uid:
            return []
        matches, used_tok = [], 0
        for mid, score in idx.search([eff_q] if eff_q else [""], explicit_uid=exp_uid, limit=max(1, int(limit) * 4)):
            msg = idx.msg_by_id.get(mid)
            if msg is None or msg.get("recalled"):
                continue
            ts = float(msg["created"])
            if (since_ts is not None and ts < float(since_ts)) or (until_ts is not None and ts > float(until_ts)):
                continue
            cost = token_estimate(f"{msg['name']} {msg['text']}")
            if matches and used_tok + cost > max(200, int(token_budget)):
                break
            matches.append({"id": mid, "room_id": msg["orig_chat"], "message_id": msg["external_id"], "sender_id": msg["uid"], "sender_name": msg["name"], "role": msg["role"], "text": msg["text"], "created_at": ts, "score": round(float(score), 4)})
            used_tok += cost
            if len(matches) >= max(1, int(limit)):
                break
        return matches

    def stats(self) -> dict[str, Any]:
        """Return memory store, index cache, identity revision, and reader preset telemetry."""
        return {"backend": self.name, "reader_model": self.reader_model, "reasoning_effort": self.reasoning_effort, "identity_revision": self.identity_store.revision, **self.service.stats()}

    def close(self) -> None:
        """No-op lifecycle hook (SQLite stores manage per-transaction connections cleanly)."""
        logger.debug("DualAttentionMemoryBackend closed (%s)", self.db_path.name)


__all__ = ["DEFAULT_READER_MODEL", "DEFAULT_REASONING_EFFORT", "DualAttentionMemoryBackend"]
