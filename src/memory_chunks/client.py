"""Plug-and-play high-level `MemoryChunks` facade over the verbatim V4.6 Smart engine."""

from __future__ import annotations

import asyncio
from pathlib import Path
import time
import uuid
from typing import Any, Iterable, Sequence

from .adapter import DualAttentionMemoryBackend, _norm_room_id
from .identity import is_qq_number
from .index import get_or_load_index
from .providers import OpenAICompatProvider
from .reader import LLMCallFn
from .service import RecallSession


class MemoryChunks:
    """Five-line plug-and-play interface for group-chat & multi-turn memory recall.

    Wraps `DualAttentionMemoryBackend` (V4.6 Smart: BM25 + <=30s Burst + Directed @Mention
    + Two-Stage Skeleton Packing + L0 Solid Disk Cache + L1 MemPack Lossless Codec + Smart Gate).

    Example:
        >>> mem = MemoryChunks("chat.sqlite3", api_key="...", model="deepseek-chat")
        >>> mem.ingest("chat:group:1001", uid="10001", name="Alice", text="Switched GPU to RTX 4080 Super")
        >>> res = mem.recall_sync("chat:group:1001", "What GPU does Alice use?")
    """

    def __init__(
        self,
        db_path: str | Path,
        *,
        identity_db_path: str | Path | None = None,
        llm_call: LLMCallFn | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        extra_headers: dict[str, str] | None = None,
        mempack: bool = True,
        disk_cache: bool = True,
        fast_first: bool = True,
        smart_gate: bool = True,
        reasoning_effort: str = "high",
        bot_name: str = "Assistant",
        bot_uid: str = "",
        cross_chat_allowlist: Sequence[str] = (),
        owner_uids: Sequence[str] = (),
        hot_budget: int = 1200,
        cold_initial_budget: int = 4800,
        cold_total_budget: int = 8800,
        max_rounds: int = 3,
    ) -> None:
        self.provider: OpenAICompatProvider | None = llm_call if isinstance(llm_call, OpenAICompatProvider) else None
        if llm_call is None and (api_key or base_url or model):
            self.provider = OpenAICompatProvider(
                api_key=api_key,
                base_url=base_url,
                model=model,
                extra_headers=extra_headers,
                default_reasoning_effort=reasoning_effort,
            )
            llm_call = self.provider

        self.fast_first = bool(fast_first)
        self.smart_gate = bool(smart_gate)
        self.backend = DualAttentionMemoryBackend(
            db_path,
            identity_db_path=identity_db_path,
            llm_call=llm_call,
            reader_model=model or "deepseek-chat",
            reasoning_effort=reasoning_effort,
            bot_name=bot_name,
            bot_qq=bot_uid,
            cross_chat_read_allowlist=cross_chat_allowlist,
            owner_uids=owner_uids,
            hot_budget=hot_budget,
            cold_initial_budget=cold_initial_budget,
            cold_total_budget=cold_total_budget,
            max_recall_rounds=max_rounds,
            fast_first=self.fast_first,
            smart_gate=self.smart_gate,
            mempack=mempack,
            disk_cache=disk_cache,
        )

    def __enter__(self) -> "MemoryChunks":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        self.backend.close()

    def ingest(
        self,
        chat_id: str,
        *,
        uid: str,
        name: str,
        text: str,
        message_id: str | None = None,
        created_at: float | None = None,
        role: str = "user",
        reply_to_id: str = "",
        reply_preview: str = "",
        media_summary: str = "",
        msg_type: str = "text",
        sender_card: str = "",
        mentions: list[Any] | None = None,
    ) -> int | None:
        """Record a single message and return its internal integer `m:ID`."""
        norm_chat = _norm_room_id(chat_id)
        ext_id = str(message_id or f"msg_{uuid.uuid4().hex[:12]}")
        ts = float(created_at if created_at is not None else time.time())
        norm_role = "assistant" if role == "assistant" else "user"
        extra = {"media_summary": media_summary.strip()[:300]} if media_summary.strip() else None
        mid = self.backend.store.record(
            norm_chat,
            ext_id,
            str(uid),
            str(name),
            str(text),
            created=ts,
            role=norm_role,
            sender_card=sender_card,
            reply_to_ext_id=reply_to_id,
            reply_preview=reply_preview,
            mentions=mentions,
            msg_type=msg_type,
            extra=extra,
        )
        if norm_role == "user":
            self.backend.identity_store.observe_canonical_member(
                str(uid),
                display_name=str(name),
                card=sender_card,
                room_id=norm_chat,
            )
        return mid

    def ingest_batch(self, chat_id: str, messages: Iterable[dict[str, Any]]) -> list[int]:
        """Batch-record message dicts (`uid`, `name`, `text`, plus optional metadata)."""
        return [
            self.ingest(
                chat_id,
                uid=str(m["uid"]),
                name=str(m.get("name") or m["uid"]),
                text=str(m["text"]),
                message_id=m.get("message_id"),
                created_at=m.get("created_at"),
                role=str(m.get("role") or "user"),
                reply_to_id=str(m.get("reply_to_id") or ""),
                reply_preview=str(m.get("reply_preview") or ""),
                media_summary=str(m.get("media_summary") or ""),
                msg_type=str(m.get("msg_type") or "text"),
                sender_card=str(m.get("sender_card") or ""),
                mentions=m.get("mentions"),
            )
            for m in messages
        ]

    def backfill_media_summary(
        self,
        chat_id: str,
        summary: str,
        *,
        message_id: str = "",
        msg_id: int | None = None,
    ) -> bool:
        """Attach or update a VLM/OCR summary on an existing image/media message (zero schema migration)."""
        ext_id = str(message_id or "").strip()
        if not ext_id and msg_id is not None:
            with self.backend.store.db(write=False) as db:
                row = db.execute(
                    "SELECT external_id FROM messages WHERE id=? AND chat=?",
                    (int(msg_id), _norm_room_id(chat_id)),
                ).fetchone()
                if row is not None:
                    ext_id = str(row["external_id"])
        if not ext_id:
            return False
        return self.backend.backfill_media_summary(chat_id, ext_id, summary)

    def mark_recalled(self, chat_id: str, message_id: str) -> bool:
        """Mark a message as recalled/deleted so it is excluded from hot and cold retrieval."""
        return self.backend.mark_recalled(chat_id, message_id)

    def link_identity(
        self,
        canonical_uid: str,
        *,
        display_name: str | None = None,
        aliases: Sequence[str] | None = None,
        external_ids: Sequence[tuple[str, str]] = (),
    ) -> None:
        """Register aliases or link external platform IDs `(platform, external_uid)` to a canonical UID.

        Parameters left as `None` preserve existing stored values (Fix H7).
        """
        cid = str(canonical_uid or "").strip()
        if not cid:
            raise ValueError("canonical_uid is required")
        if display_name is not None or aliases is not None or not external_ids:
            self.backend.identity_store.upsert_identity(
                cid,
                qq=cid if is_qq_number(cid) else None,
                display_name=display_name,
                aliases=list(aliases) if aliases is not None else None,
            )
        for platform, ext_uid in external_ids:
            self.backend.identity_store.link_external(cid, platform, ext_uid)

    def search(
        self,
        chat_id: str,
        query: str,
        *,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Run zero-LLM lexical + Burst + directed-edge search and return top message hits."""
        return self.backend.query(chat_id, query, limit=limit)

    def pack_context(
        self,
        chat_id: str,
        query: str,
        *,
        budget: int = 2400,
        asker_uid: str = "",
        use_mempack: bool | None = None,
    ) -> dict[str, Any]:
        """Retrieve and pack lossless memory chapters (offline, 0 LLM calls) ready for any prompt."""
        norm_chat = _norm_room_id(chat_id)
        aliases, u2c = self.backend.service._identity_alias_maps()
        idx, load_ms = get_or_load_index(
            self.backend.store,
            norm_chat,
            identity_rev=self.backend.identity_store.revision,
            extra_aliases=aliases,
            uid_to_canon=u2c,
            disk_cache=self.backend.v2_config.memory.disk_cache,
        )
        ranked = idx.search([query], asker_uid=asker_uid, limit=24)
        hit_ids = [mid for mid, _ in ranked]
        mp = self.backend.v2_config.memory.mempack if use_mempack is None else bool(use_mempack)
        text, added, tok_used, zones = idx.pack_chapters(
            hit_ids,
            budget=budget,
            already_visible=set(),
            use_mempack=mp,
        )
        return {
            "context": text,
            "message_ids": sorted(added.keys()),
            "token_estimate": tok_used,
            "index_load_ms": round(load_ms, 2),
            "zones_touched": len(zones),
            "mempack": mp,
        }

    async def recall(
        self,
        chat_id: str,
        query: str,
        *,
        asker_uid: str = "",
        asker_name: str = "",
        llm_call: LLMCallFn | None = None,
        session: RecallSession | None = None,
        refresh: bool = False,
        fast_first: bool | None = None,
        smart_gate: bool | None = None,
    ) -> dict[str, Any]:
        """Run full Dual-Attention multi-round recall with verbatim evidence verification."""
        fn = llm_call or self.backend._llm_call
        if fn is None:
            raise ValueError(
                "No LLM configured. Pass `api_key=...` or `llm_call=...` to MemoryChunks(), "
                "or use `search()` / `pack_context()` for offline zero-LLM retrieval."
            )
        ff = self.fast_first if fast_first is None else bool(fast_first)
        sg = self.smart_gate if smart_gate is None else bool(smart_gate)
        return await self.backend.recall_conversation_memory(
            query,
            asker_uid,
            asker_name,
            chat_id,
            llm_call=fn,
            session=session,
            refresh=refresh,
            fast_first=ff,
            smart_gate=sg,
        )

    def recall_sync(
        self,
        chat_id: str,
        query: str,
        *,
        asker_uid: str = "",
        asker_name: str = "",
        llm_call: LLMCallFn | None = None,
        session: RecallSession | None = None,
        refresh: bool = False,
        fast_first: bool | None = None,
        smart_gate: bool | None = None,
    ) -> dict[str, Any]:
        """Synchronous convenience wrapper around `await recall(...)`.

        Raises `RuntimeError` if called from inside a running asyncio event loop
        (use `await mem.recall(...)` instead to avoid blocking the loop).
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                self.recall(
                    chat_id,
                    query,
                    asker_uid=asker_uid,
                    asker_name=asker_name,
                    llm_call=llm_call,
                    session=session,
                    refresh=refresh,
                    fast_first=fast_first,
                    smart_gate=smart_gate,
                )
            )
        raise RuntimeError(
            "recall_sync() cannot be called inside a running asyncio event loop "
            "(it would block the event loop); use `await mem.recall(...)` instead."
        )

    def stats(self) -> dict[str, Any]:
        st = self.backend.stats()
        if self.provider is not None:
            st["provider_usage"] = {
                "calls": self.provider.usage.calls,
                "prompt_tokens": self.provider.usage.prompt_tokens,
                "completion_tokens": self.provider.usage.completion_tokens,
                "total_tokens": self.provider.usage.total_tokens,
                "cache_hit_tokens": self.provider.usage.cache_hit_tokens,
                "reasoning_tokens": self.provider.usage.reasoning_tokens,
            }
        return st
