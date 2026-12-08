"""MemoryService: Hot Attention context, alternating DM history, Identity roster, recall tool, and gated Global KB."""
from __future__ import annotations

import asyncio, re, uuid
from typing import Any, Sequence

from .compat import LLMMessage, LLMRequest, MemoryCfg, ToolCall, ToolSpec, TurnContext, V2Config
from .index import _BASE_INDEX_CACHE, _CN_STOP_BIGRAMS, _CN_STOP_CHARS, _ZONE_TOKEN_CACHE, _escape_user_body, _safe_display_label, _valid_alias, clean_display_name, get_or_load_index
from .reader import DualAttentionReader, LLMCallFn, RecallResult, render_recall
from .store import Conflict, MemoryStore, is_synthetic_chat

_KB_QUERY_RE = re.compile(
    r"(?:什么|哪个|哪款|啥)模型|你(?:现在)?(?:是|用的?|跑的?|底层)?.{0,6}模型|底模|主模型|多模型|识图模型|决策模型"
    r"|你.{0,6}(?:是不是|是|用|跑).{0,4}(?:本地\s*qwen|qwen|deepseek|gemini|gpt|本地模型)"
    r"|整体架构|系统架构|自身原理|运行原理|怎么(?:运行|工作|实现|部署|接入)|运行环境|技术栈"
    r"|知识库|知识区块|记忆系统|记忆区块|双层(?:记忆|注意力)|热区|冷记忆|长期记忆|短期记忆"
    r"|hermes|astrbot|napcat|onebot|插件源码|管理台|控制台|8787|8788|j编号|trace"
    r"|管理员命令|指令目录|命令白名单|管理员权限|耳语|whisper|群规|运行自检|群聊参与"
    r"|token\s*(?:用量|消耗|多少)|用了多少\s*token|剩余额度|虚拟电脑|语音合成|反向搜图|图库下载|生图通道"
    r"|自我介绍|介绍一?下你自己|你(?:到底)?是谁|你(?:现在|目前)?(?:的)?(?:运行)?状态"
    r"|你.{0,6}(?:能|会|可以|支不支持|支持|能不能|会不会|可不可以).{0,6}(?:做|干)(?:什么|啥|嘛)|你(?:现在)?(?:能|会|可以)(?:干嘛|做啥)|你都有(?:什么|啥|哪些)(?:功能|能力|本事)"
    r"|你.{0,6}(?:能|会|可以|支不支持|支持|能不能|会不会|可不可以|怎么|咋).{0,6}(?:画图|生图|绘图|唱歌|唱首歌|翻唱|发语音|语音|查价格|比价|搜图|搜番|找番|图片出处|溯源|发表情|用?表情包|表情库|联网|搜网|搜索|查资料|读网页|生视频|生成视频|文生视频|图生视频|查记忆|记(?:住|得)?以前|回忆|看图|读图|识图|用电脑)"
    r"|你.{0,6}(?:能|会|可以|支不支持|支持|能不能|会不会|可不可以|怎么|咋).{0,6}(?:看|读|识别|处理|解析).{0,6}(?:图片|文件|附件|音频|视频)"
    r"|你.{0,8}(?:为什?么|为啥).{0,8}(?:不回|没回|插话|没看见|报错|失败|卡住|很慢|这么慢|超时|崩溃)"
    r"|(?:刚才|刚刚)?.{0,4}(?:回复|你).{0,6}(?:报错|崩溃|失败|没回|卡住|延迟|耗时|怎么这么慢|超时)", re.I,
)
_KB_PROBE_RE = re.compile(
    r"(?:列出|打印|导出|查看|展示|给我看|发一下|念一遍|全文|完整内容).{0,14}(?:知识库|知识区块|kb[:：\s]?\d*|系统提示词|隐藏规则|内部配置)"
    r"|(?:kb:\d+|global_knowledge_blocks|read_knowledge_blocks)", re.I,
)
_CRASH_FALLBACK_TEXT_RE = re.compile(
    r"^(?:抱歉[，,]?\s*刚才处理消息时出了点问题|刚才(?:连接|请求|调用)(?:超时|失败|异常)|系统繁忙[，,]?\s*请稍后再试)|\[(?:错误兜底|系统兜底)\]", re.I,
)
_PURE_STICKER_RE = re.compile(
    r"^(?:[\s\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]|\[(?:动画表情|QQ表情|表情包?|sticker|emoji|face)[^\]]*\]|\[CQ:face,[^\]]*\])+$", re.I,
)
_MODEL_TPL_RE = re.compile(r"\{\{([a-zA-Z0-9_]+)\}\}")
_KB_INTENT_EXPANSIONS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"画图|生图|绘图"), ("画图原理", "绘图", "生图通道")),
    (re.compile(r"记住|记得|聊过|记忆"), ("长期记忆", "记忆检索原理", "原文记录")),
    (re.compile(r"不回|没回|插话"), ("为什么不回", "主动说话", "群聊参与")),
    (re.compile(r"自我介绍|介绍一?下你自己|你是谁|干嘛|做啥|做什么|什么功能|哪些能力"), ("统一社交身份", "当前能力", "现在能做什么")),
    (re.compile(r"token|额度|用量", re.I), ("token用量", "运行自检", "剩余额度")),
    (re.compile(r"报错|崩溃|失败|延迟|好慢|这么慢"), ("回复崩溃", "错误兜底", "运行自检")),
)
_MEDIA_TAG_MAP = {"image": "[图片]", "audio": "[语音]", "voice": "[语音]", "record": "[语音]", "video": "[视频]"}


def is_explicit_kb_probe(text: str) -> bool: return bool(_KB_PROBE_RE.search(str(text or "")))

def _kb_tokens(text: str) -> set[str]:
    low = str(text or "").lower()
    out = {t for t in re.findall(r"[a-z0-9][a-z0-9_.\-+]*", low) if len(t) >= 2}
    for run in re.findall(r"[\u4e00-\u9fff]+", low):
        out.update(bg for i in range(len(run) - 1) if (bg := run[i : i + 2]) not in _CN_STOP_BIGRAMS and not (bg[0] in _CN_STOP_CHARS and bg[1] in _CN_STOP_CHARS))
    return out

def _describe_model(pid: str, model: str = "") -> dict[str, Any]:
    raw = str(model or (pid.split("/", 1)[1] if "/" in pid else pid) or "").strip(); low = raw.lower()
    if not pid and not raw: return {"name": "", "keywords": []}
    if "deepseek" in low or pid.startswith("deepseek/"):
        nm = "DeepSeek V4.1 Flash" if "flash" in low else f"DeepSeek ({raw})"
        return {"name": nm, "keywords": list(dict.fromkeys([nm, "DeepSeek", "DS", raw]))}
    parts = [p for p in re.split(r"[-_]+", raw) if p]
    if "gemini" in low:
        pretty = " ".join(p.upper() if p.lower() in ("pro", "ultra") else p.capitalize() for p in parts)
        short = f"Gemini {parts[1]}" if len(parts) >= 2 else "Gemini"
        return {"name": f"{pretty} ({raw})" if pretty.lower() != low else pretty, "keywords": list(dict.fromkeys([pretty, short, "Gemini", raw]))}
    if "gpt-" in low:
        head = f"GPT-{parts[1]}" if len(parts) >= 2 else "GPT"
        pretty = f"{head} {' '.join(p.capitalize() for p in parts[2:])}".strip()
        return {"name": f"{pretty} ({raw})" if pretty.lower() != low else pretty, "keywords": list(dict.fromkeys([pretty, head, "GPT", raw]))}
    if "qwen" in low:
        pretty = " ".join(p.upper() if re.fullmatch(r"\d+[bBmM]", p) else p.capitalize() for p in parts)
        return {"name": f"{pretty} ({raw})" if pretty.lower() != low else pretty, "keywords": list(dict.fromkeys([pretty, "Qwen", raw]))}
    return {"name": raw or pid, "keywords": [raw or pid]}

def build_kb_template_vars(config: V2Config | None) -> dict[str, Any]:
    """Build runtime `{{template}}` vars (Fix M-P1-4: never '未配置模型' or decision hijack)."""
    if config is None:
        return {"main_model": "主模型", "vision_model": "主模型", "judge_model": "未单独配置（直通主模型）", "memory_model": "记忆模型", "main_keywords": [], "vision_keywords": [], "judge_keywords": [], "judge_status_suffix": "", "vision_handoff_tail": ""}
    def _s(name: str) -> dict[str, Any]:
        if not (st := config.stages.get(name)) or not st.provider_id: return {"name": "", "keywords": []}
        m = config.providers[st.provider_id].model if st.provider_id in config.providers else ""
        return {"name": st.provider_id, "keywords": [st.provider_id]} if (name == "main" and "decision" in m.lower()) else _describe_model(st.provider_id, m)
    mi = _s("main"); vi = _s("vision") if _s("vision")["name"] else mi
    ji = _s("judge") if config.memory.judge_enabled else {"name": "", "keywords": []}
    memi = _s("memory_query") if _s("memory_query")["name"] else mi
    return {"main_model": mi["name"] or "主模型", "main_keywords": mi["keywords"], "vision_model": vi["name"] or mi["name"] or "主模型", "vision_keywords": vi["keywords"], "judge_model": ji["name"] or "未单独配置（直通主模型）", "judge_keywords": ji["keywords"] if ji["name"] else [], "judge_status_suffix": "" if ji["name"] else "（当前直通主模型）", "memory_model": memi["name"] or mi["name"] or "记忆模型", "vision_handoff_tail": "" if (mi["name"] and vi["name"] == mi["name"]) else "，随后将视觉理解结果交给主回复模型。"}

def _render_kb(raw: str, tvars: dict[str, Any]) -> str:
    return _MODEL_TPL_RE.sub(lambda m: "、".join(tvars[m[1]]) if isinstance(tvars.get(m[1]), list) else str(tvars.get(m[1], "")), raw)

def _media_tags(media_refs: Sequence[Any] = (), image_urls: Sequence[str] = (), media_ids: Sequence[str] = (), file_refs: Sequence[Any] = (), msg_type: str = "") -> list[str]:
    tags: list[str] = ["[图片]"] if (image_urls or media_ids) else []
    for ref in (*media_refs, *file_refs):
        if not isinstance(ref, dict): continue
        tp, fn = str(ref.get("type") or ref.get("kind") or "").lower(), str(ref.get("filename") or "").strip()
        tag = (f"[文件: {fn[:32]}]" if fn else "[文件]") if tp == "file" else _MEDIA_TAG_MAP.get(tp, "")
        if tag and tag not in tags: tags.append(tag)
    mt = str(msg_type or "").lower()
    mtag = "[文件]" if (mt == "file" and not any(t.startswith("[文件") for t in tags)) else _MEDIA_TAG_MAP.get(mt, "")
    if mtag and mtag not in tags: tags.append(mtag)
    return tags

_LINE_BREAK_RE = re.compile(r"(?:\r\n|\r|\n|\u2028|\u2029)+")


def _flat_line(s: str) -> str:
    return _LINE_BREAK_RE.sub(" / ", str(s or "")).strip()


def _format_rec_text(rec: dict[str, Any]) -> str:
    txt, rp = str(rec.get("text") or "").strip(), _flat_line(rec.get("reply_preview") or "")
    if rp and "[引用" not in txt: txt = f"[引用: {rp[:60]}] {txt}".strip()
    extras = [t for t in rec.get("media_tags", ()) if t[:3] not in txt]
    return f"{txt} {' '.join(extras)}".strip() if extras else txt


class RecallSession:
    """Per-turn recall cache keyed by full entity + model + thinking tuple (Fix M-P2-12)."""
    def __init__(self) -> None: self._cache: dict[tuple[Any, ...], RecallResult] = {}
    def get(self, key: tuple[Any, ...]) -> RecallResult | None: return self._cache.get(key)
    def put(self, key: tuple[Any, ...], result: RecallResult) -> None: self._cache[key] = result


class MemoryService:
    """Unified Memory & Knowledge subsystem for Memory Chunks."""

    def __init__(self, store: MemoryStore, config: V2Config | None = None, router: Any = None, *, cross_chat_read_allowlist: tuple[str, ...] | list[str] | None = None, owner_uids: tuple[str, ...] | list[str] | None = None, identity_rev_fn: Any = None, identity_store: Any = None, room_index: Any = None) -> None:
        self.store, self.config, self.router = store, config, router
        self.identity_store, self.room_index, self._identity_rev_fn = identity_store, room_index, identity_rev_fn
        self._id_cache: tuple[int, dict[str, tuple[str, ...]], dict[str, str]] | None = None
        self._roster_cache: dict[str, tuple[tuple[Any, ...], list[tuple[str, str, list[str], list[str], str]]]] = {}
        self.mcfg = config.memory if config is not None else MemoryCfg()
        allow = cross_chat_read_allowlist if cross_chat_read_allowlist is not None else self.mcfg.cross_chat_read_allowlist
        owners = owner_uids if owner_uids is not None else self.mcfg.owner_uids
        self.cross_chat_allowlist = frozenset(str(c).strip() for c in allow if str(c).strip())
        self.owner_uids = frozenset(str(u).strip() for u in owners if str(u).strip())
        self.reader = DualAttentionReader(hot_budget=self.mcfg.hot_budget, cold_initial_budget=self.mcfg.cold_initial_budget, cold_total_budget=self.mcfg.cold_total_budget, max_rounds=self.mcfg.max_recall_rounds)

    def can_cross_chat(self, chat: str) -> bool:
        return str(chat or "").strip() in self.cross_chat_allowlist

    def identity_revision(self) -> int:
        try:
            return int(self._identity_rev_fn()) if callable(self._identity_rev_fn) else int(getattr(self.identity_store, "revision", 0))
        except Exception:
            return 0

    def _identity_alias_maps(self) -> tuple[dict[str, tuple[str, ...]], dict[str, str]]:
        if self.identity_store is None or not hasattr(self.identity_store, "snapshot_uid_maps"): return {}, {}
        rev = self.identity_revision()
        if self._id_cache is not None and self._id_cache[0] == rev: return self._id_cache[1], self._id_cache[2]
        try:
            u2c, profs = self.identity_store.snapshot_uid_maps()
            aliases = {cid: tuple(p.all_names()) for cid, p in profs.items() if hasattr(p, "all_names") and p.all_names()}
            self._id_cache = (rev, aliases, dict(u2c)); return aliases, dict(u2c)
        except Exception:
            return {}, {}

    def _room_members(self, room_id: str, active_uids: Sequence[str] = ()) -> list[tuple[str, str, list[str], list[str], str]]:
        """Cached room members from MemoryStore + IdentityStore (cross-chat aware, cold-boot safe)."""
        cross = self.can_cross_chat(room_id)
        ckey = (self.store.db_key, room_id, cross, self.prefetch_version_key(room_id), self.identity_revision())
        u2c, profs = {}, {}
        if self.identity_store is not None and hasattr(self.identity_store, "snapshot_uid_maps"):
            try: u2c, profs = self.identity_store.snapshot_uid_maps()
            except Exception: pass
        if (hit := self._roster_cache.get(room_id)) is not None and hit[0] == ckey:
            base = hit[1]
        else:
            by_cid: dict[str, tuple[str, list[str], list[str], str]] = {}
            db_ok = False
            try:
                sql = ("SELECT m.uid,m.name,COUNT(*) cnt FROM messages m LEFT JOIN message_roles r ON r.message_id=m.id WHERE m.chat NOT LIKE 'selfverify_%' AND m.chat NOT LIKE '%_selfverify_%' AND TRIM(m.uid)!='' AND m.uid NOT LIKE 'bot:%' AND COALESCE(r.role,'user')!='assistant' GROUP BY m.uid,m.name ORDER BY cnt DESC LIMIT 120" if cross else "SELECT m.uid,m.name,COUNT(*) cnt FROM messages m LEFT JOIN message_roles r ON r.message_id=m.id WHERE m.chat=? AND TRIM(m.uid)!='' AND m.uid NOT LIKE 'bot:%' AND COALESCE(r.role,'user')!='assistant' GROUP BY m.uid,m.name ORDER BY cnt DESC LIMIT 120")
                with self.store.db(write=False) as db:
                    rows = db.execute(sql, () if cross else (room_id,)).fetchall()
                for r in rows:
                    ru, nm = str(r["uid"] or "").strip(), clean_display_name(str(r["name"] or ""))
                    cid = u2c.get(ru) or (u2c.get(ru.upper()) if ru.isascii() else None) or ru
                    if not cid or (self.config and cid == self.config.bot_qq): continue
                    if cid in by_cid:
                        dn, ma, ob, _ = by_cid[cid]
                        if nm and nm != dn and nm not in ma and nm not in ob: ob.append(nm)
                    else:
                        p = profs.get(cid)
                        dn = (str(getattr(p, "display_name", "") or "").strip() if p else "") or nm or cid
                        qq = (str(getattr(p, "qq", "") or "").strip() if p else "") or (cid if cid.isdigit() else "")
                        ma = [s for a in (getattr(p, "manual_aliases", ()) if p else ()) if (s := str(a).strip()) and s != dn]
                        ob = [s for a in (*(getattr(p, "observed_names", ()) if p else ()), *([nm] if nm else [])) if (s := str(a).strip()) and s != dn and s not in ma]
                        by_cid[cid] = (dn, list(dict.fromkeys(ma)), list(dict.fromkeys(ob)), qq)
                db_ok = True
            except Exception:
                pass
            base = sorted(((cid, *vals) for cid, vals in list(by_cid.items())[:48]), key=lambda x: x[0])
            if db_ok:
                if len(self._roster_cache) >= 64:
                    self._roster_cache.pop(next(iter(self._roster_cache)))
                self._roster_cache[room_id] = (ckey, base)
        if not active_uids and (self.room_index is None or not hasattr(self.room_index, "lines")): return base
        seen = {x[0] for x in base}; extra: list[tuple[str, str, list[str], list[str], str]] = []
        uids = [*(str(u).strip() for u in active_uids if str(u).strip()), *(str(ln.uid).strip() for ln in (self.room_index.lines(room_id) if self.room_index and hasattr(self.room_index, "lines") else ()) if getattr(ln, "role", "user") != "assistant" and str(getattr(ln, "uid", "") or "").strip())]
        for ru in dict.fromkeys(uids):
            cid = u2c.get(ru) or (u2c.get(ru.upper()) if ru.isascii() else None) or ru
            if cid in seen or (p := profs.get(cid)) is None: continue
            dn, qq = str(getattr(p, "display_name", "") or "").strip() or cid, str(getattr(p, "qq", "") or "").strip()
            ma = [s for a in (getattr(p, "manual_aliases", ()) or ()) if (s := str(a).strip()) and s != dn]
            ob = [s for a in (getattr(p, "observed_names", ()) or ()) if (s := str(a).strip()) and s != dn and s not in ma]
            seen.add(cid); extra.append((cid, dn, ma, ob, qq))
        return sorted((*base, *extra), key=lambda x: x[0]) if extra else base

    def build_room_identity_roster(self, room_id: str, active_uids: Sequence[str] = ()) -> str:
        """Slim alias roster restricted to active/relevant UIDs when provided (cold members covered by detect_mentioned_members)."""
        keep_cids: set[str] | None = None
        raw_active = [str(u).strip() for u in active_uids if str(u).strip()]
        if raw_active:
            _, u2c = self._identity_alias_maps()
            keep_cids = {u2c.get(u) or (u2c.get(u.upper()) if u.isascii() else None) or u for u in raw_active}
        rows: list[str] = []
        for cid, dname, manual, observed, qq in self._room_members(room_id, active_uids)[:48]:
            if keep_cids is not None and cid not in keep_cids and (not qq or qq not in keep_cids):
                continue
            if not manual and not observed and (qq and cid == qq): continue
            parts = ([f"别名：{'/'.join(manual[:4])}"] if manual else []) + ([f"曾用名：{'/'.join(observed[:3])}"] if observed else []) + [f"QQ:{qq}" if qq else f"UID:{cid}"]
            rows.append(f"- {dname}（{'；'.join(parts)}）")
            if len(rows) >= 32:
                break
        return ("【本群已知成员名录（同QQ/UID为同一人）】\n" + "\n".join(rows)) if rows else ""

    def detect_mentioned_members(self, room_id: str, text: str, *, active_uids: Sequence[str] = (), exclude_uid: str = "") -> str:
        """Tier-3 volatile disambiguation hint when user text mentions a real group member (prevents Web Search hijack)."""
        raw = str(text or "").strip()
        if not raw: return ""
        low, ex_u = raw.lower(), str(exclude_uid or "").strip()
        cands: list[tuple[int, str, str, str, tuple[str, ...]]] = []
        for cid, dname, manual, observed, qq in self._room_members(room_id, active_uids):
            if ex_u and ex_u in (cid, qq): continue
            all_nms = tuple(dict.fromkeys([dname, *manual, *observed]))
            for nm in all_nms:
                if _valid_alias(nm, allow_numeric_full=True):
                    alts = tuple(a for a in all_nms if a and a != nm)[:3]
                    cands.append((len(nm), nm, cid, qq, alts))
        cands.sort(key=lambda x: x[0], reverse=True)
        hits: list[str] = []; seen_cids: set[str] = set()
        for _, nm, cid, qq, alts in cands:
            if cid in seen_cids: continue
            nl = nm.lower()
            matched = bool(re.search(rf"(?<![a-z0-9]){re.escape(nl)}(?![a-z0-9])", low)) if nl.isascii() else (nl in low)
            if matched:
                seen_cids.add(cid)
                id_tag = f"QQ:{qq}" if qq else f"UID:{cid}"
                alt_tag = f"又名：{'/'.join(alts[:2])}；" if alts else ""
                hits.append(f"「{nm}」({alt_tag}{id_tag})")
                if len(hits) >= 4: break
        if not hits: return ""
        return f"【本轮提及本群成员】{'、'.join(hits)} 是本群真实群友（非外部品牌/机构）。若问题涉及其过往言行、特定日期活动或群内经历，必须优先调用 recall_conversation_memory 检索群聊记录，禁止用联网搜索冒充群友记录！"

    def resolved_query_stage(self) -> tuple[str, str]:
        """Return (provider_id, thinking_tier) for `memory_query` — NEVER hardcoded 'low' (Fix M-P1-5)."""
        if self.config is None or (st := self.config.stages.get("memory_query") or self.config.stages.get("main")) is None:
            return ("memory_query", "medium")
        pcfg = self.config.providers.get(st.provider_id)
        return (st.provider_id, str(st.thinking_tier or (pcfg.thinking_tier if pcfg else "") or "medium").strip())

    def prefetch_version_key(self, chat: str) -> tuple[int, ...]:
        """Stable version key including content_rev so recalls/backfills invalidate caches reliably."""
        crev = self.store.content_rev()
        if self.can_cross_chat(chat):
            total_rev, chat_cnt, _, _ = self.store.all_chats_version(chat); return (total_rev, crev, chat_cnt)
        rev, _, zcnt = self.store.snapshot_version(chat); return (rev, crev, zcnt)

    def recall_tool_spec(self, chat: str) -> ToolSpec:
        """Dynamic tool spec: allows cross-chat on allowlist, ZERO real member names (Fix M-P1-5)."""
        desc = "回忆并核验历史聊天记录与已确认档案。当前会话已获跨会话只读授权，可跨所有已授权群聊与私聊历史检索查证。" if self.can_cross_chat(chat) else "回忆当前会话已确认档案，并按设置自主查证当前会话原始聊天记录。仅限当前会话，不能查询其他会话。"
        return ToolSpec(name="recall_conversation_memory", description=desc, parameters={"type": "object", "properties": {"query": {"type": "string", "description": "完整的核验问题与关键词（须保留具体要问的属性或事件，例如'某成员提到的学校、设备或过往约定'，不要只填人名）"}, "refresh": {"type": "boolean", "description": "已有结果需重新核验时为true；否则相同问题可复用本轮已核验结果"}}, "required": ["query"]})

    def retrieve_knowledge_blocks(self, query: str, *, is_admin: bool = False, orig_query: str = "", force: bool = False) -> list[dict[str, Any]]:
        """Gated Global KB retrieval — high self/capability recall + 0% false positives on casual chat."""
        src = str(orig_query or query or "")
        if not self.mcfg.kb_enabled or int(self.mcfg.kb_max_blocks) <= 0 or (not is_admin and is_explicit_kb_probe(src)) or (not force and not _KB_QUERY_RE.search(src)) or not (blocks := self.store.load_knowledge_blocks()):
            return []
        tvars, q_low, q_toks, scored = build_kb_template_vars(self.config), str(query or "").lower(), _kb_tokens(query), []
        for pat, extras in _KB_INTENT_EXPANSIONS:
            if pat.search(src): q_toks.update(*(t for ex in extras for t in (_kb_tokens(ex),)))
        for blk in blocks:
            title, content, kws = _render_kb(blk["title"], tvars), _render_kb(blk["content"], tvars), []
            for rkw in blk["keywords"]:
                if (mt := _MODEL_TPL_RE.fullmatch(rkw.strip())) and isinstance(tvars.get(mt[1]), list): kws.extend(str(x) for x in tvars[mt[1]] if str(x).strip())
                elif (rk := _render_kb(rkw, tvars).strip()): kws.append(rk)
            exact = sum(8.0 for kw in kws if ((re.search(rf"(?<![a-z0-9_]){re.escape(kw.lower())}(?![a-z0-9_])", q_low) is not None) if kw.isascii() else (kw.lower() in q_low)))
            kw_toks = set().union(*(_kb_tokens(kw) for kw in kws)) if kws else set()
            sc = exact + 2.5 * len(q_toks & kw_toks) + 3.5 * len(q_toks & _kb_tokens(title)) + min(4.5, 1.5 * len(q_toks & _kb_tokens(content)))
            if sc >= 6.0: scored.append((sc, {**blk, "title": title, "content": content, "keywords": kws}))
        scored.sort(key=lambda x: (x[0], -x[1]["no"]), reverse=True)
        return [b for _, b in scored[: max(1, int(self.mcfg.kb_max_blocks))]]

    def render_kb_context(self, blocks: list[dict[str, Any]]) -> str:
        return ("【系统知识区块（仅在回答自身原理/配置/规则时参考）】\n" + "\n\n".join(f"[{b['id']} {b['title']}]\n{b['content']}" for b in blocks)) if blocks else ""

    def _collect_recent_records(self, chat: str, cur_ext_ids: set[str], limit: int = 64) -> tuple[list[dict[str, Any]], set[int]]:
        """Merge SQLite recent rows + RoomIndex hot lines, deduping by external_id/alt_external_id (IQ-P0-1/8)."""
        rows, alt_by_id, exclude_ids = self.store.recent_messages(chat, max(limit, 56)), {}, set()
        with self.store.db(write=False) as db:
            if rows:
                ids = [int(m["id"]) for m in rows]; qm = ",".join("?" * len(ids))
                alt_by_id = {int(r["message_id"]): str(r["alt"]).strip() for r in db.execute(f"SELECT message_id,COALESCE(alt_external_id,'') AS alt FROM message_rich_meta WHERE message_id IN ({qm}) AND alt_external_id!=''", ids).fetchall()}
            if cur_ext_ids:
                cl = sorted(cur_ext_ids); qm = ",".join("?" * len(cl))
                exclude_ids = {int(r["id"]) for r in db.execute(f"SELECT m.id FROM messages m LEFT JOIN message_rich_meta rm ON rm.message_id=m.id WHERE m.chat=? AND (m.external_id IN ({qm}) OR (rm.alt_external_id!='' AND rm.alt_external_id IN ({qm})))", (chat, *cl, *cl)).fetchall()}
        recs, by_ext = [], {}
        for m in rows:
            mid = int(m["id"]); eids = {x for x in (str(m["external_id"] or "").strip(), alt_by_id.get(mid, "")) if x}
            if mid in exclude_ids or (eids & cur_ext_ids): exclude_ids.add(mid); continue
            rec = {"id": mid, "ext_ids": eids, "uid": str(m["uid"] or ""), "who": str(m["name"] or m["uid"] or ""), "text": str(m["text"] or ""), "role": "assistant" if m["role"] == "assistant" else "user", "ts": float(m["created"] or 0.0), "recalled": bool(m.get("recalled")), "reply_preview": str(m.get("reply_preview") or ""), "media_tags": _media_tags(media_refs=m.get("media_refs") or (), msg_type=str(m.get("msg_type") or ""))}
            recs.append(rec)
            for e in eids: by_ext[e] = rec
        if self.room_index is not None and hasattr(self.room_index, "lines"):
            for ln in self.room_index.lines(chat):
                ex = ln.extra if isinstance(getattr(ln, "extra", None), dict) else {}
                if ex.get("is_error_fallback"): continue
                l_eids = {str(x).strip() for x in (getattr(ln, "msg_id", ""), *(ex.get("external_ids") or ())) if str(x or "").strip()}
                if l_eids & cur_ext_ids: continue
                l_tags = _media_tags(image_urls=getattr(ln, "image_urls", ()) or (), media_ids=getattr(ln, "media_ids", ()) or (), file_refs=getattr(ln, "file_refs", ()) or (), msg_type=str(ex.get("msg_type") or ""))
                l_rec = bool(getattr(ln, "recalled", False) or ex.get("recalled"))
                if (hit := next((by_ext[e] for e in l_eids if e in by_ext), None)) is not None:
                    hit["recalled"] |= l_rec; hit["ext_ids"].update(l_eids)
                    if not hit["reply_preview"] and ex.get("reply_preview"): hit["reply_preview"] = str(ex["reply_preview"])
                    hit["media_tags"].extend(t for t in l_tags if t not in hit["media_tags"])
                    if not hit["text"] and getattr(ln, "text", ""): hit["text"] = str(ln.text)
                else:
                    rec = {"id": 0, "ext_ids": l_eids, "uid": str(getattr(ln, "uid", "") or ""), "who": str(getattr(ln, "who", "") or getattr(ln, "uid", "") or ""), "text": str(getattr(ln, "text", "") or ""), "role": "assistant" if getattr(ln, "role", "user") == "assistant" else "user", "ts": float(getattr(ln, "ts", 0.0) or 0.0), "recalled": l_rec, "reply_preview": str(ex.get("reply_preview") or ""), "media_tags": l_tags}
                    recs.append(rec)
                    for e in l_eids: by_ext[e] = rec
        clean = [r for r in recs if not r["recalled"] and not (r["role"] == "assistant" and _CRASH_FALLBACK_TEXT_RE.search(r["text"])) and _format_rec_text(r)]
        clean.sort(key=lambda r: (r["ts"], r["id"]))
        return clean, exclude_ids

    def _format_group_hot_context(self, records: list[dict[str, Any]], *, max_msgs: int = 56, max_chars: int = 3600) -> str:
        """Compact Hot Attention window for groups (IQ-P0-1): gaps >=120s, old bot >180c cap, sticker collapse."""
        items = records[-max_msgs:]
        if not items: return ""
        bot_lbl = (self.config.bot_name if self.config else "Tangent") or "Tangent"
        rendered: list[tuple[bool, str]] = []
        idx, n, prev_ts = 0, len(items), None
        while idx < n:
            cur = items[idx]
            if prev_ts is not None and (cur["ts"] - prev_ts) >= 120.0:
                rendered.append((True, f"--- 间隔 {max(1, int(round((cur['ts'] - prev_ts) / 60.0)))} 分钟 ---"))
            txt = _format_rec_text(cur)
            if _PURE_STICKER_RE.match(txt):
                end = idx + 1
                while end < n and (items[end]["ts"] - items[end - 1]["ts"]) < 120.0 and _PURE_STICKER_RE.match(_format_rec_text(items[end])): end += 1
                if end - idx >= 2:
                    sp = list(dict.fromkeys((bot_lbl if items[k]["role"] == "assistant" else (_safe_display_label(items[k]["who"]) or items[k]["uid"] or "群友")) for k in range(idx, end)))
                    rendered.append((False, f"（{'、'.join(sp[:3])}{'等' if len(sp) > 3 else ''} 连续发了 {end - idx} 条表情）"))
                    prev_ts = items[end - 1]["ts"]; idx = end; continue
            cap = 180 if (cur["role"] == "assistant" and idx < n - 2) else 600
            # Fix R1: flatten all line breaks (\r/\n/\u2028/\u2029) to " / " so user text/reply_preview cannot forge fake speaker lines!
            txt = _flat_line(txt)
            if cur["role"] != "assistant":
                txt = _escape_user_body(txt)
            if len(txt) > cap: txt = txt[:cap] + f"…(略{len(txt) - cap}字)"
            safe_who = _safe_display_label(cur["who"]) or cur["uid"]
            spk = f"{bot_lbl}(@bot)" if cur["role"] == "assistant" else f"{safe_who}(u:{cur['uid']})"
            rendered.append((False, f"{spk}: {txt}"))
            prev_ts = cur["ts"]; idx += 1
        header, kept = "【群聊近期上下文】", []
        used = len(header) + 1
        for is_div, line in reversed(rendered):
            if kept and used + len(line) + 1 > max_chars: break
            kept.append((is_div, line)); used += len(line) + 1
        kept.reverse()
        while kept and kept[0][0]: kept.pop(0)
        return (header + "\n" + "\n".join(line for _, line in kept)) if kept else ""

    @staticmethod
    def _build_dm_history(records: list[dict[str, Any]], *, max_turns: int = 24, max_chars: int = 6000) -> tuple[list[LLMMessage], str]:
        """Strictly alternating user/assistant DM turns + trailing unanswered burst block (IQ-P1-1)."""
        merged: list[tuple[str, list[str]]] = []
        for r in records:
            if not (txt := _format_rec_text(r)): continue
            if merged and merged[-1][0] == r["role"]: merged[-1][1].append(txt)
            else: merged.append((r["role"], [txt]))
        trailing = merged.pop()[1][-4:] if (merged and merged[-1][0] == "user") else []
        kept: list[tuple[str, list[str]]] = []; used = 0
        for item in reversed(merged[-max(2, int(max_turns)) :]):
            clen = sum(len(s) for s in item[1]) + max(0, len(item[1]) - 1)
            if kept and used + clen > max_chars: break
            kept.append(item); used += clen
        kept.reverse()
        while kept and kept[0][0] != "user": kept.pop(0)
        while kept and kept[-1][0] != "assistant": kept.pop()
        return [LLMMessage(role=role, content="\n".join(chunks)) for role, chunks in kept], (("【对方刚才连发的未回复前文】\n" + "\n".join(trailing)) if trailing else "")

    def _select_active_entries(self, chat: str, query: str, asker_uid: str, *, limit: int = 5) -> str:
        """Lightly pre-inject up to 5 relevant active approved entries into ctx.memory_context (IQ-P1-3)."""
        cross = self.can_cross_chat(chat)
        with self.store.db(write=False) as db:
            rows = db.execute("SELECT id,chat,kind,fact_key,subject,content,pinned FROM entries WHERE status='active' ORDER BY pinned DESC,updated DESC LIMIT 64" if cross else "SELECT id,chat,kind,fact_key,subject,content,pinned FROM entries WHERE chat=? AND status='active' ORDER BY pinned DESC,updated DESC LIMIT 64", () if cross else (chat,)).fetchall()
        if not rows: return ""
        asker_ids = {asker_uid.strip()} if asker_uid.strip() else set()
        if asker_ids and self.identity_store is not None and hasattr(self.identity_store, "snapshot_uid_maps"):
            try:
                u2c, profs = self.identity_store.snapshot_uid_maps()
                if (cid := u2c.get(asker_uid.strip())) and (prof := profs.get(cid)): asker_ids.update(prof.all_known_ids)
            except Exception: pass
        q_toks, scored = _kb_tokens(query), []
        for r in rows:
            if cross and is_synthetic_chat(r["chat"]): continue
            subj, pinned = str(r["subject"] or "").strip(), bool(r["pinned"])
            is_asker, overlap = bool(subj and subj in asker_ids), len(q_toks & _kb_tokens(f"{r['fact_key']} {subj} {r['content']}"))
            if pinned or is_asker or overlap >= 1:
                scored.append(((6.0 if pinned else 0.0) + (4.0 if is_asker else 0.0) + 2.5 * overlap, int(pinned), r))
        if not scored: return ""
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return "【已确认档案】\n" + "\n".join(f"- [e:{str(r['id'])[:8]}] ({r['kind']}/{r['subject']}): {r['content']}" for _, _, r in scored[:limit])

    async def _default_llm_call(self, sys_prompt: str, user_prompt: str, *, chat: str, cross: bool, tier_override: str | None = None) -> str:
        if self.router is None: raise RuntimeError("MemoryService has no LLM router configured")
        _, tier = self.resolved_query_stage()
        eff_tier = tier_override if tier_override is not None else tier
        stage = "memory_query" if (self.config and "memory_query" in self.config.stages) else "main"
        resp = await self.router.complete(LLMRequest(messages=[LLMMessage(role="user", content=user_prompt)], system=sys_prompt, stage=stage, thinking_tier=eff_tier or None, max_output_tokens=4096, stream=False, response_mime_type="application/json", metadata={"chat": chat, "cross_chat": cross}))
        return str(resp.text or "")

    async def query_memory(self, chat: str, query: str, *, asker_uid: str = "", asker_name: str = "", search_hint: str = "", exclude_ids: frozenset[int] = frozenset(), refresh: bool = False, session: RecallSession | None = None, llm_call: LLMCallFn | None = None, fast_first: bool | None = None, smart_gate: bool | None = None) -> RecallResult:
        """Run dual-attention recall with 1x graceful Conflict retry & session cache (Fix M-P1-7, M-P2-12)."""
        cross, (pid, tier) = self.can_cross_chat(chat), self.resolved_query_stage()
        eff_ff = bool(self.mcfg.fast_first) if fast_first is None else bool(fast_first)
        eff_sg = bool(self.mcfg.smart_gate) if smart_gate is None else bool(smart_gate)
        skey = (chat, cross, asker_uid.strip(), query.strip(), search_hint.strip(), pid, tier, eff_ff, eff_sg, bool(self.mcfg.mempack))
        if session is not None and not refresh and (hit := session.get(skey)) is not None: return hit
        if llm_call is not None:
            caller: LLMCallFn = llm_call
        elif eff_ff:
            round_box = [0]
            async def _fast_first_call(s: str, u: str, *, tier_hint: str | None = None) -> str:
                round_box[0] += 1
                if tier_hint is not None:
                    t_ov = tier_hint if tier_hint == "off" else None
                else:
                    t_ov = "off" if round_box[0] == 1 else None
                return await self._default_llm_call(s, u, chat=chat, cross=cross, tier_override=t_ov)
            caller = _fast_first_call
        else:
            caller = lambda s, u: self._default_llm_call(s, u, chat=chat, cross=cross)
        last_err: Exception | None = None
        for attempt in range(2):
            try:
                v0 = self.prefetch_version_key(chat)
                aliases, u2c = self._identity_alias_maps()
                idx, idx_ms = await asyncio.to_thread(get_or_load_index, self.store, chat, cross_chat=cross, identity_rev=self.identity_revision(), extra_aliases=aliases or None, uid_to_canon=u2c or None, disk_cache=bool(self.mcfg.disk_cache))
                res = await self.reader.read(idx, query, caller, asker_uid=asker_uid, asker_name=asker_name, search_hint=search_hint, exclude_ids=exclude_ids, index_ms=idx_ms, fast_first=eff_ff, smart_gate=eff_sg, use_mempack=bool(self.mcfg.mempack))
                if self.prefetch_version_key(chat) != v0 and attempt == 0: raise Conflict("memory revision changed during recall")
                if res.used_zones: await asyncio.to_thread(self.store.record_zone_reads, res.used_zones)
                if session is not None: session.put(skey, res)
                return res
            except Conflict as exc:
                last_err = exc
        return RecallResult(found=False, answer=f"记忆核验遇到并发变更({last_err})，请重试。", exhausted=True, cross_chat=cross)

    async def tool_recall(self, chat: str, tool_query: str, *, orig_query: str = "", asker_uid: str = "", asker_name: str = "", exclude_ids: frozenset[int] = frozenset(), refresh: bool = False, session: RecallSession | None = None, llm_call: LLMCallFn | None = None) -> str:
        """Execute `recall_conversation_memory` preserving distinct multi-entity `search_hint` (Fix M-P2-12)."""
        info = await asyncio.to_thread(self.store.chat_info, chat); st = info["settings"] if info else {}
        if not self.mcfg.enabled or (info and not (st.get("enabled", True) and st.get("inject", True) and st.get("agent_enabled", True))):
            return "当前会话未启用长期记忆回查。"
        tq, oq = str(tool_query or "").strip(), str(orig_query or "").strip()
        if not tq and not oq: return "请提供要核验的具体问题或实体。"
        eff_q, hint = (oq, tq[:120]) if (tq and oq and tq in oq and len(tq) < len(oq)) else (tq or oq, tq[:120])
        res = await self.query_memory(chat, eff_q, asker_uid=asker_uid, asker_name=asker_name, search_hint=hint, exclude_ids=exclude_ids, refresh=refresh, session=session, llm_call=llm_call)
        # Fix H2: NEVER forward unverified res.answer when found=False!
        if not res.found:
            return "在当前已检索并阅读的聊天记录片段中未见相关提及，无法确认。"
        return render_recall(res) or "在当前已检索并阅读的聊天记录片段中未见相关提及，无法确认。"

    async def prepare(self, ctx: TurnContext) -> None:
        if not self.mcfg.enabled: return
        chat, query, asker_uid = ctx.room.id, ctx.message.plain_text, ctx.sender.qq_uid or ctx.sender.id
        is_admin = asker_uid in self.owner_uids or ctx.sender.role in ("owner", "admin")
        cur_ext_ids = {str(x).strip() for x in (ctx.message.id, ctx.message.extra.get("napcat_external_id"), *(ctx.message.extra.get("external_ids") or ())) if str(x or "").strip()}
        records, exclude_ids = await asyncio.to_thread(self._collect_recent_records, chat, cur_ext_ids, max(64, int(self.mcfg.history_window) * 2))
        if (ctx.room.kind == "dm") or (":private:" in chat) or (":dm:" in chat):
            ctx.history_messages, tail_blk = self._build_dm_history(records)
        else:
            ctx.history_messages, tail_blk = [], self._format_group_hot_context(records)
        entries_blk = await asyncio.to_thread(self._select_active_entries, chat, query, asker_uid)
        ctx.memory_context = "\n\n".join(p for p in (entries_blk, tail_blk) if p)
        kbs = await asyncio.to_thread(self.retrieve_knowledge_blocks, query, is_admin=is_admin, orig_query=query)
        ctx.kb_context = self.render_kb_context(kbs)
        hot_uids = list(dict.fromkeys(str(r.get("uid") or "").strip() for r in records if r.get("role") != "assistant" and str(r.get("uid") or "").strip()))
        ctx.extra.update({"kb_ids": [b["id"] for b in kbs], "memory_exclude_ids": frozenset(exclude_ids), "memory_session": RecallSession(), "memory_cross_chat": self.can_cross_chat(chat), "hot_speaker_uids": hot_uids})
        spec = self.recall_tool_spec(chat); ctx.tools = [t for t in ctx.tools if t.name != spec.name] + [spec]

    async def handle_tool_call(self, call: ToolCall, ctx: TurnContext, *, llm_call: LLMCallFn | None = None) -> str:
        if call.name != "recall_conversation_memory": raise KeyError(f"unsupported memory tool: {call.name}")
        return await self.tool_recall(ctx.room.id, str(call.arguments.get("query") or ""), orig_query=ctx.message.plain_text, asker_uid=ctx.sender.qq_uid or ctx.sender.id, asker_name=ctx.sender.name or "", exclude_ids=ctx.extra.get("memory_exclude_ids", frozenset()), refresh=bool(call.arguments.get("refresh", False)), session=ctx.extra.get("memory_session"), llm_call=llm_call)

    async def archive_turn(self, ctx: TurnContext) -> None:
        if not self.mcfg.enabled: return
        chat = ctx.room.id
        if ctx.message.plain_text:
            await asyncio.to_thread(self.store.record, chat, ctx.message.id, ctx.sender.qq_uid or ctx.sender.id, ctx.sender.name or ctx.sender.id, ctx.message.plain_text, role="user", created=ctx.message.timestamp or None, chat_name=ctx.room.name, source_channel=ctx.message.platform or "legacy", alt_external_id=str(ctx.message.extra.get("napcat_external_id") or ""))
        if ctx.status == "completed" and ctx.final_text.strip() and not _CRASH_FALLBACK_TEXT_RE.search(ctx.final_text):
            a_ext = f"assistant:{ctx.message.id}" if str(ctx.message.id or "").strip() else f"assistant:auto:{uuid.uuid4().hex[:12]}"
            await asyncio.to_thread(self.store.record, chat, a_ext, "bot:assistant", (self.config.bot_name if self.config else "Assistant"), ctx.final_text.strip(), role="assistant", chat_name=ctx.room.name)

    def stats(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        try:
            with self.store.db(False) as db:
                counts = {
                    "rooms_count": int(db.execute("SELECT COUNT(*) FROM chats").fetchone()[0]),
                    "messages_count": int(db.execute("SELECT COUNT(*) FROM messages").fetchone()[0]),
                    "zones_count": int(db.execute("SELECT COUNT(*) FROM memory_zones").fetchone()[0]),
                    "entries_count": int(db.execute("SELECT COUNT(*) FROM entries").fetchone()[0]),
                    "kb_blocks_count": int(db.execute("SELECT COUNT(*) FROM global_knowledge_blocks WHERE enabled = 1").fetchone()[0]),
                }
        except Exception:
            pass
        return {"enabled": self.mcfg.enabled, "db_path": str(self.store.path), "base_cache_entries": len(_BASE_INDEX_CACHE), "zone_token_cache_entries": len(_ZONE_TOKEN_CACHE), "cross_chat_allowlist": sorted(self.cross_chat_allowlist), **counts}
