"""Production `memory.sqlite3` (v1) schema-compatible SQLite memory & KB store."""
from __future__ import annotations

from contextlib import contextmanager
import json, math, re, secrets, sqlite3, threading, time, uuid
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "enabled": True, "auto_extract": True, "inject": True, "provider_id": "", "min_messages": 12,
    "batch_size": 50, "interval_seconds": 300, "max_context_chars": 6000, "retrieval_limit": 16,
    "retention_days": 90, "agent_enabled": True, "archive_lookup": True, "retain_archive": True,
    "query_provider_id": "", "prefetch": 12, "agent_rounds": 3, "query_timeout": 60,
    "block_enabled": True, "block_tokens": 50000,
}
_CHAT_ID_RE = re.compile(r"[^:\s/\\]{1,100}:(?:group|private|dm|room|channel|assistant):[^:\s/\\]{1,120}")
_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS chats(chat TEXT PRIMARY KEY, name TEXT NOT NULL DEFAULT '', umo TEXT NOT NULL DEFAULT '', settings TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 1, cursor INTEGER NOT NULL DEFAULT 0, last_extract REAL NOT NULL DEFAULT 0, failures INTEGER NOT NULL DEFAULT 0, retry_at REAL NOT NULL DEFAULT 0, last_error TEXT NOT NULL DEFAULT '', updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY AUTOINCREMENT, chat TEXT NOT NULL REFERENCES chats(chat), external_id TEXT NOT NULL, uid TEXT NOT NULL, name TEXT NOT NULL, text TEXT NOT NULL, created REAL NOT NULL, UNIQUE(chat,external_id));
CREATE INDEX IF NOT EXISTS message_chat ON messages(chat,id);
CREATE TABLE IF NOT EXISTS message_metadata(message_id INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE, time_estimated INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS message_roles(message_id INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE, role TEXT NOT NULL CHECK(role IN ('user','assistant')));
CREATE TABLE IF NOT EXISTS message_rich_meta(message_id INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE, source_channel TEXT NOT NULL DEFAULT 'legacy', msg_type TEXT NOT NULL DEFAULT 'text', sender_card TEXT NOT NULL DEFAULT '', sender_role TEXT NOT NULL DEFAULT 'member', reply_to_ext_id TEXT NOT NULL DEFAULT '', reply_to_msg_id INTEGER, reply_preview TEXT NOT NULL DEFAULT '', mentions_json TEXT NOT NULL DEFAULT '[]', media_refs_json TEXT NOT NULL DEFAULT '[]', recalled INTEGER NOT NULL DEFAULT 0, recalled_at REAL NOT NULL DEFAULT 0, extra_json TEXT NOT NULL DEFAULT '{}', alt_external_id TEXT NOT NULL DEFAULT '');
CREATE INDEX IF NOT EXISTS idx_rich_meta_alt_ext ON message_rich_meta(alt_external_id) WHERE alt_external_id != '';
CREATE INDEX IF NOT EXISTS idx_rich_meta_reply_ext ON message_rich_meta(reply_to_ext_id) WHERE reply_to_ext_id != '';
CREATE TABLE IF NOT EXISTS entries(id TEXT PRIMARY KEY, chat TEXT NOT NULL REFERENCES chats(chat), kind TEXT NOT NULL, fact_key TEXT NOT NULL, subject TEXT NOT NULL, content TEXT NOT NULL, status TEXT NOT NULL, pinned INTEGER NOT NULL DEFAULT 0, origin TEXT NOT NULL, evidence TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 1, supersedes TEXT NOT NULL DEFAULT '', base_revision INTEGER NOT NULL DEFAULT 0, deleted_from TEXT NOT NULL DEFAULT '', created REAL NOT NULL, updated REAL NOT NULL);
CREATE INDEX IF NOT EXISTS entry_chat ON entries(chat,status,updated);
CREATE TABLE IF NOT EXISTS revisions(id INTEGER PRIMARY KEY AUTOINCREMENT, chat TEXT NOT NULL, entry_id TEXT NOT NULL, action TEXT NOT NULL, snapshot TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS memory_zones(chat TEXT NOT NULL, no INTEGER NOT NULL, state TEXT NOT NULL, token_limit INTEGER NOT NULL, created REAL NOT NULL, last_read REAL NOT NULL DEFAULT 0, PRIMARY KEY(chat,no));
CREATE TABLE IF NOT EXISTS memory_zone_links(message_id INTEGER PRIMARY KEY REFERENCES messages(id), chat TEXT NOT NULL, no INTEGER NOT NULL, tokens INTEGER NOT NULL, FOREIGN KEY(chat,no) REFERENCES memory_zones(chat,no));
CREATE INDEX IF NOT EXISTS memory_zone_messages ON memory_zone_links(chat,no,message_id);
CREATE TABLE IF NOT EXISTS memory_zone_state(chat TEXT PRIMARY KEY, write_no INTEGER NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS memory_zone_cursor(chat TEXT PRIMARY KEY, last_linked_id INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS memory_zone_reads(id INTEGER PRIMARY KEY, chat TEXT NOT NULL, no INTEGER NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS global_knowledge_blocks(id TEXT PRIMARY KEY, no INTEGER NOT NULL UNIQUE, title TEXT NOT NULL, category TEXT NOT NULL DEFAULT 'general', keywords TEXT NOT NULL DEFAULT '[]', content TEXT NOT NULL, raw_input TEXT NOT NULL DEFAULT '', enabled INTEGER NOT NULL DEFAULT 1, revision INTEGER NOT NULL DEFAULT 1, created REAL NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS store_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL DEFAULT '', updated REAL NOT NULL DEFAULT 0);
"""
_MSG_SELECT = (
    "SELECT m.id,m.chat,m.external_id,m.uid,m.name,m.text,m.created,"
    "COALESCE(r.role,'user') AS role,COALESCE(x.time_estimated,0) AS time_estimated,zl.no AS zone,"
    "COALESCE(rm.recalled,0) AS recalled,COALESCE(rm.sender_card,'') AS sender_card,"
    "COALESCE(rm.reply_to_ext_id,'') AS reply_to_ext_id,COALESCE(rm.reply_preview,'') AS reply_preview,"
    "rm.mentions_json,rm.media_refs_json,COALESCE(rm.source_channel,'legacy') AS source_channel,"
    "COALESCE(rm.msg_type,'text') AS msg_type,CASE WHEN instr(COALESCE(rm.extra_json,''),'media_summary')>0 THEN rm.extra_json ELSE '' END AS extra_json FROM messages m "
    "LEFT JOIN message_roles r ON r.message_id=m.id LEFT JOIN message_metadata x ON x.message_id=m.id "
    "LEFT JOIN memory_zone_links zl ON zl.message_id=m.id LEFT JOIN message_rich_meta rm ON rm.message_id=m.id"
)
_ENT_SELECT = "SELECT id,chat,kind,fact_key,subject,content,status,pinned,origin,evidence,revision,updated FROM entries"


class Conflict(ValueError):
    """Optimistic concurrency or frozen-store conflict."""

def chat_id(value: Any) -> str:
    if not _CHAT_ID_RE.fullmatch(s := str(value or "").strip()):
        raise ValueError(f"invalid chat_id: {s!r}")
    return s

def is_synthetic_chat(value: Any) -> bool:
    return (s := str(value or "")).startswith("selfverify_") or "_selfverify_" in s

def _json_list(raw: Any) -> list[Any]:
    if isinstance(raw, list): return raw
    if not raw or raw == "[]": return []
    try: return v if isinstance(v := json.loads(raw), list) else []
    except Exception: return []

def _zone_cost(name: str, text: str) -> int:
    return 14 + math.ceil(sum(1.0 if ord(c) > 127 else 0.35 for c in f"{name} {text}"))

def _extract_media_summary(raw_extra: Any) -> str:
    if not raw_extra or raw_extra == "{}" or "media_summary" not in raw_extra:
        return ""
    try:
        obj = json.loads(raw_extra) if isinstance(raw_extra, str) else raw_extra
        return str(obj.get("media_summary") or "").strip()[:300] if isinstance(obj, dict) else ""
    except Exception:
        return ""

def _row_to_msg(r: sqlite3.Row, *, zone: int | None = None) -> dict[str, Any]:
    oc, oz = str(r["chat"]), (int(r["zone"]) if r["zone"] is not None else 1)
    msum = _extract_media_summary(r["extra_json"])
    return {"id": int(r["id"]), "chat": oc, "orig_chat": oc, "external_id": str(r["external_id"]), "uid": str(r["uid"]), "name": str(r["name"]), "text": str(r["text"]), "created": float(r["created"]), "role": str(r["role"] or "user"), "time_estimated": bool(r["time_estimated"]), "zone": int(zone if zone is not None else oz), "orig_zone": oz, "recalled": bool(r["recalled"]), "sender_card": str(r["sender_card"] or ""), "reply_to_ext_id": str(r["reply_to_ext_id"] or ""), "reply_preview": str(r["reply_preview"] or ""), "mentions": _json_list(r["mentions_json"]), "media_refs": _json_list(r["media_refs_json"]), "source_channel": str(r["source_channel"] or "legacy"), "msg_type": str(r["msg_type"] or "text"), "media_summary": msum}

class MemoryStore:
    """Zero-migration SQLite v1 store with WAL, atomic zone sync, and KB blocks."""
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock, self._frozen_cache = threading.RLock(), None
        with self.db(write=False) as db:  # PRAGMA journal_mode=WAL must run outside a transaction
            if (ver := int(db.execute("PRAGMA user_version").fetchone()[0])) > 1: raise ValueError(f"unsupported memory.sqlite3 user_version={ver}")
            if db.execute("PRAGMA quick_check").fetchone()[0] != "ok": raise ValueError("memory.sqlite3 integrity check failed")
            db.execute("PRAGMA journal_mode=WAL")
        with self.db(write=True) as db:
            db.executescript(_SCHEMA_SQL)
            if "alt_external_id" not in {r[1] for r in db.execute("PRAGMA table_info(message_rich_meta)")}:
                db.execute("ALTER TABLE message_rich_meta ADD COLUMN alt_external_id TEXT NOT NULL DEFAULT ''")
            if ver == 0: db.execute("PRAGMA user_version=1")

    @property
    def db_key(self) -> str: return str(self.path.resolve())

    @contextmanager
    def db(self, write: bool = False, *, read_tx: bool = False):
        if write:
            self._write_lock.acquire()
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(str(self.path), timeout=15.0, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA foreign_keys=ON")
            if write:
                conn.execute("BEGIN IMMEDIATE")
            elif read_tx:
                conn.execute("BEGIN DEFERRED")
            yield conn
            if (write or read_tx) and conn.in_transaction:
                conn.execute("COMMIT")
        except BaseException:
            if (write or read_tx) and conn is not None and conn.in_transaction:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
            raise
        finally:
            if conn is not None:
                conn.close()
            if write:
                self._write_lock.release()

    def _is_frozen_tx(self, db: sqlite3.Connection) -> bool:
        r = db.execute("SELECT value FROM store_meta WHERE key='blocks_frozen'").fetchone()
        return bool(r and str(r["value"]).strip().lower() in ("1", "true", "yes"))

    def _content_rev_tx(self, db: sqlite3.Connection) -> int:
        r = db.execute("SELECT value FROM store_meta WHERE key='content_rev'").fetchone()
        try:
            return int(r["value"]) if r else 0
        except (TypeError, ValueError):
            return 0

    def _bump_content_rev_tx(self, db: sqlite3.Connection) -> int:
        nxt = self._content_rev_tx(db) + 1
        db.execute(
            "INSERT OR REPLACE INTO store_meta(key,value,updated) VALUES('content_rev',?,?)",
            (str(nxt), time.time()),
        )
        return nxt

    def content_rev(self) -> int:
        with self.db(write=False) as db:
            return self._content_rev_tx(db)

    def sidecar_hmac_key(self) -> bytes:
        """Return per-DB 32-byte HMAC key stored in store_meta (strictly read-only when frozen)."""
        with self.db(write=False, read_tx=True) as db:
            r = db.execute("SELECT value FROM store_meta WHERE key='sidecar_hmac_key'").fetchone()
            if r and r["value"]:
                try:
                    return bytes.fromhex(str(r["value"]))
                except ValueError:
                    pass
            if self._is_frozen_tx(db):
                return b""
        try:
            with self.db(write=True) as db:
                if self._is_frozen_tx(db):
                    return b""
                r = db.execute("SELECT value FROM store_meta WHERE key='sidecar_hmac_key'").fetchone()
                if r and r["value"]:
                    try:
                        return bytes.fromhex(str(r["value"]))
                    except ValueError:
                        pass
                key_hex = secrets.token_hex(32)
                db.execute(
                    "INSERT OR REPLACE INTO store_meta(key,value,updated) VALUES('sidecar_hmac_key',?,?)",
                    (key_hex, time.time()),
                )
                return bytes.fromhex(key_hex)
        except sqlite3.Error:
            return b""

    def is_frozen(self) -> bool:
        now = time.monotonic()
        if self._frozen_cache is not None and now - self._frozen_cache[1] < 2.0: return self._frozen_cache[0]
        with self.db() as db: self._frozen_cache = (val := self._is_frozen_tx(db), now)
        return val

    def set_frozen(self, frozen: bool) -> None:
        with self.db(write=True) as db:
            db.execute("INSERT OR REPLACE INTO store_meta(key,value,updated) VALUES('blocks_frozen',?,?)", ("1" if frozen else "0", time.time()))
        self._frozen_cache = (bool(frozen), time.monotonic())

    def _decode_chat(self, row: sqlite3.Row) -> dict[str, Any]:
        try: raw = json.loads(row["settings"] or "{}")
        except Exception: raw = {}
        return {"chat": str(row["chat"]), "name": str(row["name"] or ""), "umo": str(row["umo"] or ""), "settings": {**DEFAULTS, **(raw if isinstance(raw, dict) else {})}, "revision": int(row["revision"]), "cursor": int(row["cursor"]), "updated": float(row["updated"])}

    def _ensure_chat_tx(self, db: sqlite3.Connection, chat: str, name: str = "", umo: str = "") -> sqlite3.Row:
        row, now = db.execute("SELECT * FROM chats WHERE chat=?", (chat,)).fetchone(), time.time()
        if row is None: db.execute("INSERT INTO chats(chat,name,umo,settings,revision,updated) VALUES(?,?,?,?,1,?)", (chat, name, umo, json.dumps(DEFAULTS, ensure_ascii=False), now))
        elif name and not row["name"]: db.execute("UPDATE chats SET name=?,updated=? WHERE chat=?", (name, now, chat))
        else: return row
        return db.execute("SELECT * FROM chats WHERE chat=?", (chat,)).fetchone()

    def _link_rows_tx(self, db: sqlite3.Connection, chat: str, rows: list[tuple[int, int]], limit: int) -> int:
        if not rows:
            return 0
        if (st := db.execute("SELECT write_no FROM memory_zone_state WHERE chat=?", (chat,)).fetchone()) is None:
            now = time.time(); write_no = 1
            db.execute("INSERT OR IGNORE INTO memory_zones(chat,no,state,token_limit,created) VALUES(?,1,'current',?,?)", (chat, limit, now))
            db.execute("INSERT OR REPLACE INTO memory_zone_state(chat,write_no,created) VALUES(?,1,?)", (chat, now))
            db.execute("INSERT OR IGNORE INTO memory_zone_cursor(chat,last_linked_id) VALUES(?,0)", (chat,))
        else:
            write_no = int(st["write_no"])
        size = int(db.execute("SELECT COALESCE(SUM(tokens),0) FROM memory_zone_links WHERE chat=? AND no=?", (chat, write_no)).fetchone()[0])
        linked, max_id = 0, 0
        for mid, cost in rows:
            if size > 0 and size + cost > limit:
                now = time.time(); db.execute("UPDATE memory_zones SET state='dormant' WHERE chat=? AND no=?", (chat, write_no)); write_no += 1; size = 0
                db.execute("INSERT OR IGNORE INTO memory_zones(chat,no,state,token_limit,created) VALUES(?,?,'current',?,?)", (chat, write_no, limit, now))
                db.execute("UPDATE memory_zone_state SET write_no=?,created=? WHERE chat=?", (write_no, now, chat))
            if db.execute("INSERT OR IGNORE INTO memory_zone_links(message_id,chat,no,tokens) VALUES(?,?,?,?)", (mid, chat, write_no, cost)).rowcount > 0:
                size += cost; linked += 1  # Fix M-P3-17: never double-count on IGNORE
            max_id = max(max_id, mid)
        db.execute("INSERT INTO memory_zone_cursor(chat,last_linked_id) VALUES(?,?) ON CONFLICT(chat) DO UPDATE SET last_linked_id=MAX(last_linked_id,excluded.last_linked_id)", (chat, max_id))
        return linked

    def sync_zones(self, chat: str) -> int:
        if self.is_frozen():
            return 0
        norm = chat_id(chat)
        with self.db(write=False) as db:
            crow = db.execute("SELECT 1 FROM chats WHERE chat=?", (norm,)).fetchone()
            if crow is None:
                return 0
            cur = db.execute("SELECT last_linked_id FROM memory_zone_cursor WHERE chat=?", (norm,)).fetchone()
            last_id = int(cur["last_linked_id"]) if cur else 0
            has_unlinked = db.execute(
                "SELECT 1 FROM messages m LEFT JOIN memory_zone_links zl ON zl.message_id=m.id WHERE m.chat=? AND (m.id>? OR zl.message_id IS NULL) LIMIT 1",
                (norm, last_id),
            ).fetchone()
            if has_unlinked is None:
                return 0
        with self.db(write=True) as db:
            if self._is_frozen_tx(db):
                return 0
            crow = db.execute("SELECT * FROM chats WHERE chat=?", (norm,)).fetchone()
            if crow is None:
                return 0
            limit = int(self._decode_chat(crow)["settings"].get("block_tokens") or 50000)
            rows = [
                (int(r["id"]), _zone_cost(str(r["name"]), str(r["text"])))
                for r in db.execute(
                    "SELECT m.id,m.name,m.text FROM messages m LEFT JOIN memory_zone_links zl ON zl.message_id=m.id "
                    "WHERE m.chat=? AND zl.message_id IS NULL ORDER BY m.id ASC",
                    (norm,),
                ).fetchall()
            ]
            return self._link_rows_tx(db, norm, rows, limit)

    def _find_ext_tx(self, db: sqlite3.Connection, norm: str, ext: str) -> sqlite3.Row | None:
        return db.execute("SELECT m.id,rm.media_refs_json FROM messages m LEFT JOIN message_rich_meta rm ON rm.message_id=m.id WHERE m.chat=? AND (m.external_id=? OR (rm.alt_external_id!='' AND rm.alt_external_id=?)) LIMIT 1", (norm, ext, ext)).fetchone()

    def record(self, chat: str, external_id: str, uid: str, name: str, text: str, *, role: str = "user", created: float | None = None, chat_name: str = "", source_channel: str = "legacy", msg_type: str = "text", sender_card: str = "", sender_role: str = "member", reply_to_ext_id: str = "", reply_preview: str = "", mentions: list[str] | None = None, media_refs: list[dict[str, Any]] | None = None, alt_external_id: str = "", extra: dict[str, Any] | None = None) -> int | None:
        if self.is_frozen():
            return None
        raw_ts = float(created) if created is not None else time.time()
        ts = raw_ts if (math.isfinite(raw_ts) and 0.0 <= raw_ts <= 32503680000.0) else time.time()
        norm, ext = chat_id(chat), str(external_id or "").strip() or f"auto:{uuid.uuid4().hex}"
        with self.db(write=True) as db:
            if self._is_frozen_tx(db):
                return None
            crow = self._ensure_chat_tx(db, norm, name=chat_name)
            if (ex := self._find_ext_tx(db, norm, ext)) is not None:
                return int(ex["id"])
            cur = db.execute("INSERT OR IGNORE INTO messages(chat,external_id,uid,name,text,created) VALUES(?,?,?,?,?,?)", (norm, ext, str(uid or ""), str(name or ""), str(text or ""), ts))
            if cur.rowcount == 0:
                return int(r["id"]) if (r := db.execute("SELECT id FROM messages WHERE chat=? AND external_id=?", (norm, ext)).fetchone()) else None
            mid = int(cur.lastrowid)
            db.execute("INSERT OR REPLACE INTO message_roles(message_id,role) VALUES(?,?)", (mid, "assistant" if str(role) == "assistant" else "user"))
            if any((source_channel != "legacy", msg_type != "text", sender_card, sender_role != "member", reply_to_ext_id, reply_preview, mentions, media_refs, alt_external_id, extra)):
                db.execute("INSERT OR REPLACE INTO message_rich_meta(message_id,source_channel,msg_type,sender_card,sender_role,reply_to_ext_id,reply_preview,mentions_json,media_refs_json,extra_json,alt_external_id) VALUES(?,?,?,?,?,?,?,?,?,?,?)", (mid, source_channel, msg_type, sender_card, sender_role, reply_to_ext_id, reply_preview, json.dumps(mentions or [], ensure_ascii=False), json.dumps((media_refs or [])[:12], ensure_ascii=False), json.dumps(extra or {}, ensure_ascii=False), alt_external_id))
            limit = int(self._decode_chat(crow)["settings"].get("block_tokens") or 50000)
            # Fix M6: link any pre-existing unlinked legacy messages before advancing cursor to `mid`
            cur_z = db.execute("SELECT last_linked_id FROM memory_zone_cursor WHERE chat=?", (norm,)).fetchone()
            if cur_z is None:
                prior = [
                    (int(r["id"]), _zone_cost(str(r["name"]), str(r["text"])))
                    for r in db.execute(
                        "SELECT m.id,m.name,m.text FROM messages m LEFT JOIN memory_zone_links zl ON zl.message_id=m.id "
                        "WHERE m.chat=? AND m.id<? AND zl.message_id IS NULL ORDER BY m.id ASC",
                        (norm, mid),
                    ).fetchall()
                ]
                if prior:
                    self._link_rows_tx(db, norm, prior, limit)
            self._link_rows_tx(db, norm, [(mid, _zone_cost(str(name or ""), str(text or "")))], limit)
            return mid

    def mark_recalled(self, chat: str, external_id: str, *, recalled_at: float | None = None) -> bool:
        """Mark recalled WITHOUT bumping chat.revision (bumps store_meta.content_rev for cross-process consistency)."""
        norm, ext = chat_id(chat), str(external_id or "").strip()
        if not ext or self.is_frozen():
            return False
        with self.db(write=True) as db:
            if self._is_frozen_tx(db) or (row := self._find_ext_tx(db, norm, ext)) is None:
                return False
            db.execute("INSERT INTO message_rich_meta(message_id,recalled,recalled_at) VALUES(?,1,?) ON CONFLICT(message_id) DO UPDATE SET recalled=1,recalled_at=MAX(message_rich_meta.recalled_at,excluded.recalled_at)", (int(row["id"]), float(recalled_at) if recalled_at is not None else time.time()))
            self._bump_content_rev_tx(db)
            return True

    def backfill_media_ref(self, chat: str, external_id: str, *, media_id: str = "", url: str = "", local_path: str = "", media_type: str = "image", filename: str = "") -> bool:
        """Backfill media ref WITHOUT bumping chat.revision (fixes M-P1-7)."""
        norm, ext, mid, turl = chat_id(chat), str(external_id or "").strip(), str(media_id or "").strip(), str(url or "").strip()
        if not ext or (not mid and not turl) or self.is_frozen():
            return False
        with self.db(write=True) as db:
            if self._is_frozen_tx(db) or (row := self._find_ext_tx(db, norm, ext)) is None:
                return False
            refs, updated = _json_list(row["media_refs_json"]), False
            for item in refs:
                if isinstance(item, dict) and ((turl and item.get("url") == turl) or (mid and item.get("media_id") == mid)):
                    for k, v in (("media_id", mid), ("local_path", local_path), ("filename", filename)):
                        if v and not item.get(k):
                            item[k], updated = v, True
            if not updated and not any(isinstance(x, dict) and mid and x.get("media_id") == mid for x in refs):
                refs.append({k: v for k, v in (("type", media_type or "image"), ("media_id", mid), ("url", turl), ("local_path", local_path), ("filename", filename)) if v}); updated = True
            if updated:
                db.execute("INSERT INTO message_rich_meta(message_id,media_refs_json) VALUES(?,?) ON CONFLICT(message_id) DO UPDATE SET media_refs_json=excluded.media_refs_json", (int(row["id"]), json.dumps(refs[:12], ensure_ascii=False)))
            return updated

    def backfill_media_summary(self, chat: str, external_id: str, summary: str) -> bool:
        """Backfill multimodal caption/summary into message_rich_meta.extra_json WITHOUT bumping chat.revision."""
        norm, ext, clean = chat_id(chat), str(external_id or "").strip(), str(summary or "").strip()[:300]
        if not ext or not clean or self.is_frozen():
            return False
        with self.db(write=True) as db:
            if self._is_frozen_tx(db) or (row := self._find_ext_tx(db, norm, ext)) is None:
                return False
            mid = int(row["id"])
            erow = db.execute("SELECT extra_json FROM message_rich_meta WHERE message_id=?", (mid,)).fetchone()
            try:
                cur_extra = json.loads(erow["extra_json"]) if (erow and erow["extra_json"]) else {}
                if not isinstance(cur_extra, dict):
                    cur_extra = {}
            except Exception:
                cur_extra = {}
            if cur_extra.get("media_summary") == clean:
                return False
            cur_extra["media_summary"] = clean
            db.execute(
                "INSERT INTO message_rich_meta(message_id,extra_json) VALUES(?,?) "
                "ON CONFLICT(message_id) DO UPDATE SET extra_json=excluded.extra_json",
                (mid, json.dumps(cur_extra, ensure_ascii=False)),
            )
            self._bump_content_rev_tx(db)
            return True

    def chat_info(self, chat: str) -> dict[str, Any] | None:
        with self.db() as db:
            return self._decode_chat(r) if (r := db.execute("SELECT * FROM chats WHERE chat=?", (chat_id(chat),)).fetchone()) else None

    def update_settings(self, chat: str, patch: dict[str, Any]) -> dict[str, Any]:
        norm = chat_id(chat)
        with self.db(write=True) as db:
            cur = self._decode_chat(self._ensure_chat_tx(db, norm))
            db.execute("UPDATE chats SET settings=?,revision=revision+1,updated=? WHERE chat=?", (json.dumps({**cur["settings"], **patch}, ensure_ascii=False), time.time(), norm))
            return self._decode_chat(db.execute("SELECT * FROM chats WHERE chat=?", (norm,)).fetchone())

    def upsert_entry(self, chat: str, *, kind: str = "fact", fact_key: str, subject: str, content: str, status: str = "active", pinned: bool = False, origin: str = "manual", evidence: list[Any] | None = None, entry_id: str | None = None) -> str:
        norm, eid, now = chat_id(chat), entry_id or uuid.uuid4().hex, time.time()
        with self.db(write=True) as db:
            self._ensure_chat_tx(db, norm)
            db.execute("INSERT INTO entries(id,chat,kind,fact_key,subject,content,status,pinned,origin,evidence,revision,created,updated) VALUES(?,?,?,?,?,?,?,?,?,?,1,?,?) ON CONFLICT(id) DO UPDATE SET content=excluded.content,status=excluded.status,pinned=excluded.pinned,revision=entries.revision+1,updated=excluded.updated", (eid, norm, kind, fact_key, subject, content, status, int(pinned), origin, json.dumps(evidence or [], ensure_ascii=False), now, now))
            db.execute("UPDATE chats SET revision=revision+1,updated=? WHERE chat=?", (now, norm))
            return eid

    def recent_messages(self, chat: str, limit: int = 40) -> list[dict[str, Any]]:
        with self.db() as db:
            return [_row_to_msg(r) for r in reversed(db.execute(f"{_MSG_SELECT} WHERE m.chat=? ORDER BY m.created DESC,m.id DESC LIMIT ?", (chat_id(chat), max(1, int(limit)))).fetchall())]

    def record_zone_reads(self, zone_hits: list[tuple[str, int]]) -> None:
        unique = sorted({(str(c), int(z)) for c, z in zone_hits if c and int(z) > 0})
        if not unique or self.is_frozen():
            return
        now = time.time()
        with self.db(write=True) as db:
            if not self._is_frozen_tx(db):
                for oc, oz in unique:
                    db.execute("UPDATE memory_zones SET last_read=? WHERE chat=? AND no=?", (now, oc, oz))
                    db.execute("INSERT INTO memory_zone_reads(chat,no,created) VALUES(?,?,?)", (oc, oz, now))

    def snapshot_version(self, chat: str) -> tuple[int, int, int]:
        norm = chat_id(chat)
        with self.db(write=False, read_tx=True) as db:
            c = db.execute("SELECT revision FROM chats WHERE chat=?", (norm,)).fetchone()
            return (int(c["revision"]) if c else 0, int(db.execute("SELECT COALESCE(MAX(id),0) FROM messages WHERE chat=?", (norm,)).fetchone()[0]), int(db.execute("SELECT COUNT(*) FROM memory_zones WHERE chat=?", (norm,)).fetchone()[0]))

    def all_chats_version(self, primary_chat: str) -> tuple[int, int, int, int]:
        _ = chat_id(primary_chat)
        with self.db(write=False, read_tx=True) as db:
            chats = [r for r in db.execute("SELECT chat,revision FROM chats").fetchall() if not is_synthetic_chat(r["chat"])]
            max_id = int(db.execute(
                "SELECT COALESCE(MAX(id),0) FROM messages WHERE chat NOT LIKE 'selfverify_%' AND chat NOT LIKE '%_selfverify_%'"
            ).fetchone()[0])
            zcnt = int(db.execute(
                "SELECT COUNT(*) FROM memory_zones WHERE chat NOT LIKE 'selfverify_%' AND chat NOT LIKE '%_selfverify_%'"
            ).fetchone()[0])
            return (sum(int(r["revision"]) for r in chats), len(chats), max_id, zcnt)

    def _build_snapshot(self, primary_chat: str, *, cross_chat: bool, sync: bool) -> dict[str, Any]:
        prim = chat_id(primary_chat)
        if sync and not self.is_frozen():
            if cross_chat:
                with self.db() as db:
                    targets = [str(r["chat"]) for r in db.execute("SELECT chat FROM chats").fetchall() if not is_synthetic_chat(r["chat"])]
                for c in targets:
                    self.sync_zones(c)
            else:
                self.sync_zones(prim)
        # Fix H4 TOCTOU: read chats, zones, messages, entries, and content_rev inside one atomic WAL read snapshot!
        with self.db(write=False, read_tx=True) as db:
            crows = [r for r in (db.execute("SELECT * FROM chats ORDER BY chat ASC").fetchall() if cross_chat else db.execute("SELECT * FROM chats WHERE chat=?", (prim,)).fetchall()) if not is_synthetic_chat(r["chat"])]
            chat_names = {str(r["chat"]): str(r["name"] or "") for r in crows}
            ordered = ([prim] if prim in chat_names else []) + [str(r["chat"]) for r in crows if str(r["chat"]) != prim]
            prim_row = next((r for r in crows if str(r["chat"]) == prim), None)
            settings = self._decode_chat(prim_row)["settings"] if prim_row else dict(DEFAULTS)
            zrows = db.execute("SELECT chat,no,state,token_limit,last_read FROM memory_zones ORDER BY chat ASC,no ASC").fetchall() if cross_chat else db.execute("SELECT chat,no,state,token_limit,last_read FROM memory_zones WHERE chat=? ORDER BY no ASC", (prim,)).fetchall()
            z_by_c: dict[str, list[sqlite3.Row]] = {}
            for z in zrows:
                if not is_synthetic_chat(z["chat"]):
                    z_by_c.setdefault(str(z["chat"]), []).append(z)
            zones, zone_origin, o2v, vno = [], {}, {}, 0
            for c in ordered:
                for z in z_by_c.get(c, ()):
                    oz = int(z["no"]); vno = (vno + 1) if cross_chat else oz
                    zone_origin[vno], o2v[(c, oz)] = (c, oz), vno
                    zones.append({"no": vno, "orig_chat": c, "orig_zone": oz, "state": str(z["state"]), "token_limit": int(z["token_limit"]), "last_read": float(z["last_read"])})
            mrows = db.execute(f"{_MSG_SELECT} ORDER BY m.created ASC,m.id ASC").fetchall() if cross_chat else db.execute(f"{_MSG_SELECT} WHERE m.chat=? ORDER BY m.created ASC,m.id ASC", (prim,)).fetchall()
            msgs = [_row_to_msg(r, zone=o2v.get((str(r["chat"]), int(r["zone"]) if r["zone"] is not None else 1), 1)) for r in mrows if not is_synthetic_chat(r["chat"])]
            erows = db.execute(f"{_ENT_SELECT} WHERE status='active' ORDER BY pinned DESC,updated DESC").fetchall() if cross_chat else db.execute(f"{_ENT_SELECT} WHERE chat=? AND status='active' ORDER BY pinned DESC,updated DESC", (prim,)).fetchall()
            entries = [{**dict(e), "orig_chat": str(e["chat"])} for e in erows if not is_synthetic_chat(e["chat"])]
            crev = self._content_rev_tx(db)
        return {"scope": f"{prim}::all_chats" if cross_chat else prim, "primary_chat": prim, "is_cross_chat": cross_chat, "revision": sum(int(r["revision"]) for r in crows) if crows else 0, "content_rev": crev, "chat_count": len(crows) if cross_chat else 1, "max_msg_id": max((m["id"] for m in msgs), default=0), "zone_count": len(zones), "settings": settings, "chat_names": chat_names or {prim: ""}, "zones": zones, "zone_origin": zone_origin, "messages": msgs, "entries": entries}

    def snapshot(self, chat: str, *, sync: bool = True) -> dict[str, Any]:
        return self._build_snapshot(chat, cross_chat=False, sync=sync)

    def snapshot_all_chats(self, primary_chat: str, *, sync: bool = True) -> dict[str, Any]:
        return self._build_snapshot(primary_chat, cross_chat=True, sync=sync)

    def fetch_messages_after(self, chat: str, after_id: int, *, is_cross_chat: bool = False) -> tuple[list[dict[str, Any]], list[tuple[str, int, str]]]:
        norm = chat_id(chat)
        with self.db(write=False, read_tx=True) as db:
            if is_cross_chat:
                return ([_row_to_msg(r) for r in db.execute(f"{_MSG_SELECT} WHERE m.id>? ORDER BY m.id ASC", (int(after_id),)).fetchall() if not is_synthetic_chat(r["chat"])], [(str(z["chat"]), int(z["no"]), str(z["state"])) for z in db.execute("SELECT chat,no,state FROM memory_zones").fetchall() if not is_synthetic_chat(z["chat"])])
            return ([_row_to_msg(r) for r in db.execute(f"{_MSG_SELECT} WHERE m.chat=? AND m.id>? ORDER BY m.id ASC", (norm, int(after_id))).fetchall()], [(str(z["chat"]), int(z["no"]), str(z["state"])) for z in db.execute("SELECT chat,no,state FROM memory_zones WHERE chat=?", (norm,)).fetchall()])

    def load_knowledge_blocks(self) -> list[dict[str, Any]]:
        with self.db() as db:
            return [{"id": str(r["id"]), "no": int(r["no"]), "title": str(r["title"]), "category": str(r["category"]), "keywords": [str(k) for k in _json_list(r["keywords"]) if str(k).strip()], "content": str(r["content"]), "revision": int(r["revision"])} for r in db.execute("SELECT id,no,title,category,keywords,content,revision FROM global_knowledge_blocks WHERE enabled=1 ORDER BY no ASC").fetchall()]

    def upsert_knowledge_block(self, block_id: str, no: int, title: str, content: str, *, keywords: list[str] | None = None, category: str = "general") -> None:
        now = time.time()
        with self.db(write=True) as db:
            db.execute("INSERT INTO global_knowledge_blocks(id,no,title,category,keywords,content,enabled,revision,created,updated) VALUES(?,?,?,?,?,?,1,1,?,?) ON CONFLICT(id) DO UPDATE SET title=excluded.title,category=excluded.category,keywords=excluded.keywords,content=excluded.content,revision=global_knowledge_blocks.revision+1,updated=excluded.updated", (block_id, int(no), title, category, json.dumps(keywords or [], ensure_ascii=False), content, now, now))
