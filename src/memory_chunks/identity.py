"""Lean SQLite Identity Store for Tangent v2 (fixes M-P0-2, M-P1-9, W-P1-6, M-P2-15)."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import re, sqlite3, threading, time
from typing import Any, Callable, Iterable, Iterator

_QQ_RE, _HEX_RE = re.compile(r"^[1-9]\d{4,15}$"), re.compile(r"^[0-9a-fA-F]{16,64}$")
_PH_RE = re.compile(r"^(?:qq用户|群成员|qq群友|未知用户|匿名用户|用户|user|member|guest|anon|u)[-_:\s]?[0-9a-fA-F]*$", re.I)
_BOTS = frozenset({"bot", "assistant", "system", "bot:tangent"})
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS identities(canonical_id TEXT PRIMARY KEY,qq TEXT UNIQUE,display_name TEXT NOT NULL DEFAULT '',notes TEXT NOT NULL DEFAULT '',is_admin_override INTEGER NOT NULL DEFAULT 0,revision INTEGER NOT NULL DEFAULT 1,created_at REAL NOT NULL,updated_at REAL NOT NULL);"
    "CREATE TABLE IF NOT EXISTS identity_links(platform TEXT NOT NULL,external_id TEXT NOT NULL,id_kind TEXT NOT NULL DEFAULT '',scope TEXT NOT NULL DEFAULT '',canonical_id TEXT NOT NULL REFERENCES identities(canonical_id) ON DELETE CASCADE,source TEXT NOT NULL DEFAULT 'manual',first_seen_at REAL NOT NULL,last_seen_at REAL NOT NULL,last_chat TEXT NOT NULL DEFAULT '',PRIMARY KEY(platform,external_id));"
    "CREATE INDEX IF NOT EXISTS idx_identity_links_canon ON identity_links(canonical_id);CREATE INDEX IF NOT EXISTS idx_identity_links_ext ON identity_links(external_id);"
    "CREATE TABLE IF NOT EXISTS identity_names(canonical_id TEXT NOT NULL REFERENCES identities(canonical_id) ON DELETE CASCADE,name TEXT NOT NULL,name_norm TEXT NOT NULL,source TEXT NOT NULL CHECK(source IN ('manual','observed')),chat_scope TEXT NOT NULL DEFAULT '',seen_count INTEGER NOT NULL DEFAULT 1,first_seen_at REAL NOT NULL,last_seen_at REAL NOT NULL,PRIMARY KEY(canonical_id,name_norm,source));"
    "CREATE INDEX IF NOT EXISTS idx_identity_names_norm ON identity_names(name_norm);"
)

def is_qq_number(v: str | None) -> bool: return bool(_QQ_RE.match(str(v or "").strip()))
def is_hex_openid(v: str | None) -> bool: s = str(v or "").strip(); return bool(_HEX_RE.match(s)) and not s.isdigit()
def normalize_id(v: str | None) -> str: s = str(v or "").strip(); return s.upper() if is_hex_openid(s) else s
def normalize_name(name: str | None) -> str: return re.sub(r"\s+", " ", str(name or "").strip()).casefold()
def is_placeholder_name(name: str | None, uid: str = "") -> bool:
    s = str(name or "").strip()
    return not s or (bool(uid) and s.casefold() == str(uid).strip().casefold()) or (bool(_HEX_RE.match(s)) and len(s) >= 24) or bool(_PH_RE.match(s)) or (s.startswith("u:") and len(s) > 2)
def _fallback_name(plat: str, rid: str, cid: str) -> str:
    r = str(rid or cid or "").strip()
    return (f"QQ用户-{r[:6]}" if r else "QQ群友") if (plat == "qq_official" or is_hex_openid(r)) else (r or "未知用户")

@dataclass(frozen=True, slots=True)
class ResolvedIdentity:
    canonical_id: str; qq: str; display_name: str; manual_aliases: tuple[str, ...]
    observed_names: tuple[str, ...]; all_known_ids: frozenset[str]; bound: bool; notes: str = ""
    def all_names(self) -> tuple[str, ...]:
        seen, out = set(), []
        for raw in (self.display_name, *self.manual_aliases, *self.observed_names):
            c = str(raw or "").strip()
            if c and not is_placeholder_name(c, self.canonical_id) and c.casefold() not in seen: seen.add(c.casefold()); out.append(c)
        return tuple(out)

class IdentityStore:
    """Minimal SQLite identity store with O(1) revision-cached snapshots."""
    def __init__(self, path: str | Path, *, bot_ids: Iterable[str] = (), on_change: Callable[[], None] | None = None) -> None:
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock, self._bot_ids = threading.RLock(), {normalize_id(b) for b in bot_ids if str(b or "").strip()}
        self._on_change, self._revision, self._snap_rev, self._snap_cache = on_change, 1, -1, None
        self._obs_seen: dict[tuple[str, str, str, str], tuple[float, ResolvedIdentity | None]] = {}
        with self.db(False) as db: db.execute("PRAGMA journal_mode=WAL"); db.executescript(_SCHEMA)
        with self.db(True) as db:
            uv = int((db.execute("PRAGMA user_version").fetchone() or [0])[0])
            mx = int((db.execute("SELECT COALESCE(MAX(revision),0) FROM identities").fetchone() or [0])[0])
            self._revision = max(uv, mx, 1)
            if uv < self._revision: db.execute(f"PRAGMA user_version = {self._revision}")

    @property
    def revision(self) -> int:
        with self._lock: return self._revision
    def add_bot_ids(self, *ids: str) -> None:
        with self._lock: self._bot_ids.update(s for b in ids if (s := normalize_id(b)))
    def _is_bot(self, raw: str) -> bool: s = normalize_id(raw); return not s or s.lower() in _BOTS or s in self._bot_ids

    @contextmanager
    def db(self, write: bool = False) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self.path), timeout=10.0, isolation_level=None)
            conn.row_factory = sqlite3.Row; conn.execute("PRAGMA foreign_keys=ON"); conn.execute("PRAGMA busy_timeout=5000")
            try:
                if write: conn.execute("BEGIN IMMEDIATE")
                yield conn
                if write and conn.in_transaction: conn.execute("COMMIT")
            except BaseException:
                if write and conn.in_transaction:
                    try: conn.execute("ROLLBACK")
                    except sqlite3.Error: pass
                raise
            finally: conn.close()
    def _bump(self, db: sqlite3.Connection, cid: str | None = None) -> None:
        nxt = max(self._revision, int((db.execute("PRAGMA user_version").fetchone() or [0])[0])) + 1
        db.execute(f"PRAGMA user_version = {nxt}")
        if cid: db.execute("UPDATE identities SET revision=?,updated_at=? WHERE canonical_id=?", (nxt, time.time(), cid))
        self._revision, self._snap_rev, self._snap_cache = nxt, -1, None
        self._obs_seen.clear()
    def _notify(self) -> None:
        if self._on_change:
            try: self._on_change()
            except Exception: pass
    @staticmethod
    def _build(row: sqlite3.Row, links: Iterable[sqlite3.Row], names: Iterable[sqlite3.Row], raw_name: str = "", raw_id: str = "", plat: str = "") -> ResolvedIdentity:
        cid, qq, mdisp, notes = str(row["canonical_id"]), str(row["qq"] or "").strip(), str(row["display_name"] or "").strip(), str(row["notes"] or "").strip()
        ma, on, sm, so = [], [], set(), set()
        for nr in names:
            if not (n := str(nr["name"] or "").strip()): continue
            k = n.casefold()
            if nr["source"] == "manual" and k not in sm and k != mdisp.casefold(): sm.add(k); ma.append(n)
            elif nr["source"] == "observed" and k not in so: so.add(k); on.append(n)
        known = {cid} | ({qq} if qq else set()) | {normalize_id(lr["external_id"]) for lr in links if normalize_id(lr["external_id"])}
        cr = str(raw_name or "").strip()
        chosen = mdisp or (cr if cr and not is_placeholder_name(cr, raw_id or cid) else "") or (on[0] if on else "") or (ma[0] if ma else "") or cr or _fallback_name(plat, raw_id or cid, cid)
        return ResolvedIdentity(cid, qq, chosen, tuple(ma), tuple(on), frozenset(known), bool(qq), notes)
    def _find_tx(self, db: sqlite3.Connection, any_id: str, plat: str = "") -> str | None:
        if not (key := normalize_id(any_id)): return None
        alts = (key, key.lower()) if is_hex_openid(key) else (key,)
        if plat:
            for k in alts:
                if (r := db.execute("SELECT canonical_id FROM identity_links WHERE platform=? AND external_id=?", (plat, k)).fetchone()): return str(r["canonical_id"])
        for k in alts:
            if (r := db.execute("SELECT canonical_id FROM identities WHERE canonical_id=? OR qq=?", (k, k)).fetchone()): return str(r["canonical_id"])
            if (r := db.execute("SELECT canonical_id FROM identity_links WHERE external_id=? ORDER BY source='manual' DESC LIMIT 1", (k,)).fetchone()): return str(r["canonical_id"])
        return None
    def _load_tx(self, db: sqlite3.Connection, cid: str, raw_name: str = "", raw_id: str = "", plat: str = "") -> ResolvedIdentity | None:
        row = db.execute("SELECT canonical_id,qq,display_name,notes FROM identities WHERE canonical_id=?", (cid,)).fetchone()
        return self._build(row, db.execute("SELECT platform,external_id,source FROM identity_links WHERE canonical_id=?", (cid,)).fetchall(), db.execute("SELECT name,source FROM identity_names WHERE canonical_id=? ORDER BY last_seen_at DESC,seen_count DESC,name ASC", (cid,)).fetchall(), raw_name, raw_id, plat) if row else None
    def _ensure_tx(self, db: sqlite3.Connection, cid: str, qq: str | None = None, display_name: str = "", now: float = 0.0) -> bool:
        if db.execute("SELECT 1 FROM identities WHERE canonical_id=?", (cid,)).fetchone(): return False
        ts, qv = now or time.time(), (str(qq).strip() if qq else (cid if is_qq_number(cid) else None)) or None
        db.execute("INSERT INTO identities(canonical_id,qq,display_name,notes,is_admin_override,revision,created_at,updated_at) VALUES(?,?,?,'',0,?,?,?)", (cid, qv, display_name, self._revision + 1, ts, ts)); return True
    def _link_tx(self, db: sqlite3.Connection, cid: str, plat: str, ext_id: str, *, id_kind: str = "", source: str = "observed", last_chat: str = "", now: float = 0.0, rebind: bool = False) -> bool:
        plat, ext, ts = str(plat or "").strip(), normalize_id(ext_id), now or time.time()
        if not plat or not ext: return False
        ex = next((r for k in ((ext, ext.lower()) if is_hex_openid(ext) else (ext,)) if (r := db.execute("SELECT external_id,canonical_id,source,last_seen_at,last_chat FROM identity_links WHERE platform=? AND external_id=?", (plat, k)).fetchone())), None)
        if ex is None:
            db.execute("INSERT INTO identity_links(platform,external_id,id_kind,scope,canonical_id,source,first_seen_at,last_seen_at,last_chat) VALUES(?,?,?,'',?,?,?,?,?)", (plat, ext, id_kind, cid, source, ts, ts, str(last_chat or ""))); return True
        if str(ex["canonical_id"]) != cid:
            if not rebind: return False
            db.execute("UPDATE identity_links SET canonical_id=?,source=?,last_seen_at=?,last_chat=CASE WHEN ?!='' THEN ? ELSE last_chat END WHERE platform=? AND external_id=?", (cid, source, max(ts, float(ex["last_seen_at"] or 0)), last_chat, last_chat, plat, ex["external_id"])); return True
        nsrc = "manual" if "manual" in (ex["source"], source) else "observed"
        if (last_chat and last_chat != ex["last_chat"]) or nsrc != ex["source"] or (ts - float(ex["last_seen_at"] or 0)) >= 60.0:
            db.execute("UPDATE identity_links SET source=?,last_seen_at=?,last_chat=CASE WHEN ?!='' THEN ? ELSE last_chat END WHERE platform=? AND external_id=?", (nsrc, max(ts, float(ex["last_seen_at"] or 0)), last_chat, last_chat, plat, ex["external_id"]))
        return False
    def _name_tx(self, db: sqlite3.Connection, cid: str, name: str, *, source: str, chat: str = "", now: float = 0.0, delta: int = 1) -> bool:
        cleaned, norm, ts = str(name or "").strip(), normalize_name(name), now or time.time()
        if not cleaned or not norm: return False
        ex = db.execute("SELECT name,last_seen_at FROM identity_names WHERE canonical_id=? AND name_norm=? AND source=?", (cid, norm, source)).fetchone()
        if ex is None:
            db.execute("INSERT INTO identity_names(canonical_id,name,name_norm,source,chat_scope,seen_count,first_seen_at,last_seen_at) VALUES(?,?,?,?,?,?,?,?)", (cid, cleaned, norm, source, str(chat or ""), max(1, int(delta)), ts, ts)); return True
        if (ts - float(ex["last_seen_at"] or 0)) >= 60.0 or str(ex["name"]) != cleaned:
            db.execute("UPDATE identity_names SET name=?,seen_count=seen_count+?,last_seen_at=?,chat_scope=CASE WHEN ?!='' THEN ? ELSE chat_scope END WHERE canonical_id=? AND name_norm=? AND source=?", (cleaned, max(1, int(delta)), max(ts, float(ex["last_seen_at"] or 0)), chat, chat, cid, norm, source))
        return False
    def _merge_tx(self, db: sqlite3.Connection, src_cid: str, dst_cid: str, now: float) -> None:
        if not src_cid or not dst_cid or src_cid == dst_cid: return
        s, d = db.execute("SELECT display_name,notes FROM identities WHERE canonical_id=?", (src_cid,)).fetchone(), db.execute("SELECT display_name,notes FROM identities WHERE canonical_id=?", (dst_cid,)).fetchone()
        if not s or not d: return
        db.execute("UPDATE identities SET display_name=CASE WHEN display_name='' THEN ? ELSE display_name END,notes=CASE WHEN notes='' THEN ? ELSE notes END,updated_at=? WHERE canonical_id=?", (s["display_name"], s["notes"], now, dst_cid))
        db.execute("UPDATE identity_links SET canonical_id=? WHERE canonical_id=?", (dst_cid, src_cid))
        for nr in db.execute("SELECT name,source,chat_scope,seen_count,last_seen_at FROM identity_names WHERE canonical_id=?", (src_cid,)).fetchall():
            self._name_tx(db, dst_cid, nr["name"], source=nr["source"], chat=nr["chat_scope"], now=float(nr["last_seen_at"] or now), delta=int(nr["seen_count"] or 1))
        db.execute("DELETE FROM identities WHERE canonical_id=?", (src_cid,))
    def resolve_inbound(self, platform: str, raw_id: str, *, extra_ids: tuple[tuple[str, str, str], ...] = (), raw_name: str = "", chat_key: str = "", auto_learn: bool = True) -> ResolvedIdentity:
        plat, rid, extras = str(platform or "").strip() or "unknown", normalize_id(raw_id), [(ik, normalize_id(e), sc) for ik, e, sc in (extra_ids or ()) if normalize_id(e)]
        rid = rid or (extras[0][1] if extras else "")
        if not rid or self._is_bot(rid): return ResolvedIdentity(rid, "", str(raw_name or "").strip() or _fallback_name(plat, rid, rid), (), (), frozenset({rid} if rid else set()), False)
        qq_h = rid if is_qq_number(rid) else next((e for _, e, _ in extras if is_qq_number(e)), "")
        cands = list(dict.fromkeys([rid, *(e for _, e, _ in extras), *([qq_h] if qq_h else [])]))
        with self._lock:
            if not auto_learn:
                with self.db(False) as db:
                    for c in cands:
                        if (f := self._find_tx(db, c, plat)) and (res := self._load_tx(db, f, raw_name, rid, plat)): return res
                return ResolvedIdentity(qq_h or rid, qq_h, str(raw_name or "").strip() or _fallback_name(plat, rid, qq_h or rid), (), (), frozenset(cands), bool(qq_h))
            now, chg = time.time(), False
            with self.db(True) as db:
                matched = list(dict.fromkeys(f for c in cands if (f := self._find_tx(db, c, plat))))
                cid = next((m for m in matched if is_qq_number(m)), matched[0] if matched else (qq_h or rid))
                chg |= self._ensure_tx(db, cid, qq=qq_h or (cid if is_qq_number(cid) else None), now=now)
                chg |= self._link_tx(db, cid, plat, rid, id_kind="openid" if is_hex_openid(rid) else "", last_chat=chat_key, now=now)
                for ik, eid, _ in extras:
                    if eid != cid or not is_qq_number(eid): chg |= self._link_tx(db, cid, plat, eid, id_kind=ik, last_chat=chat_key, now=now)
                if (cr := str(raw_name or "").strip()) and not is_placeholder_name(cr, rid): chg |= self._name_tx(db, cid, cr, source="observed", chat=chat_key, now=now)
                if chg: self._bump(db, cid)
                res = self._load_tx(db, cid, raw_name, rid, plat)
        if chg: self._notify()
        assert res is not None; return res
    def observe_canonical_member(self, canonical_id: str, *, display_name: str = "", card: str = "", room_id: str = "") -> ResolvedIdentity | None:
        if not (cid := normalize_id(canonical_id)) or self._is_bot(cid): return None
        now, chg = time.time(), False
        okey = (cid, str(display_name or "").strip(), str(card or "").strip(), str(room_id or "").strip())
        with self._lock:
            if (hit := self._obs_seen.get(okey)) is not None and (now - hit[0]) < 60.0:
                return hit[1]
            with self.db(True) as db:
                chg |= self._ensure_tx(db, cid, qq=cid if is_qq_number(cid) else None, now=now)
                for nm, t_off in ((display_name, 0.0), (card, 0.001)):
                    if (s := str(nm or "").strip()) and not is_placeholder_name(s, cid): chg |= self._name_tx(db, cid, s, source="observed", chat=room_id, now=now + t_off)
                if chg: self._bump(db, cid)
                res = self._load_tx(db, cid, card or display_name, cid)
            if len(self._obs_seen) >= 4096: self._obs_seen.clear()
            self._obs_seen[okey] = (now, res)
        if chg: self._notify()
        return res
    def resolve_id(self, any_id: str, *, platform: str = "") -> ResolvedIdentity | None:
        if not (k := normalize_id(any_id)): return None
        with self._lock, self.db(False) as db:
            return self._load_tx(db, cid, raw_id=k, plat=platform) if (cid := self._find_tx(db, k, platform)) else None
    def upsert_identity(self, canonical_id: str, *, qq: str | None = None, display_name: str | None = None, aliases: list[str] | None = None, notes: str | None = None) -> ResolvedIdentity:
        cid, qqc = normalize_id(canonical_id), (str(qq).strip() if qq is not None else None)
        if qqc and not is_qq_number(qqc): raise ValueError(f"invalid_qq_number: {qqc}")
        if not (cid := cid or (qqc or "")): raise ValueError("canonical_id_or_qq_required")
        now = time.time()
        with self._lock, self.db(True) as db:
            tgt = qqc if (qqc and cid != qqc) else cid
            if qqc and cid != qqc: self._ensure_tx(db, tgt, qq=qqc, now=now); self._merge_tx(db, cid, tgt, now)
            else: qqc = tgt if (is_qq_number(tgt) and qqc is None) else qqc; self._ensure_tx(db, tgt, qq=qqc or None, now=now)
            sets = [c for c in (("qq=?", qqc or None) if qqc is not None else None, ("display_name=?", str(display_name).strip()) if display_name is not None else None, ("notes=?", str(notes).strip()) if notes is not None else None) if c]
            if sets: db.execute(f"UPDATE identities SET {','.join(s for s,_ in sets)},updated_at=? WHERE canonical_id=?", (*[v for _,v in sets], now, tgt))
            if aliases is not None:
                db.execute("DELETE FROM identity_names WHERE canonical_id=? AND source='manual'", (tgt,))
                for a in aliases:
                    if str(a or "").strip(): self._name_tx(db, tgt, str(a).strip(), source="manual", now=now)
            self._bump(db, tgt); res = self._load_tx(db, tgt)
        self._notify(); assert res is not None; return res
    def link_external(self, canonical_id: str, platform: str, external_id: str, *, id_kind: str = "", source: str = "manual", last_chat: str = "") -> ResolvedIdentity:
        cid, plat, ext = normalize_id(canonical_id), str(platform or "").strip() or "qq_official", normalize_id(external_id)
        if not cid or not ext or self._is_bot(cid) or self._is_bot(ext): raise ValueError("invalid_identity_or_external_id")
        now, chg = time.time(), False
        with self._lock, self.db(True) as db:
            chg |= self._ensure_tx(db, cid, qq=cid if is_qq_number(cid) else None, now=now)
            if (prev := self._find_tx(db, ext, plat)) and prev != cid and not is_qq_number(prev): self._merge_tx(db, prev, cid, now); chg = True
            chg |= self._link_tx(db, cid, plat, ext, id_kind=id_kind or ("openid" if is_hex_openid(ext) else ""), source=source, last_chat=last_chat, now=now, rebind=True)
            if chg: self._bump(db, cid)
            res = self._load_tx(db, cid)
        if chg: self._notify()
        assert res is not None; return res
    def unlink_external(self, canonical_id: str, platform: str, external_id: str) -> bool:
        cid, plat, ext = normalize_id(canonical_id), str(platform or "").strip(), normalize_id(external_id)
        if not cid or not plat or not ext: raise ValueError("canonical_id_platform_and_external_id_required")
        with self._lock, self.db(True) as db:
            row = next((r for k in ((ext, ext.lower()) if is_hex_openid(ext) else (ext,)) if (r := db.execute("SELECT external_id,canonical_id FROM identity_links WHERE platform=? AND external_id=?", (plat, k)).fetchone())), None)
            if row is None: return False
            if str(row["canonical_id"]) != cid: raise ValueError(f"link_not_owned_by:{cid}")
            db.execute("DELETE FROM identity_links WHERE platform=? AND external_id=?", (plat, row["external_id"])); self._bump(db, cid)
        self._notify(); return True
    def snapshot_uid_maps(self) -> tuple[dict[str, str], dict[str, ResolvedIdentity]]:
        with self._lock:
            if self._snap_cache is not None and self._snap_rev == self._revision: return self._snap_cache
            u2c, profs, lm, nm = {}, {}, {}, {}
            with self.db(False) as db:
                for lr in db.execute("SELECT platform,external_id,source,canonical_id FROM identity_links").fetchall(): lm.setdefault(str(lr["canonical_id"]), []).append(lr)
                for nr in db.execute("SELECT canonical_id,name,source FROM identity_names ORDER BY last_seen_at DESC,seen_count DESC,name ASC").fetchall(): nm.setdefault(str(nr["canonical_id"]), []).append(nr)
                for row in db.execute("SELECT canonical_id,qq,display_name,notes FROM identities").fetchall():
                    cid = str(row["canonical_id"]); profs[cid] = self._build(row, lm.get(cid, ()), nm.get(cid, ()))
                    for kid in profs[cid].all_known_ids: u2c[kid] = cid
            self._snap_cache, self._snap_rev = (u2c, profs), self._revision; return self._snap_cache
    def canonicalize_uid(self, raw_uid: str) -> str:
        return self.snapshot_uid_maps()[0].get(k, k) if (k := normalize_id(raw_uid)) else ""
    def bootstrap_from_legacy(self, qq_cfg: Any = None, memory_store: Any = None) -> dict[str, int]:
        stats, now, chg, mrows = {"identities_added": 0, "links_added": 0, "names_added": 0}, time.time(), False, []
        umap = dict(getattr(qq_cfg, "user_map", None) or (qq_cfg.get("user_map") if isinstance(qq_cfg, dict) else {}) or {})
        if memory_store and hasattr(memory_store, "db"):
            try:
                with memory_store.db(False) as mdb:
                    tbls = {str(r[0]) for r in mdb.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                    if "messages" in tbls:
                        q = ("SELECT m.uid,m.name,COUNT(*) cnt,MAX(m.created) ts,MAX(m.chat) chat FROM messages m LEFT JOIN message_roles r ON r.message_id=m.id WHERE TRIM(COALESCE(m.uid,''))!='' AND COALESCE(r.role,'user')!='assistant' GROUP BY m.uid,m.name" if "message_roles" in tbls else "SELECT uid,name,COUNT(*) cnt,MAX(created) ts,MAX(chat) chat FROM messages WHERE TRIM(COALESCE(uid,''))!='' GROUP BY uid,name")
                        for r in mdb.execute(q).fetchall():
                            u, nm = normalize_id(r["uid"]), str(r["name"] or "").strip()
                            if not self._is_bot(u) and nm and not is_placeholder_name(nm, u): mrows.append((u, nm, int(r["cnt"] or 1), float(r["ts"] or now), str(r["chat"] or "")))
            except Exception: pass
        with self._lock, self.db(True) as db:
            for ext, qq in umap.items():
                en, qn = normalize_id(ext), normalize_id(qq)
                if en and qn and not self._is_bot(qn):
                    if self._ensure_tx(db, qn, qq=qn if is_qq_number(qn) else None, now=now): stats["identities_added"] += 1; chg = True
                    if en != qn and self._link_tx(db, qn, "qq_official", en, id_kind="openid", source="manual", now=now): stats["links_added"] += 1; chg = True
            for u, nm, cnt, ts, chat in mrows:
                cid = self._find_tx(db, u) or (u if (is_qq_number(u) or is_hex_openid(u)) else None)
                if cid and self._ensure_tx(db, cid, qq=u if is_qq_number(u) else None, now=now): stats["identities_added"] += 1; chg = True
                if cid and self._name_tx(db, cid, nm, source="observed", chat=chat, now=ts or now, delta=cnt): stats["names_added"] += 1; chg = True
            if chg: self._bump(db)
        if chg: self._notify()
        return stats
