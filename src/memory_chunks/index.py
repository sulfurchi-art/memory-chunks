"""Fast, bug-free Dual-Attention lexical index, subject resolver, and chapter packer."""
from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from datetime import datetime, timedelta, timezone
import hashlib, hmac, json, math, os, re, threading, time, unicodedata, zlib
from pathlib import Path
from threading import Lock
from typing import Any, Mapping, Sequence

try:
    import zstandard as _zstd  # type: ignore[import-not-found]
except Exception:
    _zstd = None

from .store import MemoryStore

TZ_CN = timezone(timedelta(hours=8))
_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]")
_AT_NOISE_RE = re.compile(r"\[At:[^\]]*\]|\[CQ:at,[^\]]*\]|\bUID\s*[:：=]?\s*(?:\d+|[0-9a-fA-F]{16,64})\b", re.I)
_EXPLICIT_UID_RE = re.compile(r"\bUID\s*[:：=]?\s*(\d+|[0-9a-fA-F]{16,64})\b", re.I)
_PLACEHOLDER_RE = re.compile(r"^(?:qq用户|群成员|qq群友|未知用户|u)[-_:\s]?[0-9a-fA-F]*$", re.I)
_ALIAS_SPLIT_RE = re.compile(r"[\s~^!！?？🌸🥀★☆·•…【】\[\]()（）|/_\\,:;，。、+-]+")
_SHORT_NUM_RE = re.compile(r"^\d{1,4}[a-z]?$", re.I)
_META_HEAD_RE = re.compile(r"^\s*(?:(?:你|麻烦你?|请|帮我?|给我?|去|再|重新|再次|仔细|好好){0,3}(?:查一?查|查|搜一?搜|搜|翻一?翻|翻|找一?找|找|检索|核查|回查|回忆)(?:一下|下|一遍|清楚)?(?:你?的?)?(?:历史|过往|以前|群里|本群|聊天|长期)?(?:记忆|聊天记录|记录|历史消息|档案)?(?:里|中|吧|呀|啊|呢|嘛)?[，,。；;：:\s]+)", re.I)
_SCAFFOLD_HEAD_RE = re.compile(r"(?:^|(?<=[，,。；;！!？?\s]))(?:请问|问一下|问下|想知道|(?:你|大家|群里)?(?:还)?(?:记得|知道)|谁是|什么是|啥是|哪个是|哪位是|(?:是|在|读|上|去)?(?:哪个|哪所|哪家|哪位|哪些))")
_SCAFFOLD_MID_RE = re.compile(r"(?:是|在|读|上|去)(?:哪个|哪所|哪家|哪位|哪些)")
_SCAFFOLD_TAIL_RE = re.compile(r"(?:到底是什么|究竟是什么|干了什么|做了什么|说了什么|聊了什么|买了什么|是什么梗|是什么人|是什么|是谁|叫什么名字|叫什么|叫啥|在哪儿|在哪里|在哪|啥意思|什么意思|怎么回事|怎么样|来着|嘛|呢|吗|呀|啊|吧|(?<!什)么|哦|的)+(?=$|[，,。；;！!？?\s])")
_FIRST_PERSON_RE = re.compile(r"(?<![帮给替])(?:我(?:是|的|叫|住|读|上|在|有|学|用|买|租|玩|喜欢|发过|说过|提过|提到|问过?|以前|之前|曾经|上次|昨天|昨晚|刚才|现在|毕业|考|老家|来自)|本人(?:是|的|以前|之前|曾经|上次|说过|提过|提到|买|用|读|在|住))|评价(?:一下|下)?(?:我|本人)")
_SHORT_Q_ECHO_RE = re.compile(r"(?:(?:是谁|是什么|叫什么|在哪儿?|在哪里|啥意思|哪个大学|什么大学|吗|呢|嘛)[？?\s]*$|[？?]+\s*$)")
_DATE_YMD_RE, _DATE_MD_RE = re.compile(r"(20\d{2})[-年/.](\d{1,2})[-月/.](\d{1,2})[日号]?"), re.compile(r"(?<!\d)(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]")
_DATE_YM_RE = re.compile(r"^(20\d{2})[-/.年](\d{1,2})$")
_TIME_HM_RE = re.compile(r"(?<!\d)([01]?\d|2[0-3])[:：]([0-5]\d)(?!\d)")
_VERIFY_SWAP_RE = re.compile(r"对吗|对不对|是不是|真的吗|说过|提过|“[^”]{2,}”|「[^」]{2,}」|《[^》]{2,}》")
_QUOTED_PHRASE_RE = re.compile(r"[「“\"《]([^」”\"》]{2,28})[」”\"》]")
_MODEL_ALNUM_RE = re.compile(r"[a-zA-Z]{2,}[-\s]?\d|\d+[a-zA-Z]{2,}|\d{3,}")
_TEMPORAL_UPDATE_RE = re.compile(r"换过|改换|更换|升级|后来|最初|目前|最终|现在|以前.{0,8}现在")
_COMPOSITE_LABEL_RE = re.compile(r"[与和及跟或]|相关|方面|信息|问题|内容|情况|哪些|哪两")
_EXISTENCE_Q_RE = re.compile(r"买过|去过|聊过|提过|说过|用过|玩过|讨论过|晒过|发过|有没有|是否|是不是|有人|谁提过")
_LEAD_MENTION_BLOCK_RE = re.compile(
    r"^(?:\s*(?:@[^\s@()（）:：,，]{1,28}\s*\((?:\d{3,15}|[0-9a-fA-F]{16,64})\)|\[At:[^\]]*\]|\[CQ:at,qq=\d+[^\]]*\]))+\s*",
    re.I,
)
_SINGLE_MENTION_RE = re.compile(
    r"@([^\s@()（）:：,，]{1,28})\s*\((\d{3,15}|[0-9a-fA-F]{16,64})\)|\[At:([^\]()]+?)(?:\((\d{3,15})\))?\]|\[CQ:at,qq=(\d+)[^\]]*\]",
    re.I,
)
_DIRECTED_Q_RE = re.compile(r"对|问|喊|请|帮|替|提醒|通知|告诉|回复|@")
_FILLER_LINE_RE = re.compile(
    r"^(?:哈哈+|呵+|草+|笑死|确实|好[的呀啊吧]?|嗯+|哦+|行[吧呀]?|牛[啊呀逼]?|6+|1+|\?+|？+|!+|！+|\.+|。+|收到|可以|没毛病|nb|ok)$",
    re.I,
)
_DISK_CACHE_CODEC_VER = "v46_json_hmac_4"
_DISK_CACHE_MEM: dict[tuple[str, str], tuple[float, int, Any]] = {}


def extract_lead_mentions(text: str) -> tuple[list[tuple[str, str]], str]:
    """Parse leading @Name(UID) / [At:...] / [CQ:at,qq=...] prefix without mutating raw text.
    Fast-path: returns ([], text) in O(1) for the ~78% of messages not starting with a mention."""
    raw = str(text or "")
    if not raw or raw[0] not in ("@", "[", " ", "\t"):
        return [], raw
    m = _LEAD_MENTION_BLOCK_RE.match(raw)
    if not m:
        return [], raw
    head = m.group(0)
    targets: list[tuple[str, str]] = []
    for sm in _SINGLE_MENTION_RE.finditer(head):
        if sm.group(1) and sm.group(2):
            targets.append((clean_display_name(sm.group(1)), sm.group(2).strip()))
        elif sm.group(3):
            targets.append((clean_display_name(sm.group(3)), (sm.group(4) or "").strip()))
        elif sm.group(5):
            targets.append(("", sm.group(5).strip()))
    body = raw[m.end() :].strip()
    return targets, (body or raw)


def _indexable_text(m: dict[str, Any]) -> str:
    txt = str(m.get("text") or "")
    msum = str(m.get("media_summary") or "").strip()
    return f"{txt} {msum}" if msum else txt


def _sidecar_path(db_key: str, scope: str = "") -> Path | None:
    if not db_key or ":memory:" in db_key:
        return None
    p = Path(db_key)
    if scope:
        sh = hashlib.sha256(scope.encode("utf-8")).hexdigest()[:12]
        return p.with_name(f"{p.name}.{sh}.zonepack.v46")
    found = sorted(p.parent.glob(f"{p.name}.*.zonepack.v46"), key=lambda x: x.stat().st_mtime, reverse=True)
    return found[0] if found else p.with_name(f"{p.name}.zonepack.v46")


_MAX_SIDECAR_COMPRESSED = 64 * 1024 * 1024
_MAX_SIDECAR_RAW = 128 * 1024 * 1024
_MAX_SIDECARS_PER_DB = 16
_SIDECAR_MAGIC = b"MC4H"
_SPOOF_TAG_RE = re.compile(r"\(\s*(?:(?:u|uid)\s*:|@\s*bot)[^)]*\)?", re.I)
_MEMPACK_PIPE_RE = re.compile(r"[|｜¦│┃]\s*m\s*[:：]", re.I)
_MEDIA_TAG_SPOOF_RE = re.compile(r"[\[［]\s*图摘\s*[:：]")
_LINE_BREAK_RE = re.compile(r"(?:\r\n|\r|\n|\u2028|\u2029)+")


def _safe_display_label(name: str) -> str:
    """NFKC-normalize and strip closed/unclosed prompt-structure spoof tags like `(u:10001)`, `（u：10001）`, `(@bot` (Fix R2)."""
    norm = unicodedata.normalize("NFKC", clean_display_name(name))
    return _WS_RE.sub(" ", _SPOOF_TAG_RE.sub("", norm)).strip()


def _escape_user_body(raw: str) -> str:
    """Neutralize user-typed `[图摘:` and pipe `m:` markers (ASCII/fullwidth/broken-bar) so user text cannot spoof structure (Fix R4)."""
    if "图摘" in raw:
        raw = _MEDIA_TAG_SPOOF_RE.sub("［图摘：", raw)
    if any(ch in raw for ch in ("|", "｜", "¦", "│", "┃")):
        raw = _MEMPACK_PIPE_RE.sub(" / m：", raw)
    return raw


def _media_summary_digest(zmsgs: Sequence[dict[str, Any]]) -> int:
    crc = 0
    for m in zmsgs:
        if (ms := m.get("media_summary")):
            crc = zlib.crc32(f"{m['id']}:{ms}\n".encode("utf-8"), crc)
    return crc


def _prune_sidecars(db_key: str) -> None:
    try:
        p = Path(db_key)
        files = sorted(p.parent.glob(f"{p.name}.*.zonepack.v46"), key=lambda x: x.stat().st_mtime, reverse=True)
        for old in files[_MAX_SIDECARS_PER_DB:]:
            try:
                old.unlink()
            except OSError:
                pass
    except Exception:
        pass


def _load_disk_solid_cache(db_key: str, scope: str, hmac_key: bytes) -> tuple[Any, dict[str, list[tuple[int, float]]], dict[int, int], list[dict[str, Any]]] | None:
    if not hmac_key:
        return None
    sp = _sidecar_path(db_key, scope)
    if sp is None or sp.is_symlink() or not sp.is_file():
        return None
    try:
        st = sp.stat()
        if st.st_size < 37 or st.st_size > _MAX_SIDECAR_COMPRESSED:
            return None
        ck = (db_key, scope)
        with _CACHE_LOCK:
            if (hit := _DISK_CACHE_MEM.get(ck)) is not None and hit[0] == st.st_mtime and hit[1] == st.st_size:
                return hit[2]
        blob = sp.read_bytes()
        if len(blob) < 37 or not blob.startswith(_SIDECAR_MAGIC):
            return None
        codec = blob[4:5]
        expected_mac = blob[5:37]
        comp = blob[37:]
        if codec == b"Z":
            if _zstd is None:
                return None
            raw = _zstd.ZstdDecompressor().decompress(comp, max_output_size=_MAX_SIDECAR_RAW)
        elif codec == b"L":
            dec = zlib.decompressobj()
            raw = dec.decompress(comp, _MAX_SIDECAR_RAW + 1)
            if len(raw) > _MAX_SIDECAR_RAW or not dec.eof:
                return None
        else:
            return None
        # Fix H6: Cryptographic HMAC-SHA256 verification BEFORE safe JSON deserialization (ZERO marshal!)
        actual_mac = hmac.new(hmac_key, raw, hashlib.sha256).digest()
        if not hmac.compare_digest(actual_mac, expected_mac):
            return None
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict) or payload.get("ver") != _DISK_CACHE_CODEC_VER or payload.get("scope") != scope:
            return None
        sig_raw = payload.get("sig")
        p_raw = payload.get("postings")
        dl_raw = payload.get("doc_len")
        cd_raw = payload.get("central_dir")
        if not (isinstance(sig_raw, list) and isinstance(p_raw, dict) and isinstance(dl_raw, list) and isinstance(cd_raw, list)):
            return None
        sig_t = tuple(tuple(x) for x in sig_raw)
        postings = p_raw
        doc_len = dict(dl_raw)
        entry = (sig_t, postings, doc_len, cd_raw)
        with _CACHE_LOCK:
            _DISK_CACHE_MEM[ck] = (st.st_mtime, st.st_size, entry)
        return entry
    except Exception:
        return None


def _save_disk_solid_cache(db_key: str, scope: str, hmac_key: bytes, entry: tuple[Any, dict[str, list[tuple[int, float]]], dict[int, int], list[dict[str, Any]]]) -> None:
    if not hmac_key:
        return
    sp = _sidecar_path(db_key, scope)
    if sp is None or sp.is_symlink():
        return
    tmp = sp.with_name(f"{sp.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        sig_t, postings, doc_len, central_dir = entry
        payload = {
            "ver": _DISK_CACHE_CODEC_VER,
            "scope": scope,
            "sig": [list(x) for x in sig_t],
            "postings": postings,
            "doc_len": list(doc_len.items()),
            "central_dir": central_dir,
        }
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(raw) > _MAX_SIDECAR_RAW:
            return
        mac = hmac.new(hmac_key, raw, hashlib.sha256).digest()
        if _zstd is not None:
            blob = _SIDECAR_MAGIC + b"Z" + mac + _zstd.ZstdCompressor(level=1).compress(raw)
        else:
            blob = _SIDECAR_MAGIC + b"L" + mac + zlib.compress(raw, level=1)
        tmp.write_bytes(blob)
        os.replace(tmp, sp)
        st = sp.stat()
        with _CACHE_LOCK:
            _DISK_CACHE_MEM[(db_key, scope)] = (st.st_mtime, st.st_size, entry)
        _prune_sidecars(db_key)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass
_PERIOD_RANGES: dict[str, tuple[int, int]] = {"night_early": (0, 6), "morning": (6, 12), "noon": (11, 14), "afternoon": (12, 19), "evening": (18, 24)}
_PROFILE_CUE_RE = re.compile(r"大学|学院|专业|学校|本科|考研|住在|校区|工作|公司|老家|来自|我在|我是|我家|叫我|外号|群主|朋友|电脑|显卡|手机|高中|大一|大二|大三|大四|宿舍|寝室|住校|岁")
_CLAUSE_SPLIT_RE = re.compile(r"[？?；;。]+|(?:\s*(?:另外|同时|以及|而且|并且|还有|此外|而(?=\s*[\u4e00-\u9fffA-Za-z0-9]))\s*)")
_QUERY_SYNONYMS: dict[str, tuple[float, tuple[str, ...]]] = {
    "学校": (0.75, ("大学", "学院", "校区", "本科")), "大学": (0.65, ("学校", "学院", "校区")),
    "寝室": (0.75, ("宿舍", "住校", "上床", "下桌")), "宿舍": (0.75, ("寝室", "住校", "上床", "下桌", "舍友", "室友")),
    "格局": (0.75, ("上床", "下桌", "宿舍", "寝室", "床位")),
    "学段": (0.75, ("高中", "大学", "本科", "初中", "小学", "大一", "大二", "大三", "大四", "研究生", "学生")),
    "年级": (0.75, ("小学", "初中", "高中", "大一", "大二", "大三", "大四", "本科", "研究生")),
    "省份": (0.70, ("来自", "老家", "住在", "我在", "城市", "地方")),
    "地区": (0.70, ("来自", "老家", "住在", "我在", "地方")),
    "专业": (0.60, ("学院", "本科", "考研")),
    "工作": (0.65, ("公司", "上班", "职业", "实习")), "公司": (0.60, ("工作", "上班", "实习")), "实习": (0.65, ("工作", "公司", "上班")),
    # SURGICAL_FIX(Q16-device-synonyms): high-frequency device synonyms for round-1 recall
    "笔记本": (0.85, ("macbook", "小新", "拯救者", "轻薄本", "电脑")),
    "t:笔记本": (0.85, ("macbook", "小新", "t:拯救者", "t:轻薄本", "电脑")),
    "手机": (0.85, ("iphone", "vivo", "小米", "华为", "折叠屏", "t:折叠屏")),
    "电脑": (0.65, ("显卡", "配置", "主机", "笔记本")), "显卡": (0.65, ("电脑", "配置", "gpu")),
    "硬件": (0.70, ("主板", "硬盘", "显卡", "内存", "电脑", "主机")),
    "存储": (0.65, ("硬盘", "内存", "芯片", "固态")),
    "体育": (0.65, ("体测", "跑步", "长跑", "引体", "跳远", "游泳", "篮球")),
    "比赛": (0.65, ("竞赛", "参赛", "大赛", "冠军")),
    "喝酒": (0.65, ("饮酒", "酒量", "约酒")),
    "gpu": (0.65, ("显卡", "电脑", "配置")), "配置": (0.60, ("电脑", "显卡", "cpu", "gpu")),
    "老家": (0.70, ("籍贯", "家乡", "来自")), "籍贯": (0.70, ("老家", "家乡", "来自")),
    "家乡": (0.70, ("老家", "籍贯", "来自")), "t:哪里人": (0.70, ("老家", "籍贯", "家乡", "来自")),
    # V4.0 universal domain-agnostic everyday hypernym bridges
    "相机": (0.65, ("微单", "单反", "镜头", "索尼", "尼康", "佳能", "富士", "徕卡", "哈苏")),
    "微单": (0.65, ("相机", "机身", "索尼", "尼康", "佳能", "富士")),
    "汽车": (0.65, ("座驾", "自驾", "suv", "电车", "越野", "特斯拉", "比亚迪", "坦克")),
    "座驾": (0.65, ("汽车", "自驾", "越野", "电车", "坦克")),
    "宠物": (0.65, ("养猫", "养狗", "猫", "狗", "渐层", "布偶", "柯基", "柴犬")),
    "外设": (0.65, ("键盘", "鼠标", "耳机", "显示器")),
    "芯片": (0.65, ("主控", "mcu", "imu", "传感器", "单片机", "stm32", "esp32", "rp2040")),
    "主控": (0.65, ("芯片", "mcu", "单片机", "开发板", "stm32", "esp32", "nrf52840", "rp2040")),
}
_CN_STOP_CHARS = frozenset("的了是在我有和就不人他她它这个上们来到时大为子中你说生国年着那要下看天么去能好都也没还吧呢啊哦嘛呀哈草笑真很太更最只又再才把被让给对从向跟比别什怎哪谁多几些点样次条位种事话觉得知道可以应该可能已经还是或者如果因为所以但是然后虽然不过其实自己大家现在今天明天昨天时候地方东西问题意思感觉好像肯定差不多基本完全直接干脆一下一点一些一起一直一定一般一样这么那么怎么什么为什么多少群里聊天记录本群回查用户自述依据请问回答告诉确认提到说过以前之前曾经当时后来最后结果没有不是不会不能吗")
_CN_STOP_BIGRAMS = frozenset({"什么", "怎么", "哪个", "哪些", "哪所", "哪家", "哪位", "多少", "几个", "为什么", "是什么", "有什么", "怎么样", "说过", "提到", "提过", "的话", "回答", "请问", "之前", "以前", "曾经", "当时", "时候", "还是", "或者", "因为", "所以", "但是", "然后", "觉得", "知道", "可以", "这个", "那个", "自己", "本人", "他们", "我们", "你们", "没有", "不是", "有没有", "是不是", "本群", "群里", "回查", "自述", "聊天", "记录", "群友", "记得", "谁是", "是谁", "那是", "这是", "就是", "对方", "刚才", "刚刚", "重新", "再次", "查下", "查查", "记忆", "历史", "核查", "回忆", "一下", "帮我", "给我", "麻烦", "看看", "在哪", "叫啥", "意思", "的命", "直接", "完全", "基本", "应该", "可能", "已经", "如果", "虽然", "我的", "我是", "我在", "我有", "你的", "你是", "他的", "他是", "她的", "她是"})
_GENERIC_NAMES = frozenset({"机器人", "群主", "管理员", "匿名", "系统消息", "人工确认档案", "assistant", "user", "noreply", "bot"})
_COMMON_WORD_ALIASES = frozenset({"开心", "暂定", "荔枝", "黑暗", "快乐", "今天", "昨天", "明天", "喜欢", "晚上", "早上", "中午", "下午", "没有", "不是", "什么", "怎么", "可以", "真的", "确实", "感觉", "知道", "觉得", "一下", "大家", "自己", "朋友", "同学", "老师", "大佬", "手机", "电脑", "游戏", "群友", "测试", "用户", "群聊", "消息", "时间", "地方", "东西", "问题", "睡觉", "吃饭", "上班", "下班", "休息", "好的", "不行", "随便", "无聊", "正常", "hello", "test", "admin", "none", "null", "true", "false", "http", "https", "chat"})
_ZONE_TOKEN_CACHE: OrderedDict[tuple[Any, ...], dict[int, tuple[dict[str, float], int]]] = OrderedDict()
_BASE_INDEX_CACHE: OrderedDict[tuple[Any, ...], "DualAttentionIndex"] = OrderedDict()
_MAX_ZONE_CACHE, _MAX_BASE_CACHE, _MAX_DELTA_FORK, _CACHE_LOCK = 320, 16, 256, Lock()
_WS_RE = re.compile(r"\s+")
_EN_CAMEL_WORD_RE = re.compile(r"[A-Za-z]{3,}")
_EN_CAMEL_SPLIT_RE = re.compile(r"[A-Z]{2,}(?=[a-z]{2,})|[A-Z]+(?=[A-Z][a-z]|[0-9]|\b)|[A-Z]?[a-z]+")
_ALNUM_TOK_RE = re.compile(r"[a-z0-9][a-z0-9_.\-+]*")
_CN_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_VALID_CHAR_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")
_PURE_STICKER_LINE_RE = re.compile(r"^(?:[\s\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]|\[(?:动画表情|QQ表情|表情包?|sticker|emoji|face)[^\]]*\]|\[CQ:face,[^\]]*\])+$", re.I)


def clear_index_caches() -> None:
    with _CACHE_LOCK: _ZONE_TOKEN_CACHE.clear(); _BASE_INDEX_CACHE.clear()

def token_estimate(text: str) -> int:
    if not text:
        return 4
    n_ascii = len(text.encode("ascii", "ignore"))
    return 4 + math.ceil((len(text) - n_ascii) + 0.35 * n_ascii)

def clean_display_name(name: str) -> str:
    if not name:
        return ""
    s = str(name)
    if "\u200b" <= max(s, default="") and _INVISIBLE_RE.search(s):
        s = _INVISIBLE_RE.sub("", s)
    return _WS_RE.sub(" ", s).strip()

def strip_query_scaffolds(query: str) -> str:
    """Strip meta-recall heads & interrogative scaffolds ('是哪个大学的' -> '大学')."""
    if not (q := _INVISIBLE_RE.sub("", str(query or "")).strip()): return ""
    for pat, repl in ((_META_HEAD_RE, " "), (_SCAFFOLD_HEAD_RE, " "), (_SCAFFOLD_TAIL_RE, "")):
        if pat is _SCAFFOLD_HEAD_RE: q = _SCAFFOLD_MID_RE.sub(" ", _AT_NOISE_RE.sub(" ", q).strip())
        for _ in range(3):
            if (nxt := pat.sub(repl, q).strip()) == q: break
            q = nxt
    return _WS_RE.sub(" ", q).strip(" ，,。；;！!？?:：")

def extract_lexemes(text: str, *, is_query: bool = False) -> dict[str, float]:
    raw = str(text or "")
    if not raw:
        return {}
    if not raw.isascii() and _INVISIBLE_RE.search(raw):
        raw = _INVISIBLE_RE.sub("", raw)
    if is_query:
        raw = strip_query_scaffolds(raw) or raw
    w: dict[str, float] = {}
    w_get = w.get
    stop_chars = _CN_STOP_CHARS
    stop_bgs = _CN_STOP_BIGRAMS
    low = raw.lower()
    if raw != low:
        for tok in _EN_CAMEL_WORD_RE.findall(raw):
            parts = _EN_CAMEL_SPLIT_RE.findall(tok)
            if len(parts) > 1:
                for p in parts:
                    if len(p) >= 2:
                        pl = p.lower(); w[pl] = w_get(pl, 0.0) + 0.9
    for rt in _ALNUM_TOK_RE.findall(low):
        tok = rt.strip("._-+")
        if len(tok) >= 2 or tok.isdigit():
            w[tok] = w_get(tok, 0.0) + 1.25
    if not low.isascii():
        for run in _CN_RUN_RE.findall(low):
            n = len(run)
            if n == 1:
                if run not in stop_chars:
                    k = f"u:{run}"; w[k] = w_get(k, 0.0) + 0.45
                continue
            for i in range(n - 1):
                bg = run[i : i + 2]
                if bg in stop_bgs:
                    continue
                if is_query and bg[0] in stop_chars and bg[1] in stop_chars:
                    continue
                w[bg] = w_get(bg, 0.0) + 1.0
            for i in range(n - 2):
                tri = run[i : i + 3]
                if tri[0] in stop_chars and tri[1] in stop_chars and tri[2] in stop_chars:
                    continue
                tk = f"t:{tri}"; w[tk] = w_get(tk, 0.0) + 1.35
            if is_query and n <= 4:
                for ch in run:
                    if ch not in stop_chars:
                        uk = f"u:{ch}"; w[uk] = w_get(uk, 0.0) + 0.25
    if is_query:
        for base, (sw, syns) in _QUERY_SYNONYMS.items():
            if base in w:
                for s in syns:
                    if sw > w_get(s, 0.0):
                        w[s] = sw
    return w

def _valid_alias(token: str, *, allow_numeric_full: bool = False) -> bool:
    t = clean_display_name(token); low = t.lower()
    if not t or low in _GENERIC_NAMES or low in _COMMON_WORD_ALIASES or _PLACEHOLDER_RE.match(t) or _SHORT_NUM_RE.match(low) or not _VALID_CHAR_RE.search(t):
        return False
    if t.isascii():
        if allow_numeric_full and t.isdigit() and 5 <= len(t) <= 7:
            return True
        return len(t) >= 2 and any(c.isalpha() for c in t)
    return len(_VALID_CHAR_RE.findall(t)) >= 2

def _split_query_clauses(query: str) -> list[str]:
    """Split a compound multi-question/multi-event query into 2-4 focused clauses when present."""
    raw = str(query or "").strip()
    if len(raw) < 16:
        return []
    parts = [p.strip(" ，,。；;！!？?:：") for p in _CLAUSE_SPLIT_RE.split(raw) if p and p.strip(" ，,。；;！!？?:：")]
    valid = [p for p in parts if len(extract_lexemes(p, is_query=True)) >= 2]
    if len(valid) >= 2:
        # Also split overly long sub-clauses containing '、' or '，' with distinct sub-events
        expanded: list[str] = []
        for seg in valid:
            if len(seg) >= 26 and ("、" in seg or "，" in seg):
                subs = [s.strip(" ，,、") for s in re.split(r"[，,、]+", seg) if len(extract_lexemes(s, is_query=True)) >= 3]
                if len(subs) >= 2:
                    expanded.extend(subs[:2]); continue
            expanded.append(seg)
        return expanded[:4]
    # Fallback: long comma-separated two-claim query (e.g. "A做了X，又打算做Y，对吗？")
    if len(raw) >= 28 and ("，" in raw or "," in raw):
        cparts = [p.strip(" ，,。；;！!？?:：") for p in re.split(r"[，,]+", raw) if len(extract_lexemes(p, is_query=True)) >= 3]
        if len(cparts) >= 2:
            return cparts[:4]
    return []

def format_msg_line(m: dict[str, Any], *, max_chars: int = 900, reply_mid: int | None = None) -> str:
    txt = _escape_user_body(_LINE_BREAK_RE.sub(" / ", _INVISIBLE_RE.sub("", str(m.get("text") or ""))).strip())
    msum = _LINE_BREAK_RE.sub(" ", _INVISIBLE_RE.sub("", str(m.get("media_summary") or ""))).strip()
    if msum and msum[:16] not in txt:
        txt = f"{txt} [图摘: {msum}]".strip()
    rp = _escape_user_body(_LINE_BREAK_RE.sub(" ", _INVISIBLE_RE.sub("", str(m.get("reply_preview") or ""))).strip())
    if rp and "[引用" not in txt and "[回复" not in txt:
        rtag = f"[回复 m:{reply_mid}: {rp[:36]}]" if reply_mid else f"[回复:{rp[:44]}]"
        txt = f"{rtag} {txt}".strip()
    if len(txt) > max_chars: txt = txt[:max_chars] + "[...已截断]"
    if m.get("recalled"): txt = f"[已撤回] {txt}"
    tag = "@bot" if m.get("role") == "assistant" else f"u:{m['uid']}"
    tm = f"{'~' if m.get('time_estimated') else ''}{datetime.fromtimestamp(m['created'], TZ_CN).strftime('%H:%M')}"
    return f"[m:{m['id']}] {tm} {_safe_display_label(m.get('name') or '') or tag}({tag}): {txt}"

def _render_msgs(msgs: list[dict[str, Any]], *, bot_max_chars: int = 900, ext_to_mid: Mapping[tuple[str, str], int] | None = None, gap_before: Mapping[int, int] | None = None) -> tuple[list[str], dict[int, dict[str, Any]], set[tuple[str, int]]]:
    lines, added, zones, last_day = [], {}, set(), ""
    for m in msgs:
        if (day := datetime.fromtimestamp(m["created"], TZ_CN).strftime("%Y-%m-%d")) != last_day:
            lines.append(f"--- {day} ---"); last_day = day
        if gap_before and (skipped := gap_before.get(m["id"], 0)) > 0:
            lines.append(f"--- (中间省略 {skipped} 条消息) ---")
        mc = bot_max_chars if m.get("role") == "assistant" else 900
        rmid = ext_to_mid.get((m["orig_chat"], m.get("reply_to_ext_id") or "")) if (ext_to_mid and m.get("reply_to_ext_id")) else None
        lines.append(format_msg_line(m, max_chars=mc, reply_mid=rmid)); added[m["id"]] = m; zones.add((m["orig_chat"], m["orig_zone"]))
    return lines, added, zones

def _index_zone_into(
    zmeta: dict[str, Any],
    zmsgs: list[dict[str, Any]],
    postings: dict[str, list[tuple[int, float]]],
    doc_len: dict[int, int],
    *,
    cow_touched: set[str] | None = None,
) -> dict[str, Any]:
    """Tokenize one zone directly into merged postings/doc_len (with optional copy-on-write) & return L2 directory entry."""
    p_get = postings.get
    uid_cnt: Counter[str] = Counter()
    min_ts, max_ts = float("inf"), 0.0
    sample_rare: list[str] = []
    seen_rare: set[str] = set()
    for m in zmsgs:
        mid = m["id"]
        lex = extract_lexemes(_indexable_text(m))
        doc_len[mid] = max(1, int(sum(lex.values()))) if lex else 1
        for t, w in lex.items():
            if (pl := p_get(t)) is None:
                postings[t] = [(mid, w)]
                if cow_touched is not None:
                    cow_touched.add(t)
                if len(sample_rare) < 16 and (t.startswith("t:") or (t.isascii() and len(t) >= 3)):
                    rt = t[2:] if t.startswith("t:") else t
                    if rt not in seen_rare:
                        seen_rare.add(rt); sample_rare.append(rt)
            else:
                if cow_touched is not None and t not in cow_touched:
                    pl = list(pl); postings[t] = pl; cow_touched.add(t)
                pl.append((mid, w))
        ts = float(m["created"])
        if ts < min_ts: min_ts = ts
        if ts > max_ts: max_ts = ts
        if m.get("role") != "assistant" and not m.get("recalled") and m.get("uid"):
            uid_cnt[str(m["uid"])] += 1
    return {
        "orig_chat": zmeta["orig_chat"],
        "orig_zone": int(zmeta["orig_zone"]),
        "state": str(zmeta.get("state") or "current"),
        "msg_count": len(zmsgs),
        "min_ts": 0.0 if min_ts == float("inf") else min_ts,
        "max_ts": max_ts,
        "top_uids": [u for u, _ in uid_cnt.most_common(6)],
        "sample_rare_terms": sample_rare,
    }


class DualAttentionIndex:
    """In-memory BM25 + roster + chapter index supporting O(delta) incremental forks."""

    def __init__(self, *, db_key: str, scope: str, primary_chat: str, is_cross_chat: bool, revision: int, chat_count: int, zone_count: int, chat_names: dict[str, str], zone_origin: dict[int, tuple[str, int]], zone_states: dict[tuple[str, int], str], entries: list[dict[str, Any]], messages: list[dict[str, Any]], postings: dict[str, list[tuple[int, float]]], doc_len: dict[int, int], msg_cost: dict[int, int], delta_count: int = 0, extra_aliases: Mapping[str, Sequence[str]] | None = None, uid_to_canon: Mapping[str, str] | None = None, central_directory: list[dict[str, Any]] | None = None, content_rev: int = 0) -> None:
        self.db_key, self.scope, self.primary_chat, self.is_cross_chat = db_key, scope, primary_chat, is_cross_chat
        self.revision, self.content_rev, self.chat_count, self.zone_count = revision, int(content_rev), chat_count, zone_count
        self.chat_names, self.zone_origin, self.zone_states = chat_names, zone_origin, zone_states
        self.central_directory: list[dict[str, Any]] = list(central_directory or ())
        self._origin_to_vno, self.entries, self.messages, self.msg_by_id = {v: k for k, v in zone_origin.items()}, entries, messages, {m["id"]: m for m in messages}
        self._extra_aliases = {str(u).strip(): tuple(dict.fromkeys(cn for a in als if (cn := clean_display_name(a)))) for u, als in (extra_aliases or {}).items() if str(u).strip()}
        self._uid_to_canon = {str(k).strip(): str(v).strip() for k, v in (uid_to_canon or {}).items() if str(k).strip() and str(v).strip()}
        self._canon_to_uids: dict[str, set[str]] = defaultdict(set)
        for k, v in self._uid_to_canon.items():
            self._canon_to_uids[v].update((k, v))
            if k.isascii(): self._canon_to_uids[v].update((k.lower(), k.upper()))
        self.by_chat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.by_uid: dict[str, list[int]] = defaultdict(list)
        self.directed_edges: dict[tuple[str, str], list[int]] = defaultdict(list)
        self.pos_in_chat: dict[int, tuple[str, int]] = {}
        self.ext_to_mid: dict[tuple[str, str], int] = {}
        self.parent_to_children: dict[int, list[int]] = defaultdict(list)
        self._salience_cache: dict[str, list[tuple[int, float]]] = {}
        self.postings, self.doc_len, self.msg_cost, self.delta_count = postings, doc_len, msg_cost, delta_count
        self.last_msg_id, self.total_docs = max((m["id"] for m in messages), default=0), max(1, len(messages))
        self.latest_ts = max((float(m["created"]) for m in messages), default=0.0)
        self.avg_dl = max(16.0, (sum(doc_len.values()) / self.total_docs) if doc_len else 16.0)
        self.roster, self.alias_to_uids = [], defaultdict(set)
        counts, pcounts, names = Counter(), Counter(), defaultdict(Counter)
        nm_cache: dict[str, str] = {}
        uid_cache: dict[str, str] = {}
        pending_replies: list[tuple[str, str, int]] = []
        for m in messages:
            mid = m["id"]
            oc = m["orig_chat"]
            lst = self.by_chat[oc]
            self.pos_in_chat[mid] = (oc, len(lst)); lst.append(m)
            recalled = bool(m.get("recalled"))
            if not recalled and (r_ext := m.get("reply_to_ext_id")):
                pending_replies.append((oc, r_ext, mid))
            if m.get("role") == "assistant" or not (raw_u := m["uid"]) or raw_u.startswith("bot:"):
                continue
            if (uid := uid_cache.get(raw_u)) is None:
                uid = self._canon_uid(str(raw_u).strip()); uid_cache[raw_u] = uid
            if not recalled:
                self.by_uid[uid].append(mid)
                # V4.6 Forensic #1: fast-path leading @Mention directed interaction edge (O(1) skip for ~78% non-@ msgs)
                txt0 = m["text"]
                if txt0 and txt0[0] in ("@", "[", " ", "\t"):
                    tlist, _ = extract_lead_mentions(txt0)
                    for _, t_uid in tlist:
                        if t_uid:
                            ct = uid_cache.get(t_uid)
                            if ct is None:
                                ct = self._canon_uid(t_uid); uid_cache[t_uid] = ct
                            if ct and ct != uid:
                                self.directed_edges[(uid, ct)].append(mid)
            counts[uid] += 1
            if oc == primary_chat:
                pcounts[uid] += 1
            for nm in (m.get("name"), m.get("sender_card")):
                if not nm:
                    continue
                if (cn := nm_cache.get(nm)) is None:
                    c0 = clean_display_name(nm)
                    cn = c0 if (c0 and c0.lower() not in _GENERIC_NAMES and not _PLACEHOLDER_RE.match(c0)) else ""
                    nm_cache[nm] = cn
                if cn:
                    names[uid][cn] += 1
        if pending_replies:
            want_ext_strs = {r_ext for _, r_ext, _ in pending_replies}
            want_exts = {(oc, r_ext) for oc, r_ext, _ in pending_replies}
            for m in messages:
                if (eid := m["external_id"]) in want_ext_strs and (key := (m["orig_chat"], eid)) in want_exts:
                    self.ext_to_mid[key] = m["id"]
            for oc, r_ext, child_mid in pending_replies:
                if (p_mid := self.ext_to_mid.get((oc, r_ext))) is not None and p_mid != child_mid and not self.msg_by_id[p_mid].get("recalled"):
                    self.parent_to_children[p_mid].append(child_mid)
                    # Also add reply-based directed interaction edge (child_spk -> parent_spk)
                    cm, pm = self.msg_by_id[child_mid], self.msg_by_id[p_mid]
                    if cm.get("role") != "assistant" and pm.get("role") != "assistant":
                        cu = self._canon_uid(cm["uid"]); pu = self._canon_uid(pm["uid"])
                        if cu and pu and cu != pu:
                            self.directed_edges[(cu, pu)].append(child_mid)
        for uid in sorted(counts, key=lambda u: (bool(pcounts[u]), pcounts[u], counts[u]), reverse=True):
            ext = [a for a in self._extra_aliases.get(uid, ()) if a.lower() not in _GENERIC_NAMES and not _PLACEHOLDER_RE.match(a)]
            top = list(dict.fromkeys([*ext, *(n for n, _ in names[uid].most_common(4))]))[:5]
            self.roster.append({"uid": uid, "names": top, "count": counts[uid], "primary": pcounts[uid] > 0})
            for nm in top:
                self._index_alias(uid, nm)
        for raw_u, als in self._extra_aliases.items():
            cu = self._canon_uid(raw_u)
            for nm in als:
                self._index_alias(cu, nm)

    def _canon_uid(self, uid: str) -> str:
        u = str(uid or "").strip()
        if not u: return ""
        return self._uid_to_canon.get(u) or (self._uid_to_canon.get(u.upper()) if u.isascii() else None) or u

    def _expand_uids(self, uids: set[str]) -> set[str]:
        if not uids or not self._canon_to_uids:
            return set(uids)
        out: set[str] = set()
        for u in uids:
            cu = self._canon_uid(u)
            out.add(u); out.add(cu); out.update(self._canon_to_uids.get(cu, ()))
        return out

    def _index_alias(self, uid: str, nm: str) -> None:
        if _valid_alias(nm, allow_numeric_full=True):
            self.alias_to_uids[clean_display_name(nm).lower()].add(uid)
        for tok in _ALIAS_SPLIT_RE.split(nm):
            if _valid_alias(tok):
                self.alias_to_uids[clean_display_name(tok).lower()].add(uid)

    @classmethod
    def from_snapshot(cls, db_key: str, snap: dict[str, Any], *, extra_aliases: Mapping[str, Sequence[str]] | None = None, uid_to_canon: Mapping[str, str] | None = None, disk_cache: bool = True, hmac_key: bytes = b"") -> "DualAttentionIndex":
        msgs, zones, by_vno = snap["messages"], snap["zones"], defaultdict(list)
        for m in msgs:
            by_vno[int(m["zone"])].append(m)
        scope = str(snap["scope"])
        dormant_zones = [z for z in zones if z.get("state") == "dormant"]
        active_zones = [z for z in zones if z.get("state") != "dormant"]
        dormant_sig = tuple(
            (z["orig_chat"], int(z["orig_zone"]), int(z["token_limit"]), len(zm), max((m["id"] for m in zm), default=0), _media_summary_digest(zm))
            for z in dormant_zones
            for zm in (by_vno.get(int(z["no"]), []),)
        )
        postings: dict[str, list[tuple[int, float]]] = {}
        doc_len: dict[int, int] = {}
        central_dir: list[dict[str, Any]] = []
        cow_touched: set[str] | None = None
        solid_hit = False
        if disk_cache and dormant_sig and hmac_key:
            entry = _load_disk_solid_cache(db_key, scope, hmac_key)
            if entry is not None and entry[0] == dormant_sig:
                postings = dict(entry[1])
                doc_len = dict(entry[2])
                central_dir = list(entry[3])
                cow_touched = set()
                solid_hit = True
        if not solid_hit:
            for z in dormant_zones:
                central_dir.append(_index_zone_into(z, by_vno.get(int(z["no"]), []), postings, doc_len))
            if disk_cache and dormant_sig and hmac_key:
                _save_disk_solid_cache(db_key, scope, hmac_key, (dormant_sig, postings, doc_len, central_dir))
                # Switch to copy-on-write before appending active zones so cached dormant lists stay immutable!
                postings = dict(postings)
                doc_len = dict(doc_len)
                central_dir = list(central_dir)
                cow_touched = set()
        for z in active_zones:
            central_dir.append(_index_zone_into(z, by_vno.get(int(z["no"]), []), postings, doc_len, cow_touched=cow_touched))
        p_get = postings.get
        for m in msgs:
            mid = m["id"]
            if mid not in doc_len:
                lex = extract_lexemes(_indexable_text(m))
                doc_len[mid] = max(1, int(sum(lex.values()))) if lex else 1
                for t, w in lex.items():
                    if (pl := p_get(t)) is None:
                        postings[t] = [(mid, w)]
                        if cow_touched is not None:
                            cow_touched.add(t)
                    else:
                        if cow_touched is not None and t not in cow_touched:
                            pl = list(pl); postings[t] = pl; cow_touched.add(t)
                        pl.append((mid, w))
        return cls(db_key=db_key, scope=scope, primary_chat=snap["primary_chat"], is_cross_chat=bool(snap["is_cross_chat"]), revision=int(snap["revision"]), content_rev=int(snap.get("content_rev") or 0), chat_count=int(snap["chat_count"]), zone_count=int(snap["zone_count"]), chat_names=dict(snap["chat_names"]), zone_origin=dict(snap["zone_origin"]), zone_states={(z["orig_chat"], z["orig_zone"]): z["state"] for z in zones}, entries=list(snap["entries"]), messages=list(msgs), postings=postings, doc_len=doc_len, msg_cost={}, delta_count=0, extra_aliases=extra_aliases, uid_to_canon=uid_to_canon, central_directory=central_dir)

    def fork_with_delta(self, new_msgs: list[dict[str, Any]], zones_meta: list[tuple[str, int, str]] | None = None) -> "DualAttentionIndex | None":
        if not new_msgs:
            return self
        if self.delta_count + len(new_msgs) > _MAX_DELTA_FORK or (zones_meta is not None and {(oc, oz): st for oc, oz, st in zones_meta} != self.zone_states):
            return None
        mapped = []
        for m in new_msgs:
            if m["id"] in self.msg_by_id:
                continue
            if (vno := self._origin_to_vno.get((m["orig_chat"], m["orig_zone"]))) is None:
                return None
            mapped.append({**m, "zone": vno})
        if not mapped:
            return self
        new_p, touched, new_dl, new_cost = dict(self.postings), set(), dict(self.doc_len), dict(self.msg_cost)
        for m in mapped:
            lex = extract_lexemes(_indexable_text(m)); new_dl[m["id"]] = max(1, int(sum(lex.values()))) if lex else 1
            for t, w in lex.items():
                if t not in touched:
                    new_p[t] = list(new_p.get(t, ())); touched.add(t)
                new_p[t].append((m["id"], w))
        return DualAttentionIndex(db_key=self.db_key, scope=self.scope, primary_chat=self.primary_chat, is_cross_chat=self.is_cross_chat, revision=self.revision, content_rev=self.content_rev, chat_count=self.chat_count, zone_count=self.zone_count, chat_names=self.chat_names, zone_origin=self.zone_origin, zone_states=self.zone_states, entries=self.entries, messages=sorted([*self.messages, *mapped], key=lambda r: (r["created"], r["id"])), postings=new_p, doc_len=new_dl, msg_cost=new_cost, delta_count=self.delta_count + len(mapped), extra_aliases=self._extra_aliases, uid_to_canon=self._uid_to_canon, central_directory=self.central_directory)

    def resolve_subjects(self, query: str, asker_uid: str = "") -> dict[str, Any]:
        """Resolve UIDs & stripped query (M-P2-11: soft 1st-person, finditer ASCII boundary, filtered aliases)."""
        q = _INVISIBLE_RE.sub("", str(query or "")); q_low, inline_uids, mention_uids, matched = q.lower(), set(_EXPLICIT_UID_RE.findall(q)), set(), []
        hard_uids = set(inline_uids)
        for alias in sorted(self.alias_to_uids, key=len, reverse=True):
            if alias in _COMMON_WORD_ALIASES:
                continue
            hit = (any((m.start() == 0 or not (q_low[m.start() - 1].isascii() and q_low[m.start() - 1].isalnum())) and (m.end() == len(q_low) or not (q_low[m.end()].isascii() and q_low[m.end()].isalnum())) for m in re.finditer(re.escape(alias), q_low)) if alias.isascii() else (alias in q_low))
            if hit:
                mention_uids.update(self.alias_to_uids[alias]); matched.append(alias)
        soft_uids = set(mention_uids)
        is_first_person = False
        if (asker := self._canon_uid(asker_uid)) and not hard_uids and _FIRST_PERSON_RE.search(q):
            is_first_person = True
            (hard_uids if not mention_uids else soft_uids).add(asker)
        stripped = q
        for a in matched:
            stripped = re.sub(rf"(?<![A-Za-z0-9]){re.escape(a)}(?![A-Za-z0-9])" if a.isascii() else re.escape(a), " ", stripped, flags=re.I)
        ambiguous_aliases = [a for a in matched if len(self.alias_to_uids.get(a, ())) > 1]
        return {
            "hard_uids": self._expand_uids(hard_uids),
            "inline_uids": self._expand_uids(inline_uids),
            "soft_uids": self._expand_uids(soft_uids),
            "mention_uids": self._expand_uids(mention_uids),
            "matched_aliases": matched,
            "ambiguous_aliases": ambiguous_aliases,
            "is_first_person": is_first_person,
            "stripped_query": strip_query_scaffolds(stripped),
        }

    def diagnose_zero_postings(self, query: str, subj: dict[str, Any] | None = None) -> tuple[list[str], bool]:
        """Inspect postings DF of distinctive content phrases/terms for Round-1 zero-hit fast-receipt.
        V4.5 precision hardening: never fires on composite topic labels ('兼职与时薪'/'外设与桌搭')
        or generic abstract/synonym-expandable words; requires concrete existence/entity absence."""
        q = _INVISIBLE_RE.sub("", str(query or "")).strip()
        if not q or self.total_docs < 20:
            return [], True
        rs = subj or self.resolve_subjects(q)
        alias_lows = {a.lower() for a in rs.get("matched_aliases", ())}
        is_existence_q = bool(_EXISTENCE_Q_RE.search(q))
        zero_phrases: list[str] = []
        hit_phrases = 0
        # 1. Check explicitly quoted phrases ONLY when they are concrete entities/quotes (NOT composite topic labels like '外设与桌搭')
        for ph in _QUOTED_PHRASE_RE.findall(q):
            p_clean = ph.strip()
            if not p_clean or p_clean.lower() in alias_lows or len(p_clean) < 3:
                continue
            if _COMPOSITE_LABEL_RE.search(p_clean):
                continue
            p_lex = [t for t in extract_lexemes(p_clean, is_query=False) if not t.startswith("u:")]
            if not p_lex:
                continue
            if any(k in p_lex for k in _QUERY_SYNONYMS):
                continue
            tris_or_alnum = [t for t in p_lex if t.startswith("t:") or (t.isascii() and len(t) >= 3)]
            check_terms = tris_or_alnum or p_lex
            if all(not self.postings.get(t) for t in check_terms):
                zero_phrases.append(p_clean)
            else:
                hit_phrases += 1
        if zero_phrases and hit_phrases == 0 and is_existence_q:
            return list(dict.fromkeys(zero_phrases))[:4], False
        # 2. Unquoted distinctive rare trigrams / long ASCII/alnum models ONLY on existence queries with no synonym-expandable abstract words
        if not is_existence_q:
            return [], True
        sq = _DATE_YMD_RE.sub(" ", _DATE_MD_RE.sub(" ", rs.get("stripped_query") or strip_query_scaffolds(q))).strip()
        q_lex_raw = extract_lexemes(sq, is_query=False)
        if any(k in q_lex_raw for k in _QUERY_SYNONYMS):
            return [], True
        q_lex = extract_lexemes(sq, is_query=True)
        strong_terms = [t for t in q_lex if (t.startswith("t:") or (t.isascii() and len(t) >= 4)) and (t[2:] if t.startswith("t:") else t) not in alias_lows]
        if len(strong_terms) >= 2 and all(not self.postings.get(t) for t in strong_terms):
            bgs = [t for t in q_lex if not t.startswith(("u:", "t:")) and not t.isascii() and t not in alias_lows]
            if not bgs or all(len(self.postings.get(b, ())) == 0 for b in bgs):
                pretty = [t[2:] if t.startswith("t:") else t for t in strong_terms[:4]]
                return list(dict.fromkeys(pretty)), False
        return [], True

    def _dedup_hits(self, ranked: list[tuple[int, float]]) -> list[tuple[int, float]]:
        """V4.5 Same-speaker repetitive chatter & copypasta dedup (len>=8) so repeated catchphrases never starve distinct facts."""
        out: list[tuple[int, float]] = []
        seen_fp: set[tuple[str, str]] = set()
        for mid, sc in ranked:
            m = self.msg_by_id.get(mid)
            if m is None:
                continue
            raw_t = re.sub(r"\s+", "", _INVISIBLE_RE.sub("", str(m.get("text") or "")))
            if len(raw_t) >= 8:
                fp = (self._canon_uid(str(m.get("uid") or "")), raw_t[:72])
                if fp in seen_fp:
                    continue
                seen_fp.add(fp)
            out.append((mid, sc))
        return out

    def _speaker_salient_msgs(self, canon_uid: str, top_k: int = 12) -> list[tuple[int, float]]:
        """V4.0 Information-Theoretic Speaker Salience: rank a member's messages by corpus-rarity
        Shannon self-information (top-3 rare-term IDF). Domain-agnostic: suppresses repetitive
        chatter/stickers/copypasta and surfaces high-information personal facts automatically."""
        if (cached := self._salience_cache.get(canon_uid)) is not None:
            return cached[:top_k]
        mids = self.by_uid.get(canon_uid)
        if not mids:
            self._salience_cache[canon_uid] = []
            return []
        N = max(1, self.total_docs)
        rare_df_cap = max(12, N // 220) if N >= 200 else max(3, N // 4)
        scored: list[tuple[int, float]] = []
        seen_fp: set[str] = set()
        for mid in mids:
            m = self.msg_by_id.get(mid)
            if m is None or m.get("recalled"):
                continue
            txt = str(m.get("text") or "").strip()
            if len(txt) < 8 or _PURE_STICKER_LINE_RE.match(txt):
                continue
            fp = re.sub(r"\s+", "", txt)[:48]
            if fp in seen_fp:
                continue
            seen_fp.add(fp)
            lex = extract_lexemes(txt, is_query=False)
            if not lex:
                continue
            rare_idfs: list[float] = []
            for t in lex:
                if t.startswith("u:"):
                    continue
                df = len(self.postings.get(t, ()))
                if 0 < df <= rare_df_cap:
                    idf = math.log(1.0 + (N - df + 0.5) / (df + 0.5))
                    if t.startswith("t:") or (t.isascii() and len(t) >= 3):
                        idf *= 1.15
                    rare_idfs.append(idf)
            if not rare_idfs:
                continue
            rare_idfs.sort(reverse=True)
            top_slice = rare_idfs[:3]
            sal = sum(top_slice) / len(top_slice)
            # Mild structural bonuses for factual specificity (model/number or personal profile cue)
            if _MODEL_ALNUM_RE.search(txt):
                sal *= 1.12
            if _PROFILE_CUE_RE.search(txt):
                sal *= 1.12
            if len(txt) <= 36 and _SHORT_Q_ECHO_RE.search(txt):
                sal *= 0.55
            scored.append((mid, sal))
        scored.sort(key=lambda x: (x[1], x[0]), reverse=True)
        self._salience_cache[canon_uid] = scored[:24]
        return scored[:top_k]

    def _score_single(
        self,
        queries: list[str],
        *,
        asker_uid: str = "",
        explicit_uid: str = "",
        exclude_ids: frozenset[int] = frozenset(),
        inherited_hard_uids: set[str] | None = None,
        inherited_mention_uids: set[str] | None = None,
    ) -> tuple[list[tuple[int, float]], list[tuple[int, float]], bool]:
        raw_all = " ".join(q for q in queries if q)
        subj = self.resolve_subjects(raw_all, asker_uid=asker_uid)
        is_strict_hard = bool(explicit_uid.strip()) or bool(subj.get("is_first_person"))
        hard_uids = self._expand_uids({explicit_uid.strip()}) if explicit_uid.strip() else set(subj["hard_uids"])
        if inherited_hard_uids and not hard_uids:
            hard_uids = set(inherited_hard_uids)
        mention_uids = set(subj["mention_uids"]) or (set(inherited_mention_uids) if inherited_mention_uids else set())
        soft_uids = set(subj["soft_uids"]) | mention_uids
        aliases = [a for a in subj["matched_aliases"] if len(a) >= 2]
        allow_raw_escape = (bool(mention_uids and not hard_uids)) or (
            bool(hard_uids) and not is_strict_hard and bool(_VERIFY_SWAP_RE.search(raw_all))
        )
        q_terms: dict[str, float] = defaultdict(float)
        for q in queries:
            rs = self.resolve_subjects(q, asker_uid=asker_uid)
            for t, w in extract_lexemes(rs["stripped_query"] if rs["matched_aliases"] else strip_query_scaffolds(q), is_query=True).items():
                q_terms[t] = max(q_terms[t], w)
        scores: dict[int, float] = defaultdict(float)
        term_hits: dict[int, int] = defaultdict(int)
        matched_terms_by_mid: dict[int, set[str]] = defaultdict(set)
        term_idf_map: dict[str, float] = {}
        rare_hits: set[int] = set()
        if q_terms:
            N, avgdl = self.total_docs, self.avg_dl
            rare_df_cap = max(4, min(10, N // 800)) if N >= 500 else 0
            for term, qw in q_terms.items():
                if not (plist := self.postings.get(term)) or (idf := math.log(1.0 + (N - len(plist) + 0.5) / (len(plist) + 0.5))) <= 0.05:
                    continue
                term_idf_map[term] = idf
                is_rare = rare_df_cap > 0 and len(plist) <= rare_df_cap and not term.startswith("u:")
                term_boost = 1.45 if (is_rare and len(plist) <= 3) else (1.20 if is_rare else 1.0)
                for mid, tf in plist:
                    if mid not in exclude_ids:
                        scores[mid] += term_boost * qw * idf * (tf * 2.4) / (tf + 1.4 * (0.80 + 0.20 * self.doc_len.get(mid, 12) / avgdl))
                        if not term.startswith("u:"):
                            term_hits[mid] += 1
                            matched_terms_by_mid[mid].add(term)
                        if is_rare:
                            rare_hits.add(mid)
        # V4.6 Forensic #2: Query-time Burst BM25 (<=30s same-speaker split-fact joint co-occurrence bonus, 0ms build cost!)
        if len(matched_terms_by_mid) >= 2:
            by_cu: dict[tuple[str, str], list[tuple[int, float, int]]] = defaultdict(list)
            for mid in matched_terms_by_mid:
                if (m := self.msg_by_id.get(mid)) and m.get("role") != "assistant" and not m.get("recalled"):
                    if (pi := self.pos_in_chat.get(mid)):
                        by_cu[(pi[0], self._canon_uid(m["uid"]))].append((pi[1], float(m["created"]), mid))
            for items in by_cu.values():
                if len(items) < 2:
                    continue
                items.sort()
                run_start = 0
                for idx_i in range(1, len(items) + 1):
                    end_run = (
                        idx_i == len(items)
                        or (items[idx_i][1] - items[idx_i - 1][1]) > 30.0
                        or (items[idx_i][0] - items[idx_i - 1][0]) > 5
                    )
                    if end_run:
                        if idx_i - run_start >= 2:
                            burst_mids = [items[k][2] for k in range(run_start, idx_i)]
                            union_t: set[str] = set()
                            max_single = 0
                            for bm in burst_mids:
                                mt = matched_terms_by_mid[bm]
                                union_t.update(mt)
                                if len(mt) > max_single:
                                    max_single = len(mt)
                            if len(union_t) > max_single:
                                extra_terms = len(union_t) - max_single
                                joint_bonus = min(14.0, 2.2 * extra_terms + 0.28 * sum(term_idf_map.get(t, 1.0) for t in list(union_t)[:6]))
                                for bm in burst_mids:
                                    scores[bm] += joint_bonus
                        run_start = idx_i
        # V4.6 Forensic #1: Directed interaction edge boost when >=2 distinct speakers are named (e.g. "A 对/问/请 B...")
        canon_ment = [self._canon_uid(u) for u in dict.fromkeys(mention_uids) if u]
        canon_ment_uniq = list(dict.fromkeys(canon_ment))
        if len(canon_ment_uniq) >= 2 and self.directed_edges:
            is_dir_q = bool(_DIRECTED_Q_RE.search(raw_all))
            for i_a in range(len(canon_ment_uniq)):
                for i_b in range(len(canon_ment_uniq)):
                    if i_a == i_b:
                        continue
                    edge_mids = self.directed_edges.get((canon_ment_uniq[i_a], canon_ment_uniq[i_b]))
                    if not edge_mids:
                        continue
                    mult = 1.50 if is_dir_q else 1.25
                    for emid in edge_mids:
                        if emid in exclude_ids:
                            continue
                        if emid in scores:
                            scores[emid] *= mult
                        elif is_dir_q and len(edge_mids) <= 8:
                            scores[emid] = 4.5
        # V4.0 Multi-term co-occurrence & exact quoted-phrase precision boost
        quoted_lows = [ph.strip().lower() for ph in _QUOTED_PHRASE_RE.findall(raw_all) if 3 <= len(ph.strip()) <= 24]
        if scores:
            for mid in list(scores):
                if (th := term_hits.get(mid, 0)) >= 2:
                    scores[mid] *= 1.0 + 0.14 * min(4, th - 1)
                if quoted_lows and (m := self.msg_by_id.get(mid)):
                    tl = _indexable_text(m).lower()
                    if any(ql in tl for ql in quoted_lows):
                        scores[mid] *= 1.38
        target_uids = hard_uids or mention_uids
        if target_uids:
            canon_targets = {self._canon_uid(u) for u in target_uids if u}
            if not q_terms:
                for cu in canon_targets:
                    for mid, sal in self._speaker_salient_msgs(cu, top_k=14):
                        if mid not in exclude_ids:
                            scores[mid] = max(scores.get(mid, 0.0), sal)
                for m in self.messages:
                    if m["id"] in exclude_ids or m.get("recalled") or len(m["text"].strip()) < 6:
                        continue
                    cue = 1.8 if _PROFILE_CUE_RE.search(m["text"]) else 1.0
                    if m["uid"] in target_uids:
                        scores[m["id"]] = max(scores.get(m["id"], 0.0), min(2.4, 0.5 + len(m["text"]) / 28.0) * cue)
                    elif aliases and any(a in m["text"].lower() for a in aliases):
                        scores[m["id"]] += 1.6 * cue
            else:
                # V4.5 Distinct-Message Information-Theoretic Dual-Channel Fusion:
                # Deduplicate target BM25 hits BEFORE counting strong hits so repeated chatter ("机械键盘润完轴..." x20)
                # never masks a speaker's unique high-IDF factual messages ("Wooting 60HE+", "North XL", "990 Pro")!
                uniq_target_bm25: list[float] = []
                seen_tb_fp: set[str] = set()
                for mid, sc in sorted(scores.items(), key=lambda x: x[1], reverse=True):
                    m = self.msg_by_id.get(mid)
                    if not m or m["uid"] not in target_uids or m.get("recalled"):
                        continue
                    fp = re.sub(r"\s+", "", str(m.get("text") or ""))[:48]
                    if fp in seen_tb_fp:
                        continue
                    seen_tb_fp.add(fp)
                    uniq_target_bm25.append(sc)
                # Penalize repetitive generic chatter vs high-information rare-token facts via Salience Blend
                strong_uniq_cnt = sum(1 for sc in uniq_target_bm25 if sc >= 11.0)
                if strong_uniq_cnt < 5:
                    # Keep pure salience-only fallback cleanly below genuine BM25 & partner-boosted hits
                    # while giving a strong synergistic boost when a message matches BOTH BM25 AND high speaker salience!
                    top_ub = uniq_target_bm25[0] if uniq_target_bm25 else 0.0
                    cap_sc = min(6.0, top_ub * 0.50) if top_ub > 0 else 3.8
                    for cu in canon_targets:
                        sal_list = self._speaker_salient_msgs(cu, top_k=14)
                        if not sal_list:
                            continue
                        max_sal = max(s for _, s in sal_list) or 1.0
                        for mid, sal in sal_list:
                            if mid in exclude_ids:
                                continue
                            norm_sc = cap_sc * (0.55 + 0.45 * (sal / max_sal))
                            if mid in scores:
                                scores[mid] = max(scores[mid] * 1.32, norm_sc * 1.15)
                            else:
                                scores[mid] = norm_sc
        if not scores:
            return [], [], bool(mention_uids and not hard_uids)
        max_id, adj, raw_adj = max(1, self.last_msg_id), {}, {}
        for mid, sc in scores.items():
            if not (m := self.msg_by_id.get(mid)) or m.get("recalled"):
                continue
            base_mult = 0.42 if m.get("role") == "assistant" else 1.0
            if (tlen := len(m["text"].strip())) >= 12:
                base_mult *= min(1.32, 1.0 + (tlen - 10) / 60.0)
            if tlen <= 36 and _SHORT_Q_ECHO_RE.search(m["text"]):
                base_mult *= 0.50
            rare_mult = 1.25 if mid in rare_hits else 1.0
            rec_mult = 1.0 + 0.16 * (mid / max_id)
            raw_sc = sc * base_mult * rare_mult * rec_mult
            # Keep raw_adj populated across all speakers when allow_raw_escape is enabled (prevents inline-UID concept-swap censorship)
            if not hard_uids or m["uid"] in hard_uids or allow_raw_escape:
                raw_adj[mid] = raw_sc
            if hard_uids and m["uid"] not in hard_uids:
                continue
            if m["uid"] in mention_uids:
                spk_mult = 2.6
            elif m["uid"] in soft_uids:
                spk_mult = 1.8
            else:
                # Conversational-partner proximity: boost messages immediately adjacent (±1, <=90s) to target member's reply
                partner_near = False
                if mention_uids and (pi := self.pos_in_chat.get(mid)):
                    clst, cidx = self.by_chat[pi[0]], pi[1]
                    t0 = m["created"]
                    if (cidx > 0 and clst[cidx - 1]["uid"] in mention_uids and abs(t0 - clst[cidx - 1]["created"]) <= 90.0) or (cidx + 1 < len(clst) and clst[cidx + 1]["uid"] in mention_uids and abs(clst[cidx + 1]["created"] - t0) <= 90.0):
                        partner_near = True
                if partner_near:
                    spk_mult = 1.75
                elif aliases and any(a in m["text"].lower() for a in aliases):
                    spk_mult = 1.45
                else:
                    spk_mult = 1.0
            adj[mid] = raw_sc * spk_mult
        halo: dict[int, float] = {}
        for mid, sc in sorted(adj.items(), key=lambda x: x[1], reverse=True)[:80]:
            if not (pi := self.pos_in_chat.get(mid)):
                continue
            lst, idx = self.by_chat[pi[0]], pi[1]; t0 = lst[idx]["created"]
            for d in (-3, -2, -1, 1, 2, 3):
                if 0 <= (j := idx + d) < len(lst) and not lst[j].get("recalled") and lst[j]["id"] not in exclude_ids and abs(lst[j]["created"] - t0) <= 240.0 and (b := sc * (0.28 / abs(d))) > halo.get(lst[j]["id"], 0.0):
                    halo[lst[j]["id"]] = b
        for mid, hb in halo.items():
            if mid in adj:
                adj[mid] = max(adj[mid], adj[mid] + 0.35 * hb)
            elif not hard_uids or self.msg_by_id[mid]["uid"] in hard_uids:
                adj[mid] = hb
        ranked = self._dedup_hits(sorted(adj.items(), key=lambda x: (x[1], x[0]), reverse=True))
        raw_ranked = self._dedup_hits(sorted(raw_adj.items(), key=lambda x: (x[1], x[0]), reverse=True))
        return ranked, raw_ranked, allow_raw_escape

    def search(self, queries: list[str], *, asker_uid: str = "", explicit_uid: str = "", exclude_ids: frozenset[int] = frozenset(), limit: int = 24, offset: int = 0) -> list[tuple[int, float]]:
        ranked, raw_ranked, has_soft_mention = self._score_single(queries, asker_uid=asker_uid, explicit_uid=explicit_uid, exclude_ids=exclude_ids)
        # Multi-clause round-robin: consistent across pages (Fix M14: paginate AFTER unified ranking!)
        clauses = _split_query_clauses(queries[0]) if len(queries) == 1 else []
        if clauses:
            whole_subj = self.resolve_subjects(queries[0], asker_uid=asker_uid)
            inh_hard = self._expand_uids({explicit_uid.strip()}) if explicit_uid.strip() else set(whole_subj["hard_uids"])
            inh_ment = set(whole_subj["mention_uids"])
            buckets: list[list[tuple[int, float]]] = []
            need = max(16, offset + limit)
            for cl in clauses:
                cl_r, cl_raw, cl_soft = self._score_single([cl], asker_uid=asker_uid, explicit_uid=explicit_uid, exclude_ids=exclude_ids, inherited_hard_uids=inh_hard or None, inherited_mention_uids=inh_ment or None)
                if cl_r:
                    if cl_soft and cl_raw:
                        top_cl = {m for m, _ in cl_r[:2]}
                        raw_ins = [pair for pair in cl_raw[:2] if pair[0] not in top_cl]
                        if raw_ins:
                            cl_r = [cl_r[0], *raw_ins, *cl_r[1:]]
                    buckets.append(cl_r[:need])
            if ranked:
                buckets.append(ranked[:need])
            if buckets:
                merged: list[tuple[int, float]] = []
                seen_m: set[int] = set()
                max_len = max(len(b) for b in buckets)
                for k in range(max_len):
                    for b in buckets:
                        if k < len(b) and b[k][0] not in seen_m:
                            seen_m.add(b[k][0]); merged.append(b[k])
                            if len(merged) >= offset + limit:
                                break
                    if len(merged) >= offset + limit:
                        break
                return merged[offset : offset + limit]
        # Single-clause concept-swap protection: consistent across pages
        if has_soft_mention and raw_ranked:
            top_raw_sc = raw_ranked[0][1]
            top_ids = {m for m, _ in ranked[:6]}
            inject = [(m, sc) for m, sc in raw_ranked[:5] if m not in top_ids and sc >= top_raw_sc * 0.55][:3]
            if inject:
                out = list(ranked[:2])
                seen_m = {m for m, _ in out}
                for pair in inject:
                    if pair[0] not in seen_m:
                        seen_m.add(pair[0]); out.append(pair)
                for pair in ranked[2:]:
                    if pair[0] not in seen_m:
                        seen_m.add(pair[0]); out.append(pair)
                ranked = out
        return ranked[offset : offset + limit]

    def chat_label(self, oc: str) -> str:
        return f"{nm}({oc})" if (nm := clean_display_name(self.chat_names.get(oc) or "")) else oc

    def _render_msgs_mempack(
        self,
        msgs: list[dict[str, Any]],
        *,
        bot_max_chars: int = 900,
        protected_ids: set[int] | None = None,
        gap_before: Mapping[int, int] | None = None,
    ) -> tuple[list[str], dict[int, dict[str, Any]], set[tuple[str, int]]]:
        """L1 MemPack Lossless In-Context Codec:
        - #D chapter header dictionary removes repetitive (u:10-digit-QQ) while preserving readable short names
        - Same-name colliding UIDs & @bot ALWAYS keep inline (u:UID)/(@bot) (zero identity ambiguity!)
        - Same-minute time elision (exact HH:MM on every minute change & hit line; zero mental-math tax!)
        - Leading @Target(UID) stripped to clean action head [→Target] (prevents D143 speaker flip)
        - Same-speaker <=30s same-minute consecutive burst lines folded with ' | m:ID ' (100% verbatim!)
        - LZSS back-reference (=m:first_id) for identical >=24-char repeated messages."""
        # Build chapter speaker table with compact semantic short labels (2-3 chars if unique in chapter!)
        # Safety invariant: duplicate-nickname colliding UIDs & @bot ALWAYS retain inline (u:UID)/(@bot)!
        # Information-theoretic rule: hoist speaker to #D ONLY when appearing >=2 times in the chapter
        # (single-appearance speakers are strictly shorter & zero-lookup-tax when written inline once!).
        uid_to_full: dict[str, str] = {}
        uid_to_disp: dict[str, str] = {}
        uid_freq: Counter[str] = Counter()
        disp_to_uids: dict[str, set[str]] = defaultdict(set)
        full_dn_to_uids: dict[str, set[str]] = defaultdict(set)
        full_colliding: set[str] = set()
        for m in msgs:
            if m.get("role") == "assistant":
                continue
            uid = str(m["uid"])
            uid_freq[uid] += 1
            cu = self._canon_uid(uid)
            dn = _safe_display_label(m.get("name") or "") or uid
            uid_to_full[uid] = dn
            full_dn_to_uids[dn.lower()].add(cu)
        for uid, dn in uid_to_full.items():
            cu = self._canon_uid(uid)
            if len(full_dn_to_uids[dn.lower()]) > 1 or len(self.alias_to_uids.get(dn.lower(), ())) > 1:
                full_colliding.add(uid)
            # Semantic short label: 4 chars for ASCII / 2 chars for Chinese when non-colliding
            base_short = dn[:4] if dn.isascii() else dn[:2]
            short = dn[:6] if uid in full_colliding else (base_short or dn[:4])
            uid_to_disp[uid] = short
            disp_to_uids[short.lower()].add(cu)
            if uid in full_colliding:
                disp_to_uids[short.lower()].add("__dup_global__")
        # If two distinct non-colliding speakers share a 2-char prefix, expand back to up to 5 chars
        for uid, short in list(uid_to_disp.items()):
            if uid not in full_colliding and len(disp_to_uids[short.lower()]) > 1:
                expanded = uid_to_full[uid][:5]
                uid_to_disp[uid] = expanded
                disp_to_uids[expanded.lower()].add(self._canon_uid(uid))

        # Emit #D compact header dictionary ONLY for non-colliding speakers appearing >=2 times
        dict_segs: list[str] = []
        dict_uids: set[str] = set()
        for m in msgs:
            if m.get("role") == "assistant":
                continue
            uid = str(m["uid"])
            if uid in dict_uids or uid in full_colliding or uid_freq[uid] < 2:
                continue
            short = uid_to_disp[uid]
            full_dn = uid_to_full[uid]
            if len(disp_to_uids[short.lower()]) <= 1:
                dict_uids.add(uid)
                dict_segs.append(f"{short}={full_dn}(u:{uid})" if short != full_dn else f"{short}=u:{uid}")
                if len(dict_segs) >= 14:
                    break

        lines: list[str] = []
        if dict_segs:
            lines.append("#D " + "; ".join(dict_segs))

        added: dict[int, dict[str, Any]] = {}
        zones: set[tuple[str, int]] = set()
        seen_long_body: dict[str, int] = {}
        last_day, last_hm = "", ""
        # Track previous folded burst line state
        prev_fold: dict[str, Any] | None = None

        def _flush_fold() -> None:
            nonlocal prev_fold
            if prev_fold is not None:
                lines.append(prev_fold["prefix"] + " | ".join(prev_fold["segs"]))
                prev_fold = None

        for m in msgs:
            mid = m["id"]
            added[mid] = m
            zones.add((m["orig_chat"], m["orig_zone"]))
            dt = datetime.fromtimestamp(m["created"], TZ_CN)
            day = dt.strftime("%Y-%m-%d")
            hm = f"{'~' if m.get('time_estimated') else ''}{dt.strftime('%H:%M')}"
            if day != last_day:
                _flush_fold()
                lines.append(f"--- {day} ---")
                last_day = day
                last_hm = ""
            if gap_before and (skipped := gap_before.get(mid, 0)) > 0:
                _flush_fold()
                lines.append(f"--- (中间省略 {skipped} 条消息) ---")
                last_hm = ""

            is_bot = m.get("role") == "assistant"
            raw_txt = _escape_user_body(_LINE_BREAK_RE.sub(" / ", _INVISIBLE_RE.sub("", str(m.get("text") or ""))).strip())
            tlist, body = extract_lead_mentions(raw_txt) if (not is_bot and raw_txt) else ([], raw_txt)
            msum = _LINE_BREAK_RE.sub(" ", _INVISIBLE_RE.sub("", str(m.get("media_summary") or ""))).strip()
            if msum and msum[:16] not in body:
                body = f"{body} [图摘: {msum}]".strip()
            mc = bot_max_chars if is_bot else 900
            if len(body) > mc:
                body = body[:mc] + "[...已截断]"
            if m.get("recalled"):
                body = f"[已撤回] {body}"

            # LZSS back-reference for repeated >=24-char messages within the chapter (never on protected hit!)
            is_prot = bool(protected_ids and mid in protected_ids)
            if not is_prot and len(body) >= 24 and not m.get("recalled"):
                fp = re.sub(r"\s+", "", body)
                if (orig_mid := seen_long_body.get(fp)) is not None:
                    body = f"=m:{orig_mid}"
                else:
                    seen_long_body[fp] = mid

            # Build speaker label (hoisted >=2x speakers use short form; single-occurrence & colliding retain inline (u:UID); assistant always (@bot)!)
            if is_bot:
                spk_lbl = f"{_safe_display_label(m.get('name') or '') or 'Bot'}(@bot)"
            else:
                uid = str(m["uid"])
                if uid in dict_uids:
                    spk_lbl = uid_to_disp[uid]
                else:
                    spk_lbl = f"{uid_to_full.get(uid, uid)}(u:{uid})"

            # Structured mention & reply thread tags
            tags_parts: list[str] = []
            if tlist:
                t_lbls = []
                for tnm, tuid in tlist[:2]:
                    t_disp = (_safe_display_label(tnm)[:6] if tnm else tuid)
                    if tuid:
                        t_lbls.append(f"{t_disp}(u:{tuid})" if len(disp_to_uids.get(t_disp.lower(), ())) > 1 else t_disp)
                    elif t_disp:
                        t_lbls.append(t_disp)
                if t_lbls:
                    tags_parts.append("→" + ",".join(t_lbls))
            if (rp := _escape_user_body(_LINE_BREAK_RE.sub(" ", _INVISIBLE_RE.sub("", str(m.get("reply_preview") or ""))).strip())):
                rmid = self.ext_to_mid.get((m["orig_chat"], m.get("reply_to_ext_id") or "")) if m.get("reply_to_ext_id") else None
                tags_parts.append(f"回复 m:{rmid}:{rp[:24]}" if rmid else f"回复:{rp[:28]}")
            tag_str = f"[{' '.join(tags_parts)}]" if tags_parts else ""

            # Same-minute time elision (Fix M10: NEVER fold across minute boundary so every @HH:MM is 100% exact!)
            show_hm = (hm != last_hm) or is_prot
            last_hm = hm

            # Fold same-speaker <=30s burst strictly within the SAME minute (and never if body contains "| m:")
            can_fold = (
                prev_fold is not None
                and not is_bot
                and not tag_str
                and not prev_fold["has_tag"]
                and prev_fold["uid"] == m["uid"]
                and prev_fold["hm"] == hm
                and (float(m["created"]) - prev_fold["last_ts"]) <= 30.0
                and len(prev_fold["segs"]) < 4
                and len(body) <= 80
                and "| m:" not in body
                and "| m:" not in prev_fold["segs"][-1]
            )
            if can_fold:
                assert prev_fold is not None
                prev_fold["segs"].append(f"m:{mid} {body}")
                prev_fold["last_ts"] = float(m["created"])
            else:
                _flush_fold()
                t_pref = f"@{hm} " if show_hm else ""
                prefix = f"{t_pref}{spk_lbl}{tag_str}: "
                prev_fold = {
                    "uid": m["uid"], "hm": hm, "last_ts": float(m["created"]),
                    "has_tag": bool(tag_str), "prefix": prefix, "segs": [f"m:{mid} {body}"],
                }
        _flush_fold()
        return lines, added, zones

    def _pack_slice(self, msgs: list[dict[str, Any]], header: str, *, budget: int, seen: set[int], sort_chronological: bool = False, bot_max_chars: int = 900, collapse_stickers: bool = False, collapse_fillers: bool = False, use_mempack: bool = False, protected_ids: set[int] | None = None) -> tuple[str, dict[int, dict[str, Any]], int, set[tuple[str, int]]]:
        chosen_pairs: list[tuple[int, dict[str, Any]]] = []
        used, sticker_run = 16, 0
        # Keep selection budget disciplined so MemPack yields real token savings without over-packing short chapters
        eff_budget = int(budget * 1.12) if use_mempack else budget

        def _msg_cost(m: dict[str, Any]) -> int:
            mid = m["id"]
            if bot_max_chars < 900 and m.get("role") == "assistant":
                return token_estimate(format_msg_line(m, max_chars=bot_max_chars))
            if (c := self.msg_cost.get(mid)) is None:
                c = token_estimate(format_msg_line(m)); self.msg_cost[mid] = c
            return c

        # Fix M16: reserve protected hit messages FIRST so tight budgets never drop the hit itself before context!
        chosen_ids: set[int] = set()
        if protected_ids:
            for idx_i, m in enumerate(msgs):
                mid = m["id"]
                if mid in seen or mid not in protected_ids or mid in chosen_ids:
                    continue
                c = _msg_cost(m)
                if used + c > eff_budget and chosen_pairs:
                    continue
                chosen_pairs.append((idx_i, m)); chosen_ids.add(mid); used += c

        hit_budget_cap = False
        for idx_i, m in enumerate(msgs):
            mid = m["id"]
            if mid in seen or mid in chosen_ids:
                continue
            txt_s = str(m.get("text") or "").strip()
            if collapse_stickers and _PURE_STICKER_LINE_RE.match(txt_s):
                sticker_run += 1
                if sticker_run > 1:
                    continue
            else:
                sticker_run = 0
            if collapse_fillers and not m.get("media_summary") and len(txt_s) <= 4 and _FILLER_LINE_RE.match(txt_s):
                continue
            c = _msg_cost(m)
            if used + c > eff_budget and chosen_pairs:
                hit_budget_cap = True
                break
            chosen_pairs.append((idx_i, m)); chosen_ids.add(mid); used += c
        if not chosen_pairs:
            return "", {}, 0, set()
        if sort_chronological:
            ordered_pairs = sorted(chosen_pairs, key=lambda p: (p[1]["created"], p[1]["id"]))
        else:
            ordered_pairs = sorted(chosen_pairs, key=lambda p: p[0])
        chosen = [m for _, m in ordered_pairs]
        gap_before: dict[int, int] = {}
        if hit_budget_cap and protected_ids and len(ordered_pairs) >= 2:
            for k in range(1, len(ordered_pairs)):
                prev_idx, cur_idx = ordered_pairs[k - 1][0], ordered_pairs[k][0]
                if cur_idx > prev_idx + 1:
                    gap_before[ordered_pairs[k][1]["id"]] = cur_idx - prev_idx - 1
        if use_mempack:
            lines, added, zones = self._render_msgs_mempack(chosen, bot_max_chars=bot_max_chars, protected_ids=protected_ids, gap_before=gap_before or None)
            rendered = header + "\n" + "\n".join(lines)
            real_tok = token_estimate(rendered)
            return rendered, added, real_tok, zones
        lines, added, zones = _render_msgs(chosen, bot_max_chars=bot_max_chars, ext_to_mid=self.ext_to_mid, gap_before=gap_before or None)
        return header + "\n" + "\n".join(lines), added, used, zones

    def build_static_prefix(
        self,
        *,
        hot_budget: int = 1200,
        exclude_ids: frozenset[int] = frozenset(),
        focus_uids: frozenset[str] | None = None,
    ) -> tuple[str, dict[int, dict[str, Any]], int, bool]:
        """KV-cache invariant room prefix (stable roster + entries + H1 first; rare focus_uids supplement AFTER H1)."""
        prim_valid = [m for m in reversed(self.by_chat.get(self.primary_chat, [])) if m["id"] not in exclude_ids and not m.get("recalled")]
        parts, used, rlines, rbudget = [], 0, [], max(240, int(hot_budget * 0.36))
        included_uids: set[str] = set()
        for item in self.roster[: (36 if self.is_cross_chat else 32)]:
            seg = f"u:{item['uid']}={'/'.join(item['names']) or item['uid']}"
            if used + (c := token_estimate(seg)) > rbudget and rlines:
                break
            rlines.append(seg); used += c; included_uids.add(self._canon_uid(str(item["uid"])))
        if rlines:
            parts.append("【成员名册】" + "；".join(rlines))
        if self.entries:
            elines = []
            for e in self.entries[:16]:
                src = f"[来源:{self.chat_label(e['orig_chat'])}] " if self.is_cross_chat else ""
                line = f"[e:{e['id'][:8]}] {src}({e['kind']}/{e['subject']}): {e['content']}"
                if used + (c := token_estimate(line)) > int(hot_budget * 0.65) and elines:
                    break
                elines.append(line); used += c
            if elines:
                parts.append("【已确认人工档案】\n" + "\n".join(elines))
        hblk, visible, hused, _ = self._pack_slice(prim_valid, f"【H1 近期热区 ({self.chat_label(self.primary_chat)})】", budget=max(320, hot_budget - used), seen=set(), sort_chronological=True)
        if hblk:
            parts.append(hblk)
        # Append per-query rare focus_uids AFTER H1 so the top ~2k prefix stays 100% KV-cache invariant across queries!
        extra_used = 0
        if focus_uids:
            want = {self._canon_uid(u) for u in focus_uids if u} - included_uids
            if want:
                xlines = []
                for item in self.roster:
                    if self._canon_uid(str(item["uid"])) in want:
                        seg = f"u:{item['uid']}={'/'.join(item['names']) or item['uid']}"
                        xlines.append(seg); extra_used += token_estimate(seg)
                        if len(xlines) >= 8:
                            break
                if xlines:
                    parts.append("【本轮关注成员补充】" + "；".join(xlines))
        return "\n\n".join(parts), visible, used + hused + extra_used, len(visible) >= sum(1 for m in self.messages if m["id"] not in exclude_ids and not m.get("recalled"))

    def pack_chapters(self, hit_ids: list[int], *, budget: int, already_visible: set[int], before: int = 3, after: int = 8, chronological_chapters: bool = False, use_mempack: bool = False) -> tuple[str, dict[int, dict[str, Any]], int, set[tuple[str, int]]]:
        """V4.6 Two-Stage Skeleton-First Packing + >7d Earliest/Latest Dual Anchor + Relative Time Anchor + Truncated Radar."""
        # Bidirectional reply_to_ext_id thread pulling + same-speaker <=30s burst neighbor inclusion!
        expanded_hits: list[int] = []
        seen_eh: set[int] = set()
        orig_hit_set = set(hit_ids)
        for mid in hit_ids:
            if mid not in seen_eh:
                expanded_hits.append(mid); seen_eh.add(mid)
            m = self.msg_by_id.get(mid)
            if m is None:
                continue
            if (r_ext := m.get("reply_to_ext_id")) and (p_mid := self.ext_to_mid.get((m["orig_chat"], r_ext))) is not None:
                if p_mid not in seen_eh and not self.msg_by_id[p_mid].get("recalled"):
                    expanded_hits.append(p_mid); seen_eh.add(p_mid)
            if (children := self.parent_to_children.get(mid)):
                for c_mid in children[:2]:
                    if c_mid not in seen_eh and not self.msg_by_id[c_mid].get("recalled"):
                        expanded_hits.append(c_mid); seen_eh.add(c_mid)

        # Forensic #6: ONLY on explicit temporal update/comparison queries, guarantee earliest + latest hit (>7d span) in top priority!
        if chronological_chapters:
            by_spk_hits: dict[str, list[tuple[float, int]]] = defaultdict(list)
            for mid in expanded_hits:
                if (m := self.msg_by_id.get(mid)) and m.get("role") != "assistant":
                    by_spk_hits[self._canon_uid(m["uid"])].append((float(m["created"]), mid))
            dual_time_anchors: set[int] = set()
            for spk_list in by_spk_hits.values():
                if len(spk_list) >= 2:
                    spk_list.sort()
                    if (spk_list[-1][0] - spk_list[0][0]) >= 7 * 86400.0:
                        dual_time_anchors.add(spk_list[0][1])
                        dual_time_anchors.add(spk_list[-1][1])
            if dual_time_anchors:
                expanded_hits = [m for m in expanded_hits if m in dual_time_anchors] + [m for m in expanded_hits if m not in dual_time_anchors]

        hit_set = set(expanded_hits)
        # Helper: expand outward skipping pure stickers & <=4-char fillers so laughter floods never eat real context!
        def _eff_bounds(oc: str, pos: int, b_need: int, a_need: int) -> tuple[int, int]:
            lst = self.by_chat[oc]
            n_lst = len(lst)
            lo = pos
            eff = 0
            steps = 0
            while lo > 0 and eff < b_need and steps < b_need * 4 + 4:
                lo -= 1; steps += 1
                t_s = str(lst[lo].get("text") or "").strip()
                if not (_PURE_STICKER_LINE_RE.match(t_s) or (len(t_s) <= 4 and _FILLER_LINE_RE.match(t_s))):
                    eff += 1
            hi = pos
            eff = 0
            steps = 0
            while hi + 1 < n_lst and eff < a_need and steps < a_need * 4 + 4:
                hi += 1; steps += 1
                t_s = str(lst[hi].get("text") or "").strip()
                if not (_PURE_STICKER_LINE_RE.match(t_s) or (len(t_s) <= 4 and _FILLER_LINE_RE.match(t_s))):
                    eff += 1
            return lo, hi

        # Cluster hits into independent intervals using tight Pass-1 skeleton bounds first, then compute Pass-2 expanded bounds
        raw_clusters: list[tuple[int, str, int, int, int, int]] = []  # (rank, oc, skel_lo, skel_hi, exp_lo, exp_hi)
        for ri, mid in enumerate(expanded_hits):
            if (pi := self.pos_in_chat.get(mid)):
                oc, pos = pi
                is_thread_pulled = mid not in orig_hit_set
                s_lo, s_hi = _eff_bounds(oc, pos, 1, 1)
                if is_thread_pulled:
                    e_lo, e_hi = _eff_bounds(oc, pos, 1, 2)
                elif ri < 4:
                    e_lo, e_hi = _eff_bounds(oc, pos, before, min(after, 7))
                elif ri < 7:
                    e_lo, e_hi = _eff_bounds(oc, pos, min(before, 2), min(after, 4))
                else:
                    e_lo, e_hi = s_lo, s_hi
                raw_clusters.append((ri, oc, s_lo, s_hi, e_lo, e_hi))

        # Merge overlapping skeleton intervals per chat (never merge across >6h gap or loose expanded bounds)
        by_c: dict[str, list[tuple[int, int, int, int, int]]] = defaultdict(list)
        for ri, oc, slo, shi, elo, ehi in raw_clusters:
            by_c[oc].append((ri, slo, shi, elo, ehi))
        chapters: list[tuple[int, str, int, int, int, int]] = []
        for oc, ivs in by_c.items():
            lst = self.by_chat[oc]
            merged: list[tuple[int, int, int, int, int]] = []
            for r, slo, shi, elo, ehi in sorted(ivs, key=lambda x: (x[1], x[2])):
                if (
                    merged
                    and slo <= merged[-1][2] + 1
                    and abs(float(lst[slo]["created"]) - float(lst[merged[-1][2]]["created"])) <= 21600.0
                ):
                    pr, pslo, pshi, pelo, pehi = merged[-1]
                    merged[-1] = (min(pr, r), pslo, max(pshi, shi), min(pelo, elo), max(pehi, ehi))
                else:
                    merged.append((r, slo, shi, elo, ehi))
            chapters.extend((r, oc, slo, shi, elo, ehi) for r, slo, shi, elo, ehi in merged)

        ordered_ch = sorted(chapters, key=lambda x: x[0])
        n_ch = len(ordered_ch)
        if not n_ch:
            return "", {}, 0, set()

        # TRUE Two-Stage Skeleton-First Allocation (zero wasted budget!):
        # Pass 1: estimate tight skeleton cost for every independent cluster and guarantee Top-8 clusters fit FIRST.
        def _slice_est_tok(oc: str, lo: int, hi: int) -> int:
            tot_c = 42
            for mm in self.by_chat[oc][lo : hi + 1]:
                mid = mm["id"]
                if (c := self.msg_cost.get(mid)) is None:
                    c = token_estimate(format_msg_line(mm)); self.msg_cost[mid] = c
                tot_c += int(c * 0.90) if use_mempack else c
            return tot_c

        skel_win: list[tuple[int, str, int, int, int, int, int]] = []  # (r, oc, lo, hi, elo, ehi, skel_est)
        for r, oc, slo, shi, elo, ehi in ordered_ch:
            skel_win.append((r, oc, slo, shi, elo, ehi, _slice_est_tok(oc, slo, shi)))

        # Pass 1: select maximum independent clusters that fit in budget (tightening to core-only 1-line for Top-8 when budget is tight!)
        picked: list[list[Any]] = []  # [r, oc, cur_lo, cur_hi, elo, ehi, cur_est]
        est_used = 0
        # If total tight skeletons of Top-8 exceed budget, reserve compact per-cluster cap so Top-8 all get a core line first
        top_n = min(len(skel_win), 8)
        top_skel_sum = sum(x[6] for x in skel_win[:top_n])
        tight_mode = top_skel_sum > int(budget * 0.92)
        for idx_s, item in enumerate(skel_win):
            r, oc, slo, shi, elo, ehi, sc = item
            if tight_mode and idx_s < top_n:
                core_pos = next((self.pos_in_chat[m][1] for m in expanded_hits if m in hit_set and self.pos_in_chat.get(m, ("", -1))[0] == oc and slo <= self.pos_in_chat[m][1] <= shi), slo)
                c1 = _slice_est_tok(oc, core_pos, core_pos)
                if not picked or est_used + c1 <= budget:
                    picked.append([r, oc, core_pos, core_pos, elo, ehi, c1])
                    est_used += c1
                    continue
                break
            if picked and est_used + sc > budget:
                if len(picked) < 8:
                    core_pos = next((self.pos_in_chat[m][1] for m in expanded_hits if m in hit_set and self.pos_in_chat.get(m, ("", -1))[0] == oc and slo <= self.pos_in_chat[m][1] <= shi), slo)
                    c1 = _slice_est_tok(oc, core_pos, core_pos)
                    if est_used + c1 <= budget:
                        picked.append([r, oc, core_pos, core_pos, elo, ehi, c1])
                        est_used += c1
                        continue
                break
            picked.append([r, oc, slo, shi, elo, ehi, sc])
            est_used += sc

        # Pass 2: expand top picked clusters from (slo..shi) toward (elo..ehi) using ACTUAL leftover budget!
        leftover = max(0, budget - est_used)
        for p in picked[:7]:
            if leftover < 60:
                break
            _, oc, cur_lo, cur_hi, elo, ehi, cur_est = p
            if elo < cur_lo or ehi > cur_hi:
                full_est = _slice_est_tok(oc, elo, ehi)
                delta = max(0, full_est - cur_est)
                if delta <= leftover:
                    p[2], p[3], p[6] = elo, ehi, full_est
                    leftover -= delta
                elif leftover >= 120:
                    # Partial balanced expansion proportional to leftover
                    mid_lo = max(elo, cur_lo - 1)
                    mid_hi = min(ehi, cur_hi + 2)
                    mid_est = _slice_est_tok(oc, mid_lo, mid_hi)
                    d2 = max(0, mid_est - cur_est)
                    if d2 <= leftover:
                        p[2], p[3], p[6] = mid_lo, mid_hi, mid_est
                        leftover -= d2

        blocks_timed: list[tuple[float, str]] = []
        added: dict[int, dict[str, Any]] = {}
        zones: set[tuple[str, int]] = set()
        used = 0
        seen = set(already_visible)
        dropped_days: list[str] = []

        for ci, (_, oc, lo, hi, _, _, est_c) in enumerate(picked):
            if used >= budget:
                ts_drop = self.by_chat[oc][lo]["created"]
                dropped_days.append(datetime.fromtimestamp(ts_drop, TZ_CN).strftime("%Y-%m-%d"))
                continue
            rem_now = budget - used
            # Reserve guaranteed floor for remaining picked skeletons so earlier clusters never starve them
            reserve_tail = sum(x[6] for x in picked[ci + 1 :])
            eff_cap = max(80, min(rem_now, max(est_c + 24, rem_now - reserve_tail))) if ci < len(picked) - 1 else rem_now
            first_ts = float(self.by_chat[oc][lo]["created"])
            day_str = datetime.fromtimestamp(first_ts, TZ_CN).strftime("%Y-%m-%d")
            if self.latest_ts > first_ts + 86400.0:
                days_ago = int(round((self.latest_ts - first_ts) / 86400.0))
                rel_tag = f"(#{ci + 1} | {day_str}，距最新记录 {days_ago} 天)"
            else:
                rel_tag = f"(#{ci + 1} | {day_str}，近期)"
            base_hdr = f"【记忆章节 | 来源:{self.chat_label(oc)}】" if self.is_cross_chat else "【记忆章节 | 区间】"
            hdr = f"{base_hdr}{rel_tag}"
            blk, cadd, ctok, cz = self._pack_slice(
                self.by_chat[oc][lo : hi + 1], hdr,
                budget=eff_cap, seen=seen,
                bot_max_chars=260, collapse_stickers=True, collapse_fillers=True,
                use_mempack=use_mempack, protected_ids=hit_set,
            )
            if blk:
                blocks_timed.append((first_ts, blk)); added.update(cadd); seen.update(cadd); zones.update(cz); used += ctok
        for _, oc, slo, _, _, _ in ordered_ch[len(picked) :]:
            dropped_days.append(datetime.fromtimestamp(self.by_chat[oc][slo]["created"], TZ_CN).strftime("%Y-%m-%d"))

        if chronological_chapters and len(blocks_timed) >= 2:
            blocks_timed.sort(key=lambda x: x[0])
        blocks = [b for _, b in blocks_timed]
        if dropped_days:
            uniq_days = list(dict.fromkeys(dropped_days))[:4]
            blocks.append(f"【截断雷达】尚有 {len(dropped_days)} 个独立高分时段（{'、'.join(uniq_days)}）因首轮预算未展开，若当前证据不全请用 keyword/timeline 续查。")
        return "\n\n".join(blocks), added, used, zones

    def expand_neighbor(self, ref_id: int, *, radius: int = 20, budget: int = 2400, already_visible: set[int] | None = None) -> tuple[str, dict[int, dict[str, Any]], int, set[tuple[str, int]]]:
        """Distance-ordered expansion outward from `pos` so `pos+1..5` precede `pos-25` (M-P1-5)."""
        if not (pi := self.pos_in_chat.get(ref_id)):
            return "", {}, 0, set()
        oc, pos = pi; lst, rad = self.by_chat[oc], max(2, min(int(radius or 20), 30))
        order = [lst[i] for i in sorted(range(max(0, pos - rad), min(len(lst), pos + rad + 1)), key=lambda i: (abs(i - pos), 0 if i >= pos else 1))]
        return self._pack_slice(order, f"【邻文展开 m:{ref_id} | 来源:{self.chat_label(oc)}】" if self.is_cross_chat else f"【邻文展开 m:{ref_id}】", budget=budget, seen=already_visible or set(), sort_chronological=True)

    @staticmethod
    def _match_period(dt: datetime, period: str) -> bool:
        if not period or period == "all": return True
        if period == "night": return dt.hour >= 23 or dt.hour < 5
        lo, hi = _PERIOD_RANGES.get(period, (0, 24))
        return lo <= dt.hour < hi

    def detect_timeline_ids(self, query: str, *, hard_uids: set[str] | frozenset[str] = frozenset(), soft_uids: set[str] | frozenset[str] = frozenset(), matched_aliases: Sequence[str] = (), exclude_ids: frozenset[int] = frozenset(), reference_ts: float | None = None) -> list[int]:
        """Resolve explicit/relative date cues ('11月2日'/'昨天'/'上周') and prioritize target member lines + context."""
        q = str(query or "")
        now_dt = datetime.fromtimestamp(reference_ts if reference_ts is not None else time.time(), TZ_CN)
        ymds = {(int(y), int(m), int(d)) for y, m, d in _DATE_YMD_RE.findall(q)}
        mmdds = set() if ymds else {(int(m), int(d)) for m, d in _DATE_MD_RE.findall(q)}
        yms: list[tuple[int, int, str]] = []
        if not ymds and not mmdds:
            rel: list[datetime] = []
            if re.search(r"昨晚|昨天|昨日|昨儿", q): rel.append(now_dt - timedelta(days=1))
            if re.search(r"大前天", q): rel.append(now_dt - timedelta(days=3))
            elif re.search(r"前天", q): rel.append(now_dt - timedelta(days=2))
            if re.search(r"前几天|最近几天|这几天", q): rel.extend(now_dt - timedelta(days=d) for d in range(4, -1, -1))
            wk = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}
            if (mw := re.search(r"上(?:周|星期)([一二三四五六日天])", q)):
                rel.append(now_dt - timedelta(days=now_dt.weekday() + 7 - wk[mw[1]]))
            elif re.search(r"上周|上星期", q):
                lm = now_dt - timedelta(days=now_dt.weekday() + 7); rel.extend(lm + timedelta(days=d) for d in range(7))
            elif re.search(r"这周|本周", q):
                tm = now_dt - timedelta(days=now_dt.weekday()); rel.extend(tm + timedelta(days=d) for d in range(now_dt.weekday() + 1))
            ymds.update((d.year, d.month, d.day) for d in rel)
            if not ymds:
                if re.search(r"上个月|上月", q):
                    pm = now_dt.replace(day=1) - timedelta(days=1); yms.append((pm.year, pm.month, ""))
                elif re.search(r"这个月|本月", q): yms.append((now_dt.year, now_dt.month, ""))
                else:
                    # Fix M11: honor explicit year ("2023年5月") BEFORE bare month ("5月")
                    for ys, ms, qual in re.findall(r"(20\d{2})\s*年\s*(\d{1,2})\s*月(?:份)?(?:\s*(初|上旬|中旬|下旬|底))?(?!\s*\d)", q):
                        if 1 <= (mi := int(ms)) <= 12:
                            yms.append((int(ys), mi, qual or ""))
                    if not yms:
                        for ms, qual in re.findall(r"(?<!\d)(\d{1,2})\s*月(?:份)?(?:\s*(初|上旬|中旬|下旬|底))?(?!\s*\d)", q):
                            if 1 <= (mi := int(ms)) <= 12:
                                yr = now_dt.year if mi <= now_dt.month else (now_dt.year - 1); yms.append((yr, mi, qual or ""))
        if not ymds and not mmdds and not yms: return []
        target_hms = [(int(hh), int(mm)) for hh, mm in _TIME_HM_RE.findall(q)]
        period = "all" if target_hms else ("night_early" if re.search(r"凌晨|半夜|深夜", q) else ("morning" if re.search(r"早上|上午|清晨", q) else ("noon" if re.search(r"中午|午后", q) else ("afternoon" if "下午" in q else ("evening" if re.search(r"晚上|傍晚|夜里|夜间|昨晚", q) else "all")))))
        cands: list[dict[str, Any]] = []
        for m in self.messages:
            if m["id"] in exclude_ids or m.get("recalled"): continue
            dt = datetime.fromtimestamp(m["created"], TZ_CN)
            if not self._match_period(dt, period): continue
            ok = ((dt.year, dt.month, dt.day) in ymds) or ((dt.month, dt.day) in mmdds) or any((dt.year, dt.month) == (y, mo) and (not ql or (ql in ("初", "上旬") and dt.day <= 10) or (ql == "中旬" and 11 <= dt.day <= 20) or (ql in ("下旬", "底") and dt.day >= 21)) for y, mo, ql in yms)
            if ok: cands.append(m)
        if not cands: return []
        tuids = set(hard_uids) | set(soft_uids)
        canon_tuids = {self._canon_uid(u) for u in tuids if u}
        alows = [a.lower() for a in matched_aliases if a]
        # Pre-score timeline candidates against query content lexemes + exact HH:MM clock proximity + 2-speaker interaction
        cand_ids = {m["id"] for m in cands}
        q_lex = extract_lexemes(q, is_query=True)
        q_sc: dict[int, float] = {}
        for t, w in q_lex.items():
            if t.startswith("u:"):
                continue
            for mid, tf in self.postings.get(t, ()):
                if mid in cand_ids:
                    q_sc[mid] = q_sc.get(mid, 0.0) + w * tf
        if target_hms:
            for m in cands:
                dt = datetime.fromtimestamp(m["created"], TZ_CN)
                m_min = dt.hour * 60 + dt.minute
                best_diff = min(abs(m_min - (th * 60 + tm)) for th, tm in target_hms)
                if best_diff <= 15:
                    q_sc[m["id"]] = q_sc.get(m["id"], 0.0) + (40.0 - 1.5 * best_diff)
        if len(canon_tuids) >= 2:
            # Boost turns where >=2 mentioned speakers interact within ±4 messages
            for i, m in enumerate(cands):
                cu = self._canon_uid(m["uid"])
                if cu in canon_tuids:
                    lo_i, hi_i = max(0, i - 4), min(len(cands), i + 5)
                    others = {self._canon_uid(cands[j]["uid"]) for j in range(lo_i, hi_i)} & canon_tuids
                    if len(others) >= 2:
                        q_sc[m["id"]] = q_sc.get(m["id"], 0.0) + 12.0

        def _pick_day(day_cands: list[dict[str, Any]], cap: int) -> list[int]:
            if tuids:
                hits = [i for i, m in enumerate(day_cands) if m["uid"] in tuids or (alows and any(al in m["text"].lower() for al in alows))]
                if hits:
                    kw_hits = sorted((i for i in hits if q_sc.get(day_cands[i]["id"], 0.0) > 0), key=lambda i: (q_sc[day_cands[i]["id"]], i), reverse=True)
                    lim_h = max(12, cap // 2)
                    if len(hits) > lim_h:
                        top_kw = kw_hits[: max(8, lim_h // 2)]
                        rem_h = max(4, lim_h - len(top_kw))
                        half = max(3, rem_h // 2)
                        rich = sorted(hits, key=lambda i: (len(day_cands[i]["text"].strip()), i), reverse=True)[:half]
                        step = max(1, len(hits) // max(1, half))
                        spread = [hits[k] for k in range(0, len(hits), step)][:half]
                        hits = sorted(set(top_kw) | set(rich) | set(spread))
                    # Fix M15: preserve top keyword hits first before filling remaining daily cap!
                    chosen_idx: set[int] = set()
                    for hi in kw_hits:
                        if len(chosen_idx) >= cap:
                            break
                        chosen_idx.add(hi)
                    for hi in kw_hits:
                        if len(chosen_idx) >= cap:
                            break
                        hc = day_cands[hi]["orig_chat"]
                        for d in (-1, 1):
                            if len(chosen_idx) >= cap:
                                break
                            if 0 <= (ni := hi + d) < len(day_cands) and day_cands[ni]["orig_chat"] == hc:
                                chosen_idx.add(ni)
                    if len(chosen_idx) < cap:
                        rem_pool: set[int] = set()
                        for hi in hits:
                            hc = day_cands[hi]["orig_chat"]
                            for d in (-1, 0, 1):
                                if 0 <= (ni := hi + d) < len(day_cands) and day_cands[ni]["orig_chat"] == hc and ni not in chosen_idx:
                                    rem_pool.add(ni)
                        rem_uniq = sorted(rem_pool)
                        need = cap - len(chosen_idx)
                        if len(rem_uniq) <= need:
                            chosen_idx.update(rem_uniq)
                        else:
                            step = max(1, len(rem_uniq) // max(1, need))
                            chosen_idx.update(rem_uniq[k] for k in range(0, len(rem_uniq), step)[:need])
                    return [day_cands[i]["id"] for i in sorted(chosen_idx)[:cap]]
            lim = min(cap, 90)
            if len(day_cands) <= lim: return [m["id"] for m in day_cands]
            kw_cap = max(1, lim // 2) if lim >= 2 else lim
            kw_all = sorted((i for i, m in enumerate(day_cands) if q_sc.get(m["id"], 0.0) > 0), key=lambda i: (q_sc[day_cands[i]["id"]], i), reverse=True)[:kw_cap]
            kw_set = set(kw_all)
            rem = max(0, lim - len(kw_all))
            if rem > 0:
                step = max(1, len(day_cands) // rem)
                spread_all = [i for i in range(0, len(day_cands), step) if i not in kw_set][:rem]
            else:
                spread_all = []
            return [day_cands[i]["id"] for i in sorted(kw_set | set(spread_all))[:lim]]

        # Multi-date balancing: avoid letting an earlier busy date fill all 110 slots and drop later dates
        by_day: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
        for m in cands:
            dt = datetime.fromtimestamp(m["created"], TZ_CN)
            by_day[(dt.year, dt.month, dt.day)].append(m)
        if len(by_day) >= 2:
            # Fix M12: balanced per-day allocation across the entire month (avoid days 1-6 consuming all 120 slots!)
            per_day = max(2, 120 // len(by_day))
            out_ids: list[int] = []
            for dkey in sorted(by_day):
                out_ids.extend(_pick_day(by_day[dkey], per_day))
            return out_ids[:120]
        return _pick_day(cands, 110)

    def slice_timeline(self, *, date_str: str = "", period: str = "all", position: str = "recent", chat_filter: str = "", uid: str = "", offset: int = 0, budget: int = 2400, already_visible: set[int] | None = None) -> tuple[str, dict[int, dict[str, Any]], int, set[tuple[str, int]]]:
        tc, ds = chat_filter.strip(), str(date_str or "").strip()
        pool = self.by_chat.get(tc, []) if (tc and tc != "all") else self.messages
        m_ymd, m_ym = _DATE_YMD_RE.search(ds), _DATE_YM_RE.match(ds)
        m_md = None if (m_ymd or m_ym) else (_DATE_MD_RE.search(ds) or re.match(r"^(\d{1,2})[-/.](\d{1,2})$", ds))
        uid_set = self._expand_uids({uid.strip()}) if uid.strip() else set()
        filtered = [m for m in pool if not m.get("recalled") and (dt := datetime.fromtimestamp(m["created"], TZ_CN)) and self._match_period(dt, period) and (not m_ymd or (dt.year, dt.month, dt.day) == (int(m_ymd[1]), int(m_ymd[2]), int(m_ymd[3]))) and (not m_ym or (dt.year, dt.month) == (int(m_ym[1]), int(m_ym[2]))) and (not m_md or (dt.month, dt.day) == (int(m_md[1]), int(m_md[2])))]
        # Fix M13: strictly filter by requested uid — NEVER silently return other speakers under `u:<uid>` header!
        if uid_set:
            filtered = [m for m in filtered if m["uid"] in uid_set]
            if not filtered:
                return "", {}, 0, set()
        ordered = filtered if position == "earliest" else list(reversed(filtered))
        if offset > 0: ordered = ordered[offset:]
        return self._pack_slice(ordered, f"【时间线片段 {ds or position}{f' u:{uid.strip()}' if uid.strip() else ''}】", budget=budget, seen=already_visible or set(), sort_chronological=True)


def _publish_base(key: tuple[Any, ...], idx: DualAttentionIndex) -> DualAttentionIndex:
    """Publish base index, rejecting stale concurrent rebuilds and evicting older revisions for same scope (Fix H4 & M19)."""
    with _CACHE_LOCK:
        ex = _BASE_INDEX_CACHE.get(key)
        if ex is None or (idx.content_rev, idx.last_msg_id) > (ex.content_rev, ex.last_msg_id) or (idx.content_rev == ex.content_rev and idx.last_msg_id == ex.last_msg_id and idx.delta_count == 0):
            if len(key) >= 7:
                db_k, sc_k, rev_k, crev_k, _, idr_k, _ = key[:7]
                stale_keys = [
                    k for k in _BASE_INDEX_CACHE
                    if k != key and len(k) >= 7
                    and k[0] == db_k and k[1] == sc_k
                    and (k[2], k[3], k[5]) <= (rev_k, crev_k, idr_k)
                ]
                for sk in stale_keys:
                    _BASE_INDEX_CACHE.pop(sk, None)
            _BASE_INDEX_CACHE[key] = idx; _BASE_INDEX_CACHE.move_to_end(key)
            while len(_BASE_INDEX_CACHE) > _MAX_BASE_CACHE:
                _BASE_INDEX_CACHE.popitem(last=False)
            return idx
        _BASE_INDEX_CACHE.move_to_end(key); return ex


def _alias_sig(extra_aliases: Mapping[str, Sequence[str]] | None, uid_to_canon: Mapping[str, str] | None) -> int:
    if not extra_aliases and not uid_to_canon:
        return 0
    return hash((tuple((str(k), tuple(str(x) for x in v)) for k, v in sorted((extra_aliases or {}).items())), tuple(sorted((str(k), str(v)) for k, v in (uid_to_canon or {}).items()))))


def get_or_load_index(store: MemoryStore, chat: str, *, cross_chat: bool = False, identity_rev: int = 0, extra_aliases: Mapping[str, Sequence[str]] | None = None, uid_to_canon: Mapping[str, str] | None = None, disk_cache: bool = True) -> tuple[DualAttentionIndex, float]:
    t0, scope = time.perf_counter(), (f"{chat}::all_chats" if cross_chat else chat)
    rev, ccnt, max_id, zcnt = store.all_chats_version(chat) if cross_chat else (lambda v: (v[0], 1, v[1], v[2]))(store.snapshot_version(chat))
    crev = store.content_rev()
    asig = _alias_sig(extra_aliases, uid_to_canon)
    bkey = (store.db_key, scope, rev, crev, ccnt, int(identity_rev), asig)
    with _CACHE_LOCK:
        if (cached := _BASE_INDEX_CACHE.get(bkey)) is not None:
            _BASE_INDEX_CACHE.move_to_end(bkey)
    if cached is not None:
        if cached.last_msg_id == max_id and cached.zone_count == zcnt and cached.content_rev == crev:
            return cached, (time.perf_counter() - t0) * 1000.0
        if max_id > cached.last_msg_id and zcnt == cached.zone_count and cached.content_rev == crev:
            new_msgs, zstates = store.fetch_messages_after(chat, cached.last_msg_id, is_cross_chat=cross_chat)
            if (forked := cached.fork_with_delta(new_msgs, zones_meta=zstates)) is not None:
                return _publish_base(bkey, forked), (time.perf_counter() - t0) * 1000.0
    hmac_key = store.sidecar_hmac_key() if disk_cache else b""
    snap = store.snapshot_all_chats(chat) if cross_chat else store.snapshot(chat)
    built = DualAttentionIndex.from_snapshot(store.db_key, snap, extra_aliases=extra_aliases, uid_to_canon=uid_to_canon, disk_cache=disk_cache, hmac_key=hmac_key)
    return _publish_base((store.db_key, built.scope, built.revision, built.content_rev, built.chat_count, int(identity_rev), asig), built), (time.perf_counter() - t0) * 1000.0
