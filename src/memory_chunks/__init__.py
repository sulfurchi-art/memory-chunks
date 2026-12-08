"""Memory Chunks — Zero-dependency Dual-Attention Memory & Lossless MemPack Engine."""

from __future__ import annotations

__version__ = "0.1.2"

from .adapter import (
    DEFAULT_READER_MODEL,
    DEFAULT_REASONING_EFFORT,
    DualAttentionMemoryBackend,
)
from .client import MemoryChunks
from .compat import (
    Block,
    IncomingMessage,
    LLMMessage,
    LLMRequest,
    MemoryCfg,
    ProviderCfg,
    Room,
    StageCfg,
    ToolCall,
    ToolSpec,
    TurnContext,
    User,
    V2Config,
)
from .identity import (
    IdentityStore,
    ResolvedIdentity,
    is_hex_openid,
    is_placeholder_name,
    is_qq_number,
    normalize_id,
    normalize_name,
)
from .index import (
    DualAttentionIndex,
    clear_index_caches,
    extract_lead_mentions,
    extract_lexemes,
    format_msg_line,
    get_or_load_index,
    strip_query_scaffolds,
    token_estimate,
)
from .providers import OpenAICompatProvider, ProviderUsage
from .reader import (
    DUAL_CROSS_CHAT_ADDENDUM,
    DUAL_SYSTEM,
    DualAttentionReader,
    LLMCallFn,
    RecallResult,
    parse_json_object,
    render_recall,
)
from .service import (
    MemoryService,
    RecallSession,
    build_kb_template_vars,
    is_explicit_kb_probe,
)
from .store import (
    DEFAULTS,
    Conflict,
    MemoryStore,
    chat_id,
    is_synthetic_chat,
)

__all__ = [
    "__version__",
    "DEFAULTS",
    "DEFAULT_READER_MODEL",
    "DEFAULT_REASONING_EFFORT",
    "DUAL_CROSS_CHAT_ADDENDUM",
    "DUAL_SYSTEM",
    "Block",
    "Conflict",
    "DualAttentionIndex",
    "DualAttentionMemoryBackend",
    "DualAttentionReader",
    "IdentityStore",
    "IncomingMessage",
    "LLMCallFn",
    "LLMMessage",
    "LLMRequest",
    "MemoryCfg",
    "MemoryChunks",
    "MemoryService",
    "MemoryStore",
    "OpenAICompatProvider",
    "ProviderCfg",
    "ProviderUsage",
    "RecallResult",
    "RecallSession",
    "ResolvedIdentity",
    "Room",
    "StageCfg",
    "ToolCall",
    "ToolSpec",
    "TurnContext",
    "User",
    "V2Config",
    "build_kb_template_vars",
    "chat_id",
    "clear_index_caches",
    "extract_lead_mentions",
    "extract_lexemes",
    "format_msg_line",
    "get_or_load_index",
    "is_explicit_kb_probe",
    "is_hex_openid",
    "is_placeholder_name",
    "is_qq_number",
    "is_synthetic_chat",
    "normalize_id",
    "normalize_name",
    "parse_json_object",
    "render_recall",
    "strip_query_scaffolds",
    "token_estimate",
]
