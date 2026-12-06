"""记忆引擎最小类型兼容层 / Minimal Config & Type Compatibility Layer for Verbatim Memory Engine.

What: 零外部依赖的配置与协议 dataclass
      (`MemoryCfg`, `ProviderCfg`, `StageCfg`, `V2Config`, `Block`, `User`, `Room`,
      `IncomingMessage`, `ToolCall`, `ToolSpec`, `LLMMessage`, `LLMRequest`, `TurnContext`)，
      使 `memory_chunks` 彻底独立运行且零第三方必选依赖。
Typed stdlib `dataclasses` for Memory Chunks.
Inputs: 记忆预算配置、模型阶段映射与单轮对话上下文构造参数。
Outputs: 与原样 `MemoryService` 签名完全一致的轻量 dataclass 实例。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

BlockType = Literal["text", "image", "file", "audio", "video", "quote", "card", "sticker"]
LLMRole = Literal["system", "user", "assistant", "tool"]


@dataclass(slots=True)
class ProviderCfg:
    """Minimal provider descriptor used for KB model template rendering and stage lookup."""

    id: str
    kind: str = "openai_chat"
    model: str = ""
    thinking_tier: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StageCfg:
    """Minimal stage routing descriptor mapping a stage name to a provider and thinking tier."""

    provider_id: str
    fallback_ids: tuple[str, ...] = ()
    thinking_tier: str = ""


@dataclass(slots=True)
class MemoryCfg:
    """Configuration for Dual-Attention memory budgets, cross-chat allowlist, and gated Global KB."""

    enabled: bool = True
    db_path: str = "data/memory.sqlite3"
    cross_chat_read_allowlist: tuple[str, ...] = ()
    judge_enabled: bool = False
    auto_extract: bool = False
    hot_budget: int = 1200
    cold_initial_budget: int = 4800
    cold_total_budget: int = 8800
    max_recall_rounds: int = 3
    fast_first: bool = False
    smart_gate: bool = True
    mempack: bool = True
    disk_cache: bool = True
    kb_enabled: bool = True
    kb_max_blocks: int = 3
    history_window: int = 30
    owner_uids: tuple[str, ...] = ()


@dataclass(slots=True)
class V2Config:
    """Minimal top-level config container consumed by verbatim MemoryService."""

    bot_name: str = "Assistant"
    bot_qq: str = ""
    providers: dict[str, ProviderCfg] = field(default_factory=dict)
    stages: dict[str, StageCfg] = field(default_factory=dict)
    memory: MemoryCfg = field(default_factory=MemoryCfg)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Block:
    """Single message content block (text, image, file, audio, video, quote, card, sticker)."""

    type: BlockType
    text: str = ""
    url: str = ""
    media_id: str = ""
    local_path: str = ""
    filename: str = ""
    mime_type: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class User:
    """Sender identity descriptor for a conversation turn."""

    id: str
    name: str = ""
    qq_uid: str = ""
    openid: str = ""
    role: str = "member"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Room:
    """Conversation room descriptor (group or dm)."""

    id: str
    platform: str = ""
    kind: str = "group"
    name: str = ""
    external_id: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IncomingMessage:
    """Incoming message record passed into MemoryService.prepare and archive_turn."""

    id: str
    room: Room
    sender: User
    blocks: list[Block] = field(default_factory=list)
    timestamp: float = 0.0
    platform: str = ""
    is_mentioned: bool = False
    is_bot: bool = False
    reply_to_id: str = ""
    raw_text: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def plain_text(self) -> str:
        """Return concatenated text blocks or fallback raw_text."""
        parts = [b.text for b in self.blocks if b.type == "text" and b.text]
        return "".join(parts) if parts else self.raw_text


@dataclass(slots=True)
class ToolCall:
    """Tool call invocation descriptor."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""
    thought_signature: str = ""


@dataclass(slots=True)
class ToolSpec:
    """JSON-schema tool specification exposed by MemoryService."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})


@dataclass(slots=True)
class LLMMessage:
    """Single message item in an LLM conversation history."""

    role: LLMRole
    content: str = ""
    blocks: list[Block] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str = ""
    tool_name: str = ""
    thought: str = ""
    thought_signature: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class LLMRequest:
    """Structured LLM completion request issued by MemoryService._default_llm_call."""

    messages: list[LLMMessage]
    system: str = ""
    stage: str = "main"
    tools: list[ToolSpec] = field(default_factory=list)
    thinking_tier: str | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None
    timeout_s: float | None = None
    stream: bool = True
    response_mime_type: str = ""
    enable_google_search: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class TurnContext:
    """Mutable per-turn state populated by MemoryService.prepare and persisted by archive_turn."""

    turn_id: str
    message: IncomingMessage
    room: Room
    sender: User
    started_at: float = 0.0
    system_prompt: str = ""
    memory_context: str = ""
    kb_context: str = ""
    extra_system_prompts: list[str] = field(default_factory=list)
    history_messages: list[LLMMessage] = field(default_factory=list)
    tools: list[ToolSpec] = field(default_factory=list)
    final_text: str = ""
    status: str = "running"
    error: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


__all__ = [
    "Block",
    "BlockType",
    "IncomingMessage",
    "LLMMessage",
    "LLMRequest",
    "LLMRole",
    "MemoryCfg",
    "ProviderCfg",
    "Room",
    "StageCfg",
    "ToolCall",
    "ToolSpec",
    "TurnContext",
    "User",
    "V2Config",
]
