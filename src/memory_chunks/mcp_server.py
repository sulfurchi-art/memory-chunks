"""Zero-dependency stdio JSON-RPC 2.0 MCP Server for Memory Chunks.

Plug directly into Claude Desktop, Cursor, Windsurf, or Antigravity via:
    memory-chunks-mcp --db /path/to/memory.sqlite3

Environment variables (optional, only required for LLM-backed `recall_memory`):
    MEMORY_CHUNKS_API_KEY / DEEPSEEK_API_KEY / OPENAI_API_KEY
    MEMORY_CHUNKS_BASE_URL (default: https://api.deepseek.com/v1)
    MEMORY_CHUNKS_MODEL    (default: deepseek-chat)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from typing import Any

from .client import MemoryChunks

SERVER_INFO = {"name": "memory-chunks", "version": "0.1.2"}
PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "ingest_message",
        "description": "Record a chat message into Memory Chunks (SQLite + incremental index).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "chat_id": {"type": "string", "description": "Room/chat identifier (e.g. chat:group:1001)"},
                "uid": {"type": "string", "description": "Canonical speaker user ID"},
                "name": {"type": "string", "description": "Speaker display name"},
                "text": {"type": "string", "description": "Message text"},
                "message_id": {"type": "string", "description": "Optional external message ID"},
                "role": {"type": "string", "enum": ["user", "assistant"], "default": "user"},
                "reply_to_id": {"type": "string", "description": "Optional replied-to external message ID"},
                "reply_preview": {"type": "string", "description": "Optional short preview of replied message"},
                "media_summary": {"type": "string", "description": "Optional image/media caption or OCR text"},
            },
            "required": ["chat_id", "uid", "name", "text"],
        },
    },
    {
        "name": "search_memory",
        "description": "Offline zero-LLM retrieval returning MemPack-compressed relevant memory chapters.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "chat_id": {"type": "string"},
                "query": {"type": "string"},
                "budget": {"type": "integer", "default": 2400},
                "asker_uid": {"type": "string", "default": ""},
                "use_mempack": {"type": "boolean", "default": True},
            },
            "required": ["chat_id", "query"],
        },
    },
    {
        "name": "recall_memory",
        "description": "Run Dual-Attention LLM recall with verbatim evidence verification (requires API key).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "chat_id": {"type": "string"},
                "query": {"type": "string"},
                "asker_uid": {"type": "string", "default": ""},
                "asker_name": {"type": "string", "default": ""},
            },
            "required": ["chat_id", "query"],
        },
    },
    {
        "name": "backfill_media_summary",
        "description": "Attach an OCR/VLM summary to an existing message without schema migration.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "chat_id": {"type": "string"},
                "summary": {"type": "string"},
                "message_id": {"type": "string", "default": ""},
                "msg_id": {"type": "integer"},
            },
            "required": ["chat_id", "summary"],
        },
    },
]


def _require_str(args: dict[str, Any], key: str) -> str:
    val = str(args.get(key) or "").strip()
    if not val:
        raise ValueError(f"Missing required argument: {key!r}")
    return val


def handle_tool_call(engine: MemoryChunks, name: str, args: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(args, dict):
        raise ValueError("Tool arguments must be a JSON object")
    if name == "ingest_message":
        raw_mid = args.get("message_id")
        if raw_mid is not None and not isinstance(raw_mid, str):
            raise ValueError("Argument 'message_id' must be a string")
        mid = engine.ingest(
            _require_str(args, "chat_id"),
            uid=_require_str(args, "uid"),
            name=_require_str(args, "name"),
            text=_require_str(args, "text"),
            message_id=raw_mid,
            role=str(args.get("role") or "user"),
            reply_to_id=str(args.get("reply_to_id") or ""),
            reply_preview=str(args.get("reply_preview") or ""),
            media_summary=str(args.get("media_summary") or ""),
        )
        return {"ok": True, "msg_id": mid}
    if name == "search_memory":
        budget = max(120, min(16000, int(args.get("budget") or 2400)))
        return engine.pack_context(
            _require_str(args, "chat_id"),
            _require_str(args, "query"),
            budget=budget,
            asker_uid=str(args.get("asker_uid") or ""),
            use_mempack=bool(args.get("use_mempack", True)),
        )
    if name == "recall_memory":
        return engine.recall_sync(
            _require_str(args, "chat_id"),
            _require_str(args, "query"),
            asker_uid=str(args.get("asker_uid") or ""),
            asker_name=str(args.get("asker_name") or ""),
        )
    if name == "backfill_media_summary":
        raw_mid = args.get("msg_id")
        updated = engine.backfill_media_summary(
            _require_str(args, "chat_id"),
            _require_str(args, "summary"),
            message_id=str(args.get("message_id") or ""),
            msg_id=int(raw_mid) if raw_mid is not None else None,
        )
        return {"ok": True, "updated": updated}
    raise ValueError(f"Unknown tool: {name}")


def dispatch_rpc(engine: MemoryChunks, req: dict[str, Any]) -> dict[str, Any] | None:
    req_id = req.get("id")
    method = str(req.get("method") or "")
    raw_params = req.get("params")
    if raw_params is not None and not isinstance(raw_params, dict):
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32602, "message": "Invalid params: expected JSON object"},
        }
    params: dict[str, Any] = raw_params or {}
    if method.startswith("notifications/"):
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        raw_args = params.get("arguments")
        if raw_args is not None and not isinstance(raw_args, dict):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: arguments must be a JSON object"},
            }
        try:
            out = handle_tool_call(engine, str(params.get("name", "")), raw_args or {})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}]},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Memory Chunks stdio MCP server")
    parser.add_argument("--db", default=os.environ.get("MEMORY_CHUNKS_DB", "memory_chunks.sqlite3"))
    parser.add_argument("--no-mempack", action="store_true")
    parser.add_argument("--no-disk-cache", action="store_true")
    ns = parser.parse_args(argv)

    # Fix H3 & M26: enable provider whenever ANY key OR base_url (e.g. keyless local Ollama) is configured,
    # delegating paired key+URL resolution directly to OpenAICompatProvider!
    has_llm_env = bool(
        os.environ.get("MEMORY_CHUNKS_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("MEMORY_CHUNKS_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
    )
    from .providers import OpenAICompatProvider
    engine = MemoryChunks(
        ns.db,
        llm_call=OpenAICompatProvider() if has_llm_env else None,
        mempack=not ns.no_mempack,
        disk_cache=not ns.no_disk_cache,
    )
    # Ensure UTF-8 stdio on Windows (prevents cp1252/gbk crashes on CJK & emoji JSON-RPC!)
    for stream in (sys.stdin, sys.stdout):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    max_line_bytes = 2 * 1024 * 1024
    try:
        for line in sys.stdin:
            if len(line) > max_line_bytes:
                err_resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request: line exceeds 2 MiB limit"}}
                sys.stdout.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                continue
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                err_resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
                sys.stdout.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                continue
            if not isinstance(req, dict):
                err_resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request: expected JSON object"}}
                sys.stdout.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                continue
            resp = dispatch_rpc(engine, req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
    finally:
        engine.close()


if __name__ == "__main__":
    main()
