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

SERVER_INFO = {"name": "memory-chunks", "version": "0.1.0"}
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


def handle_tool_call(engine: MemoryChunks, name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "ingest_message":
        mid = engine.ingest(
            args["chat_id"],
            uid=args["uid"],
            name=args["name"],
            text=args["text"],
            message_id=args.get("message_id"),
            role=args.get("role", "user"),
            reply_to_id=args.get("reply_to_id", ""),
            reply_preview=args.get("reply_preview", ""),
            media_summary=args.get("media_summary", ""),
        )
        return {"ok": True, "msg_id": mid}
    if name == "search_memory":
        return engine.pack_context(
            args["chat_id"],
            args["query"],
            budget=int(args.get("budget", 2400)),
            asker_uid=str(args.get("asker_uid", "")),
            use_mempack=bool(args.get("use_mempack", True)),
        )
    if name == "recall_memory":
        return asyncio.run(
            engine.recall(
                args["chat_id"],
                args["query"],
                asker_uid=str(args.get("asker_uid", "")),
                asker_name=str(args.get("asker_name", "")),
            )
        )
    if name == "backfill_media_summary":
        updated = engine.backfill_media_summary(
            args["chat_id"],
            args["summary"],
            message_id=str(args.get("message_id", "")),
            msg_id=args.get("msg_id"),
        )
        return {"ok": True, "updated": updated}
    raise ValueError(f"Unknown tool: {name}")


def dispatch_rpc(engine: MemoryChunks, req: dict[str, Any]) -> dict[str, Any] | None:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}
    if method == "notifications/initialized":
        return None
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
        try:
            out = handle_tool_call(engine, str(params.get("name", "")), params.get("arguments") or {})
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

    has_key = bool(
        os.environ.get("MEMORY_CHUNKS_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )
    engine = MemoryChunks(
        ns.db,
        api_key=None if not has_key else (
            os.environ.get("MEMORY_CHUNKS_API_KEY")
            or os.environ.get("DEEPSEEK_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        ),
        mempack=not ns.no_mempack,
        disk_cache=not ns.no_disk_cache,
    )
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                continue
            resp = dispatch_rpc(engine, req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
    finally:
        engine.close()


if __name__ == "__main__":
    main()
