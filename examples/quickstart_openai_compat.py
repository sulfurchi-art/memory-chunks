"""Live Dual-Attention recall quickstart with any OpenAI-compatible API (DeepSeek/OpenAI/Ollama).

Set environment variables before running:
    export MEMORY_CHUNKS_API_KEY="your-key"
    export MEMORY_CHUNKS_BASE_URL="https://api.deepseek.com/v1"
    export MEMORY_CHUNKS_MODEL="deepseek-chat"
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import time

from memory_chunks import MemoryChunks


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    has_llm = bool(
        os.environ.get("MEMORY_CHUNKS_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("MEMORY_CHUNKS_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
    )
    if not has_llm:
        raise SystemExit("Please set DEEPSEEK_API_KEY, OPENAI_API_KEY, or MEMORY_CHUNKS_BASE_URL.")

    from memory_chunks import OpenAICompatProvider

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "live_demo.sqlite3"
        t0 = time.time() - 86400 * 14
        room = "chat:group:live_01"

        with MemoryChunks(db, llm_call=OpenAICompatProvider()) as mem:
            mem.ingest(room, uid="10001", name="Alice", text="Initial MCU pick is ESP32-S3", created_at=t0)
            mem.ingest(room, uid="10001", name="Alice", text="Switched final MCU to nRF52840 for lower sleep current", created_at=t0 + 86400 * 10)
            res = mem.recall_sync(room, "Did Alice change her MCU pick? What is the final one?")
            print("Found:", res["found"])
            print("Answer:\n", res["text"])
            print("Stats:", mem.stats().get("provider_usage"))


if __name__ == "__main__":
    main()
