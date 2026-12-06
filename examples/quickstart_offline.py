"""Offline zero-LLM quickstart for Memory Chunks (no API key required).

Demonstrates:
1. Message ingestion, <=30s same-speaker bursts, leading @mentions, and replies
2. Cross-alias identity linking
3. Zero-migration media_summary backfill on image messages
4. L1 MemPack lossless context compression vs raw formatting
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import time

from memory_chunks import MemoryChunks


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "demo.sqlite3"
        t0 = time.time() - 3600

        with MemoryChunks(db, mempack=True, disk_cache=True) as mem:
            room = "chat:group:demo_01"

            # 1. Cross-alias identity (nickname change)
            mem.link_identity("10001", display_name="Alice", aliases=["AliOld"])

            # 2. Same-speaker <=30s split-fact burst
            mem.ingest(room, uid="10001", name="Alice", text="Upgraded my workstation GPU yesterday", created_at=t0)
            mem.ingest(room, uid="10001", name="Alice", text="Went with RTX 4080 Super", created_at=t0 + 6)
            mem.ingest(room, uid="10001", name="Alice", text="Paid 7800 RMB total", created_at=t0 + 12)

            # 3. Leading @mention directed interaction + explicit reply_to_id chain
            mem.ingest(
                room,
                uid="10002",
                name="Bob",
                text="@Alice(10001) Let's grab dinner at Bistro 67 tonight!",
                message_id="msg_dinner_01",
                created_at=t0 + 60,
            )
            mem.ingest(
                room,
                uid="10001",
                name="Alice",
                text="Sounds awesome, see you at 7pm!",
                reply_to_id="msg_dinner_01",
                reply_preview="Let's grab dinner at Bistro 67 tonight!",
                created_at=t0 + 75,
            )

            # 4. Multimodal image message + zero-migration OCR/VLM summary backfill
            m_img = mem.ingest(room, uid="10003", name="Carol", text="[Image]", msg_type="image", created_at=t0 + 120)
            mem.backfill_media_summary(room, "Lab whiteboard: firmware baud rate changed to 921600", msg_id=m_img)

            # 5. Compare raw vs L1 MemPack context packing (0 LLM calls)
            raw = mem.pack_context(room, "What GPU did AliOld buy and how much?", use_mempack=False)
            mp = mem.pack_context(room, "What GPU did AliOld buy and how much?", use_mempack=True)

            print("=== MemPack Context (Burst + Cross-Alias) ===")
            print(mp["context"])
            print(f"\nTokens: raw={raw['token_estimate']} -> mempack={mp['token_estimate']} | load={mp['index_load_ms']}ms")

            print("\n=== Multimodal Image Summary Search ===")
            img_hits = mem.search(room, "firmware baud rate")
            for h in img_hits[:3]:
                who = h.get("sender_name") or h.get("name") or h.get("sender_id") or h.get("uid", "")
                txt = h.get("content") or h.get("text") or ""
                print(f"  m:{h['id']} ({who}): {txt}")


if __name__ == "__main__":
    main()
