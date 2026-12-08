# Memory Chunks

**Zero-dependency, lossless Dual-Attention chat memory engine** with **MemPack** context compression, **L0** solid disk caching, cross-alias identity resolution, and verbatim evidence verification.

**零外部依赖的群聊与多轮对话记忆区块引擎**：基于双层自注意力检索（Dual-Attention）+ 三层无损压缩（L0 固实磁盘缓存 / L1 MemPack 上下文无损编码 / L2 区段中央目录）+ 逐字引文防幻觉核验，纯 Python 标准库开箱即用。

---

## Why Memory Chunks?

Traditional "LLM summary memory" permanently destroys model numbers, exact timestamps, who-replied-to-whom attribution, sarcasm, and state updates. Vector-only RAG splits bursty group chats into orphaned chunks and suffers from nickname changes, duplicate display names, and hallucinated citations.

**Memory Chunks** keeps every original message in a single SQLite WAL database and solves real-world group-chat retrieval structurally:

- **Zero Required Dependencies**: Pure Python `>=3.10` standard library (`sqlite3`, `asyncio`, `zlib`/`hmac`/`json`). Optional `zstandard` accelerates L0 cache further.
- **3-Layer Lossless Compression (ZIP-Inspired)**:
  - **L0 Solid Disk Cache (`<db>.<scope>.zonepack.v46`)**: Persists pre-merged dormant-zone inverted postings in **HMAC-SHA256 authenticated JSON** (zero `marshal`, Copy-on-Write for active zones, per-scope LRU pruning). *Threat-model note: the HMAC key is stored in `store_meta` inside the SQLite DB to protect against corruption and external sidecar tampering when the DB is access-controlled; pass `disk_cache=False` in untrusted shared directories where readers can also read the SQLite DB.*
  - **L1 `MemPack` Lossless Codec**: Hoists `>=2x` non-colliding speakers to a compact `#D` header, elides same-minute timestamps, folds `<=30s` same-speaker bursts (`| m:ID`), and deduplicates repeated copypasta via LZSS back-references (`=m:ID`) — saving **22%–28.5% tokens** while keeping **100% verbatim text, exact `HH:MM`, inline `(u:UID)` for colliding names, and `(@bot)` guards**.
  - **L2 Central Directory**: Zero-LLM per-zone metadata (`min_ts/max_ts`, active UIDs, rare terms).
- **Forensic Group-Chat Retrieval**:
  - `@Mention` structured parsing & directed `(speaker, target) -> mids` interaction edges.
  - Same-speaker `<=30s` **Burst BM25** joint scoring & filler/sticker skipping.
  - Bidirectional `reply_to_ext_id` thread pulling & cross-alias / cross-platform `IdentityStore`.
  - Information-theoretic speaker salience fusion + repetitive chatter deduplication.
  - Two-Stage Skeleton-First chapter packing + Truncated Radar + >7d dual temporal anchors.
  - Zero-migration `media_summary` hook for OCR/VLM image captions.
- **Dual-Attention Reader + Smart Gate**:
  - **Fast-First + Smart Gate**: Answers simple factual queries in Round-1 Fast mode and automatically escalates multi-event, temporal-update, duplicate-name, reply-chain, concept-swap, or negation queries to High reasoning.
  - **Verbatim Evidence Verification**: Every cited `m:ID` quote is programmatically verified against visible messages; bot turns (`@bot`) and recalled messages are strictly guarded.
  - **Round-1 Completeness Gate**: Mechanically blocks premature single-clause answers when a multi-date / multi-clause question is only half-answered.
- **Built-in Plug-and-Play MCP Server**: Run `memory-chunks-mcp` to connect Claude Desktop, Cursor, Windsurf, or Antigravity via stdio JSON-RPC 2.0.

---

## Installation

```bash
pip install git+https://github.com/sulfurchi-art/memory-chunks.git
```

Optional faster L0 compression (`zstandard`):

```bash
pip install "memory-chunks[zstd] @ git+https://github.com/sulfurchi-art/memory-chunks.git"
```

---

## 5-Line Quickstart

### 1. Offline Zero-LLM Retrieval & MemPack Compression (No API Key Needed)

```python
from memory_chunks import MemoryChunks

with MemoryChunks("chat.sqlite3") as mem:
    mem.ingest("chat:group:1001", uid="10001", name="Alice", text="Upgraded GPU to RTX 4080 Super yesterday")
    mem.ingest("chat:group:1001", uid="10002", name="Bob", text="@Alice(10001) Nice! How much was it?")
    mem.ingest("chat:group:1001", uid="10001", name="Alice", text="Around 7800 RMB")

    packed = mem.pack_context("chat:group:1001", "What GPU did Alice buy and for how much?", use_mempack=True)
    print(packed["context"])
```

### 2. Full Dual-Attention LLM Recall (DeepSeek / OpenAI / Ollama / vLLM)

```python
import os
from memory_chunks import MemoryChunks

with MemoryChunks(
    "chat.sqlite3",
    base_url="https://api.deepseek.com/v1",
    api_key=os.environ["DEEPSEEK_API_KEY"],
    model="deepseek-chat",
) as mem:
    res = mem.recall_sync("chat:group:1001", "What GPU did Alice buy?")
    print(res["found"], res["text"])
```

### 3. Multimodal Image Summary Backfill (Zero Schema Migration)

```python
mid = mem.ingest("chat:group:1001", uid="10001", name="Alice", text="[Image]", msg_type="image")
mem.backfill_media_summary("chat:group:1001", "Receipt showing RTX 4080 Super, order #88412", msg_id=mid)
```

### 4. Plug into MCP Clients (Claude Desktop / Cursor / Antigravity)

```json
{
  "mcpServers": {
    "memory-chunks": {
      "command": "memory-chunks-mcp",
      "args": ["--db", "/path/to/memory_chunks.sqlite3"],
      "env": {
        "MEMORY_CHUNKS_API_KEY": "your-api-key",
        "MEMORY_CHUNKS_BASE_URL": "https://api.deepseek.com/v1",
        "MEMORY_CHUNKS_MODEL": "deepseek-chat"
      }
    }
  }
}
```

---

## Benchmark Summary (696 Real + Formal-Verified Items)

Evaluated end-to-end across **500 real long-horizon group-chat questions** (1.4k–38k messages) and **5 randomized synthetic worlds** (1.8k–52k messages, 196 programmatically verified ground-truth obligations):

| Metric | Baseline (V0) | **Memory Chunks (V4.6 Smart)** | Improvement |
| :--- | :---: | :---: | :---: |
| **Overall Score (696 items)** | `86.35%` (`601.0 / 696`) | **`93.53%`** (`651.0 / 696`) | **+7.18 pp** |
| **Total Hard FAILs** | `58` | **`18`** | **-69.0%** |
| **Real Chat Suites (500q)** | `87.10%` (`31 FAIL`) | **`91.60%`** (`16 FAIL`) | **+4.50 pp / -48.4% FAIL** |
| **5 Synthetic Worlds (196 theorems)** | `84.44%` (`27 FAIL`) | **`98.47%`** (`2 FAIL`) | **+14.03 pp / -92.6% FAIL** |
| **Avg Reader Tokens (500q)** | `9,985 tok` | **`7,897 tok`** | **-20.9%** |
| **KV Prefix Cache Hit Rate (500q)** | `36.3%` | **`38.8%`** (up to `40.9%`) | **+2.5 pp** |
| **38k Cold Index Load** | `1,378.5 ms` | **`1,021–1,137 ms`** (HMAC-JSON, zero `marshal`) | **-17.5% to -25.9% (safe JSON + HMAC)** |
| **Avg Rounds / Est. Recall Latency (5 worlds)** | `1.63` / `4,319 ms` | **`1.17`** / **`2,146 ms`** | **-28.2% / -50.3%** |

---

## Configuration Switches

Both compression layers are first-class runtime switches:

```python
mem = MemoryChunks(
    "chat.sqlite3",
    mempack=True,      # Toggle L1 MemPack lossless context compression
    disk_cache=True,   # Toggle L0 dormant-zone solid disk cache (.zonepack.v46)
    fast_first=True,   # Enable Round-1 Fast-First reasoning
    smart_gate=True,   # Auto-escalate high-risk queries to High reasoning
)
```

---

## Development & Testing

```bash
pip install -e ".[dev]"
pytest -v
python examples/quickstart_offline.py
```

---

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for details.
