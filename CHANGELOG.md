# Changelog

All notable changes to **Memory Chunks** will be documented in this file.

## [0.1.1] - 2026-12-06

Security, isolation, and correctness hardening for the **V4.6 Smart** engine (addressing all High, Medium, and Low findings from the independent security & reliability audit):

### Security & Integrity
- **Eliminated `marshal` from L0 disk cache**: Replaced the `.zonepack.v46` binary format with **pure JSON + zlib/zstd + cryptographic HMAC-SHA256** (`MC4H`) keyed by a per-database 256-bit random key stored in `store_meta`, plus per-scope sidecar files with LRU pruning (zero CPython segfault risk on tampered sidecars).
- **Strict media-summary quote verification**: `_quote_in_text` now matches only inside raw `media_summary` text instead of the `[图摘: ...]` wrapper, preventing forged evidence quotes from passing verification.
- **Zero unverified fallback when `found=False`**: Both `MemoryService.recall()` and `DualAttentionMemoryBackend.query()` now return a fixed safe notice whenever evidence verification fails instead of leaking unverified LLM output.
- **Prompt-structure spoofing defense**: Stripped `(u:...)` / `(@bot)` tags from user display names, neutralized user-typed `[图摘:` markers, blocked burst folding when `| m:` appears in message text, and rejected generic filler-only quotes (`好的`/`收到`/`嗯` etc.).
- **Strict provider endpoint & API-key pairing**: `OpenAICompatProvider` and `memory-chunks-mcp` now pair `OPENAI_API_KEY` with `https://api.openai.com/v1` and `DEEPSEEK_API_KEY` with `https://api.deepseek.com/v1` (never sending an OpenAI key to DeepSeek), support keyless local Ollama/vLLM when `MEMORY_CHUNKS_BASE_URL` is configured, and support OpenAI `o1`/`o3`/`o4`/`gpt-5` `max_completion_tokens`.
- **Per-database default `IdentityStore` isolation**: Default identity database is now derived per memory DB (`<stem>_identities.sqlite3`, preserving backward compatibility for `memory.sqlite3` + existing `identities.sqlite3`), preventing multi-tenant identity leakage.

### Reliability & Retrieval Accuracy
- **Persistent `content_rev` cache invalidation**: `mark_recalled()` and `backfill_media_summary()` atomically increment `store_meta.content_rev` (without bumping `chats.revision`), wired into index cache keys, prefetch keys, and concurrent `_publish_base` monotonicity checks so recalled messages disappear immediately even after delta forks or across processes.
- **Cross-chat version & read-only hygiene**: `all_chats_version()` excludes synthetic `selfverify_*` chats so cross-chat caches hit reliably; read-only `snapshot()` / `sync_zones()` never creates rows for nonexistent rooms; `query()` with empty `room_id` returns `[]`; `record()` links legacy unlinked messages before advancing `memory_zone_cursor`.
- **Identity & assistant archival fixes**: `MemoryChunks.link_identity()` preserves existing `display_name`/`aliases` when omitted and accepts non-QQ short numeric IDs; empty `message_id` generates unique `assistant:auto:<uuid>` IDs; crash-fallback filter no longer drops normal replies mentioning HTTP error codes.
- **MemPack & timeline precision**: Burst folding strictly enforces same-minute (`HH:MM`) boundaries; halo expansion skips recalled neighbors; explicit `YYYY年M月` queries take priority over bare `M月`; multi-day monthly slicing balances quotas across all active days; `slice_timeline(..., uid=...)` returns empty instead of silently falling back to other speakers; paginated retrieval applies consistent round-robin multi-clause ranking; `fork_with_delta` preserves `central_directory`.
- **MCP & provider edge cases**: Added MCP `ping`, JSON-RPC `-32700` parse error handling, strict string `message_id`, `kb_max_blocks=0` fast return, string `"false"` boolean parsing, `t:` prefix slicing (`t[2:]`), per-request reasoning-param fallback only on matching 400/422 errors, and `content: null` handling.

## [0.1.0] - 2026-12-06

Initial standalone open-source release powered by the **V4.6 Smart** Dual-Attention & MemPack engine:

- **Zero-dependency core**: pure Python standard library (`>=3.10`) with optional `zstandard` speedup.
- **Zero-migration SQLite v1 store**: WAL mode, 16-table schema compatibility, atomic zone rotation, recalled-message exclusion, and zero-migration `media_summary` backfill hook.
- **Forensic group-chat retrieval**:
  - Leading `@Mention` structured parsing & directed `(speaker, target) -> mids` interaction edges.
  - Same-speaker `<=30s` Burst BM25 joint scoring & filler/sticker skipping.
  - Bidirectional `reply_to_ext_id` thread pulling and cross-alias / cross-platform `IdentityStore`.
  - Information-theoretic speaker salience fusion & repetitive chatter deduplication.
- **Two-Stage Skeleton-First packing & Truncated Radar**:
  - Independent cluster merging on skeleton bounds (`<=6h`), Top-8 guaranteed skeletons, relative-time chapter anchors, and explicit >7d dual temporal anchors on update queries.
- **Three-Layer Lossless Compression (L0 / L1 / L2)**:
  - **L0**: Pre-merged dormant-zone solid disk cache (`.zonepack.v46`) with active-zone Copy-on-Write (`-59.1%` cold start on 38k messages).
  - **L1 (`MemPack`)**: Lossless in-context codec (`>=2x` speaker header `#D`, inline `(u:UID)` for colliding names, `(@bot)` guard, exact `@HH:MM`, `<=30s` burst folding, LZSS `=m:ID` dedup; `-22%` to `-28.5%` tokens).
  - **L2**: Zero-LLM per-zone `central_directory`.
- **Dual-Attention Reader + Smart Gate**:
  - Fast-First with high-risk auto-escalation, Round-1 multi-clause/multi-date completeness gate, verbatim quote verification, zero-posting fast-receipt, and lossless `render_recall` handoff.
- **Plug-and-play outer layer**: `MemoryChunks` 5-line facade, stdlib `OpenAICompatProvider`, and zero-dependency `memory-chunks-mcp` stdio MCP server.
