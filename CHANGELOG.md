# Changelog

All notable changes to **Memory Chunks** will be documented in this file.

## [0.1.3] - 2026-12-09

Targeted security & reliability hardening for **V4.6 Smart** closing all actionable items from the `v0.1.2` verification report:

- **R1 (High) — Hot-context newline spoofing defense**: Flattened `\r`, `\n`, `\u2028`, and `\u2029` to ` / ` in `_format_rec_text` (`reply_preview`), `_format_group_hot_context`, `format_msg_line`, and `_render_msgs_mempack`, eliminating multi-line forged speaker injection in hot context.
- **R2 — NFKC fullwidth/whitespace spoof-tag stripping**: `_safe_display_label` now NFKC-normalizes nicknames before stripping closed/unclosed `(u:...)`, `(uid:...)`, and `(@bot)` variants (blocking `（u:10001）`, `(u：10001)`, `( u:10001)`, `(＠bot)`).
- **R3 — Exact hostname matching for provider key pairing**: `OpenAICompatProvider` now compares `urlparse(raw_url).hostname` strictly against `openai.com`/`*.openai.com` and `deepseek.com`/`*.deepseek.com` instead of URL substring matching.
- **R4 — Broadened pipe `m:` escape**: `_escape_user_body` neutralizes ASCII, fullwidth, and broken-bar pipe variants (`|m :`, `| m：`, `¦ m:`, `｜m:`) as well as fullwidth `[图摘：`.
- **M19 — Cross-`identity_rev` cache eviction**: `_publish_base` now evicts older `(rev, crev, identity_rev)` entries for the same `(db_key, scope)` so new-member arrivals do not fill `_BASE_INDEX_CACHE` with stale snapshots.
- **M16 — Non-contiguous budget gap marker**: `_pack_slice` inserts `--- (中间省略 N 条消息) ---` whenever tight budgets skip intermediate context before a preserved `protected_ids` hit.
- **R6 — Fail-fast `recall_sync()` inside running event loops**: Calling `recall_sync()` from inside a running asyncio loop now raises a clear `RuntimeError` directing callers to `await mem.recall(...)` instead of blocking the outer loop.
- **L0 threat-model documentation**: Explicitly documented in `README.md` that the L0 sidecar HMAC key resides in SQLite `store_meta` (recommend `disk_cache=False` when untrusted parties have direct DB read access).

## [0.1.2] - 2026-12-08

Follow-up hardening pass for **V4.6 Smart** closing all residual audit findings from the `v0.1.1` verification report:

- **Atomic WAL snapshot reads (H4 TOCTOU)**: Wrapped `_build_snapshot`, `snapshot_version`, `all_chats_version`, and `fetch_messages_after` in `BEGIN DEFERRED` read transactions so `chats`/`zones`/`messages`/`content_rev` come from a single consistent SQLite WAL snapshot.
- **Zero unverified `answer` leakage (H2)**: `DualAttentionMemoryBackend.recall_conversation_memory()` (and MCP `recall_memory`) now clears/replaces `answer` with the safe fallback message and empties `evidence` whenever `found=False`.
- **Strict media-placeholder & punctuated-filler guard (H1 / M2)**: `_quote_in_text` strips synthetic media placeholders (`[Image]`, `[图片]`, `[语音]`, etc.) before matching raw message text, and `_validate_evidence` strips punctuation before rejecting filler-only quotes (`好的！`, `收到。`, etc.).
- **Zero key leakage to custom/local URLs & model-aware routing (H3)**: Custom/local `base_url` endpoints (e.g. Ollama `127.0.0.1:11434`) no longer inherit `OPENAI_API_KEY`/`DEEPSEEK_API_KEY`; `MEMORY_CHUNKS_API_KEY` without an explicit URL now routes OpenAI models (`gpt-`/`o1`/`o3`/`o4`) to `api.openai.com`; passing an `OpenAICompatProvider` via `llm_call` preserves `MemoryChunks.provider` stats.
- **Strict frozen-DB immutability (H6)**: `MemoryStore.sidecar_hmac_key()` checks `is_frozen()` before lazy key creation so frozen databases are never written to.
- **Complete anti-spoofing (M1)**: `_SPOOF_TAG_RE` strips unclosed `(u:...` / `(@bot...` tags; MemPack `#D` collision check detects post-sanitization display-name collisions so attackers cannot invert `#D`; `_escape_user_body` escapes `| m:` to `｜ m:`; hot group context (`_format_group_hot_context`) now applies both `_safe_display_label` and `_escape_user_body`.
- **Keyword-first daily & budget-protected packing (M15 / M16 / M19)**: `_pick_day` preserves top keyword hits first before filling remaining daily slots (fixing monthly+person evening hit drops); `_pack_slice` reserves `protected_ids` first under tight budgets; `_publish_base` evicts older `(rev, crev)` cache entries for the same scope.
- **MCP JSON-RPC & CI matrix**: Rejects non-object `params` / `arguments` with `-32602`, non-object/oversized requests with `-32600`, and adds Python 3.13 to GitHub Actions CI.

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
