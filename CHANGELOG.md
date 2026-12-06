# Changelog

All notable changes to **Memory Chunks** will be documented in this file.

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
