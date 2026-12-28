# Changelog

All notable changes to `rschunk` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] — 2026-12-28

### Added

- Rust core (`_rschunk`) built with PyO3 `0.25`, Rayon, linear-time `regex` (`LazyLock<RegexSet>`), `serde` / `serde_json`, and `thiserror`.
- Pattern-based redaction for JWTs, supported API key prefixes (`sk-`, `ghp_`, `github_pat_`, `AKIA`/`ASIA`), email addresses, valid-octet IPv4 addresses, and separated/international phone numbers with per-category stats.
- Deterministic overlapping text chunking in `chars` (Unicode scalar values) and `words` (whitespace-split) modes.
- GIL-released PyO3 bindings: `redact_text`, `chunk_text`, `process_batch`, and streaming `process_jsonl_file`.
- Zero-DOM streaming JSONL parser with custom `Cow`-borrowing visitors (`BorrowedCowStr`, `MaybeBorrowedStr`), contiguous reusable micro-batch arena, and borrowed `ChunkRecordRef` serialization.
- Dual micro-batch limits (`batch_size` and `max_batch_bytes`) with buffer shrinking after oversized records.
- Input/output path collision protection (raw path, canonical path, and Unix inode/device check for hardlinks) and atomic sibling temp-file writes with `Drop` cleanup on failure.
- Overflow-safe `saturating_add` chunk window calculation.
- Typed Python wrapper (`python/rschunk/`), `_rschunk.pyi` stub, and PEP 561 `py.typed` marker.
- Reproducible dataset script (`scripts/prepare_dataset.py`) using public `fancyzhx/ag_news` with deterministic synthetic PII injection.
- Labeled synthetic redaction evaluation (`benchmarks/eval_redaction.py`) reporting per-category TP/FP/FN/Precision/Recall/F1.
- Multi-size benchmark suite (`benchmarks/run_benchmark.py`) comparing original stdlib Python, optimized `orjson` Python (1T & MP), Rust 1T, and Rust Rayon, plus CPU scaling sweep, layer breakdown, CSV export, and dark-theme charts.
- Multi-OS GitHub Actions CI (`.github/workflows/ci.yml`) building release wheels, validating `sdist` with `twine check`, and running `pytest` inside clean virtualenvs.
- PyPI Trusted Publishing OIDC release workflow (`.github/workflows/release.yml`).
- Engineering audit, methodology, benchmark report, design decisions, interview guide, publication package, and release readiness docs in `docs/`.

### Fixed

- Fixed CI failure from commit `f3f308e` where `maturin develop --release` ran without an active virtualenv.
- Fixed potential data-loss truncation when `input_path` and `output_path` refer to the same file or hardlink.
- Fixed partial output left behind when `process_jsonl_file` encounters a mid-stream parse or field error.
- Aligned `ChunkRecord.doc_id` type annotation (`Any`) between `python/rschunk/__init__.py` and `_rschunk.pyi`.
