# Changelog

All notable changes to `rschunk` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] — 2026-12-29

### Security

- Upgraded `pyo3` from `0.25.1` to `0.30.1` (migrating `py.allow_threads` to `py.detach`), resolving `RUSTSEC-2026-0176` (`GHSA-36hh-v3qg-5jq4`) and `RUSTSEC-2026-0177` (`GHSA-chgr-c6px-7xpp`), reducing `Cargo.lock` from 54 to 48 `crates.io` packages, and supporting CPython 3.14/3.15 in PyO3.
- Replaced predictable temporary filenames with `tempfile::NamedTempFile::new_in` (CSPRNG filename, `O_EXCL`, Unix `0600` owner-only permissions, RAII cleanup) and used `symlink_metadata` so symlink destinations are atomically replaced rather than followed.
- Added `max_line_bytes` single-line cap (default `64 MiB`), direct single-line streaming for oversized or high-amplification records, an aggregate estimated per-batch output budget (`4 × max_batch_bytes`), and optional `fsync: bool = False` before atomic rename.
- Fixed underscore word-boundary redaction bypasses (`aws_AKIA...`, `my_sk-proj-...`, `prod_ghp_...`, `host_192.168.10.42`, `tel_415-555-0199`, `alice@example.com_suffix`), added `sk_live_` / `sk_test_`, non-minified JWT payloads (`e[yw]...`), unseparated E.164 international phone numbers (`+[1-9][0-9]{7,14}`), accented Latin emails (`\u00C0-\u024F`), CJK-adjacent tokens, and multi-octet IPv4 boundary rejection (`1.2.3.4.5`).
- Pinned all GitHub Actions in `ci.yml` and `release.yml` to immutable 40-char commit SHAs, added explicit `permissions: contents: read` and a `cargo-audit` job to `ci.yml`, and added clean-venv wheel smoke tests in `release.yml`.
- Added `SECURITY.md` documenting supported versions, reporting instructions, redaction limitations, and resource bounds.

### Changed

- Split `src/pipeline.rs` into focused `src/io_util.rs`, `src/jsonl.rs`, and `src/pipeline.rs` with `PipelineOptions` and deduplicated chunk emission.
- Short-circuited `CharChunkPlan` / `for_each_char_chunk` when `text.len() <= chunk_size` and eliminated double scanning of non-ASCII text.
- Interned Python dict keys via `pyo3::intern!`, cutting `process_batch` FFI overhead from `566 ms` to `234 ms` on the 120k-doc benchmark (`296.5 ms` vs `638.8 ms` total).
- Rejected `bool` values passed for integer parameters with `TypeError` and negative integers with `ValueError`.
- Migrated `pyproject.toml` to PEP 639 `license = "MIT"` / `license-files = ["LICENSE"]` and set `requires-python = ">=3.10,<3.16"`.
- Pinned Hugging Face dataset revision SHA in `scripts/prepare_dataset.py`.

### Fixed

- Sorted directory listings in `test_invalid_field_and_malformed_jsonl_preserve_existing_output` to fix non-deterministic filesystem order failures on Linux/macOS CI.

## [0.1.0] — 2026-12-28

### Added

- Rust core (`_rschunk`) built with PyO3 `0.25.1`, Rayon, linear-time `regex` (`LazyLock<RegexSet>`), `serde` / `serde_json`, `same-file`, and `thiserror`.
- Pattern-based redaction for JWTs, supported API key prefixes (`sk-`, `ghp_`, `github_pat_`, `AKIA`/`ASIA`), email addresses, valid-octet IPv4 addresses, and separated/international phone numbers with per-category stats.
- Deterministic overlapping text chunking in `chars` (Unicode scalar values) and `words` (whitespace-split) modes.
- GIL-released PyO3 bindings: `redact_text`, `chunk_text`, `process_batch`, and streaming `process_jsonl_file`.
- Zero-DOM streaming JSONL parser with custom `Cow`-borrowing visitors (`BorrowedCowStr`, `MaybeBorrowedStr`), contiguous reusable micro-batch arena, and borrowed `ChunkRecordRef` serialization.
- Dual micro-batch limits (`batch_size` and `max_batch_bytes`) with buffer shrinking after oversized records.
- Input/output path collision protection (raw path, canonical path, and cross-platform hardlink check via `same-file`) and atomic sibling temp-file writes with `Drop` cleanup on failure.
- Overflow-safe `saturating_add` chunk window calculation.
- Typed Python wrapper (`python/rschunk/`), `_rschunk.pyi` stub, and PEP 561 `py.typed` marker.
- Reproducible dataset script (`scripts/prepare_dataset.py`) using public `fancyzhx/ag_news` with deterministic synthetic PII injection.
- Labeled synthetic redaction evaluation (`benchmarks/eval_redaction.py`) reporting per-category TP/FP/FN/Precision/Recall/F1.
- Multi-size benchmark suite (`benchmarks/run_benchmark.py`) comparing original stdlib Python, optimized `orjson` Python (1T & MP), Rust 1T, and Rust Rayon, plus CPU scaling sweep, layer breakdown, CSV export, and dark-theme charts.
- Multi-OS GitHub Actions CI (`.github/workflows/ci.yml`) building release wheels, validating `sdist` with `twine check`, and running `pytest` inside clean virtualenvs.
- PyPI Trusted Publishing OIDC release workflow (`.github/workflows/release.yml`).
- Architecture, benchmark methodology, and benchmark report docs in `docs/`.

### Fixed

- Fixed CI failure where `maturin develop --release` ran without an active virtualenv.
- Fixed potential data-loss truncation when `input_path` and `output_path` refer to the same file or hardlink (including Windows NTFS via `same-file`).
- Fixed partial output left behind when `process_jsonl_file` encounters a mid-stream parse or field error.
- Aligned `ChunkRecord.doc_id` type annotation (`Any`) between `python/rschunk/__init__.py` and `_rschunk.pyi`.
