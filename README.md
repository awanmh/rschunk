# rschunk

[![CI](https://github.com/awanmh/rschunk/actions/workflows/ci.yml/badge.svg)](https://github.com/awanmh/rschunk/actions/workflows/ci.yml)
[![Rust 1.80+](https://img.shields.io/badge/rust-1.80%2B-orange.svg)](https://www.rust-lang.org/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> High-performance, privacy-aware text preprocessing engine for Python and AI pipelines.

**`rschunk`** (`v0.1.0`) offloads streaming JSONL parsing, pattern-based sensitive-data redaction, and deterministic overlapping text chunking from GIL-bound Python to multi-threaded **Rust** (`PyO3` + `Rayon`), keeping a clean, zero-dependency, typed Python API.

---

## 1. Problem Statement

Preprocessing large JSONL corpora before LLM/RAG ingestion in pure Python encounters three practical bottlenecks:

1. **GIL-bound regex scanning:** Standard-library `re` executes serially under the GIL and uses backtracking, creating CPU bottlenecks and potential tail-latency spikes.
2. **Multiprocessing memory & IPC overhead:** `ProcessPoolExecutor` bypasses the GIL at the cost of worker startup, copy-on-write page divergence, and inter-process serialization.
3. **Unbounded batching:** Loading entire corpora or unconstrained document batches into memory risks OOM failures as file sizes grow.

`rschunk` addresses these with linear-time Rust regexes (`LazyLock<RegexSet>`), `py.allow_threads(...)` GIL release, Rayon work-stealing parallelism, and streaming micro-batches bounded by both document count and raw input bytes.

---

## 2. Installation

Local source build (requires Rust `1.80+`, Python `3.10+`, and `maturin`):

```bash
git clone https://github.com/awanmh/rschunk.git
cd rschunk

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install "maturin>=1.7,<2.0"
maturin build --release --out dist
pip install dist/*.whl
```

Optional extras for development, dataset download, and benchmarking:

```bash
pip install -e ".[dev,benchmark]"
```

---

## 3. Minimal Example

```python
import rschunk

# 1. Single-string redaction
clean, stats = rschunk.redact_text(
    "Contact ops@example.com from 192.168.10.42 (tel +1-415-555-0199)."
)
print(clean)
# Contact [REDACTED_EMAIL] from [REDACTED_IP] (tel [REDACTED_PHONE]).
print(stats)
# {'email': 1, 'ipv4': 1, 'api_key': 0, 'jwt': 0, 'phone': 1, 'total': 3}

# 2. Deterministic overlapping chunking
chunks = rschunk.chunk_text(clean, chunk_size=40, overlap=8, mode="chars")

# 3. Streaming JSONL file-to-file processing (recommended for large corpora)
summary = rschunk.process_jsonl_file(
    input_path="data/real_corpus.jsonl",
    output_path="data/sanitized_chunks.jsonl",
    text_field="text",
    chunk_size=160,
    overlap=32,
    mode="chars",
    id_field="id",
    batch_size=4096,
    max_batch_bytes=8_388_608,
)
print(summary)
```

---

## 4. Public API

All functions release the Python GIL during Rust execution (`py.allow_threads`). Type annotations live in [python/rschunk/__init__.py](python/rschunk/__init__.py) and [python/rschunk/_rschunk.pyi](python/rschunk/_rschunk.pyi) (PEP 561 `py.typed` included).

- **`redact_text(text: str) -> tuple[str, RedactionStats]`**
  Returns `(sanitized_text, stats)` where `stats` contains `email`, `ipv4`, `api_key`, `jwt`, `phone`, and `total`.
- **`chunk_text(text: str, chunk_size: int, overlap: int, mode: Literal["chars", "words"] = "chars") -> list[str]`**
  Deterministically splits non-blank text into sliding windows (`0 <= overlap < chunk_size`). Empty/whitespace-only inputs yield `[]`.
- **`process_batch(texts: list[str], chunk_size: int, overlap: int, mode: Literal["chars", "words"] = "chars") -> list[ChunkRecord]`**
  Processes an in-memory batch in parallel via Rayon. Note: Python `list[str] -> Vec<String>` and `Vec<ChunkRecord> -> list[dict]` conversions occur under the GIL, making `process_jsonl_file` significantly faster for large corpora.
- **`process_jsonl_file(input_path, output_path, text_field, chunk_size, overlap, mode="chars", id_field=None, batch_size=4096, max_batch_bytes=8_388_608, max_line_bytes=67_108_864, fsync=False) -> FileProcessSummary`**
  Streams JSONL input via a sibling `tempfile::NamedTempFile` (`O_EXCL`, mode `0600` on Unix) and atomically renames it to `output_path` on success (replacing symlinks rather than following them; direct write for non-regular special targets such as `/dev/null`). Rejects identical input/output paths (including symlinks and hardlinks) with `ValueError`. Only `text_field` is redacted; `id_field` passes through verbatim. Set `fsync=True` to call `sync_all()` before rename. Returns `documents_processed`, `chunks_written`, `bytes_read`, `bytes_written`, `redaction_stats`, and `elapsed_seconds`.
  - Set `RAYON_NUM_THREADS` before the first parallel call to tune worker count (e.g., `RAYON_NUM_THREADS=8` peaked fastest on the 20-thread hybrid CPU tested below).

---

## 5. Architecture

```mermaid
flowchart LR
    A["Python Caller<br/>(list[str] or JSONL path)"] --> B["PyO3 Boundary<br/>(rschunk._rschunk)"]
    B --> C["GIL Release<br/>py.allow_threads(...)"]
    C --> D["1 MiB BufReader<br/>(batch_size / max_batch_bytes arena)"]
    D --> E["Rayon Thread Pool<br/>(parallel work-stealing)"]
    E --> F["Zero-DOM Serde Extractor<br/>(Cow borrow + IgnoredAny)"]
    F --> G["LazyLock RegexSet Redactor<br/>(Cow::Borrowed fast path)"]
    G --> H["Deterministic Chunker<br/>(chars or words + overlap)"]
    H --> I["Ordered Write<br/>(atomic temp file + 1 MiB BufWriter)"]
    I --> J["Python Result<br/>(records or summary stats)"]
```

---

## 6. Supported Redaction Categories

| Category | Examples | Placeholder |
| --- | --- | --- |
| **JWT Tokens** | `header.payload.signature` (`eyJ...`) | `[REDACTED_JWT]` |
| **API Keys** | `sk-...`, `sk-proj-...`, `sk_live_...`, `sk_test_...`, `ghp_...`, `github_pat_...`, AWS `AKIA...` / `ASIA...` | `[REDACTED_API_KEY]` |
| **Email Addresses** | `alice.smith+ops@sub.example.co.uk`, `müller@bücher.de` | `[REDACTED_EMAIL]` |
| **IPv4 Addresses** | Valid octets `0–255` (skips `999.999.1.1`, `v1.2.3.4`, `1.2.3.4.5`) | `[REDACTED_IP]` |
| **Phone Numbers** | `+1-415-555-0199`, `(212) 555-0147`, `650.555.0123`, `+44 20 7946 0958`, `+6281234567890` | `[REDACTED_PHONE]` |

Rules run in order `JWT → API key → email → IPv4 → phone` using explicit ASCII-alphanumeric boundary checks (so underscore-prefixed tokens like `aws_AKIA...`, `host_192.168.10.42`, and `tel_415-555-0199` are redacted). On the 44-case synthetic regression corpus (`benchmarks/redaction_eval.json`), micro-averaged Precision was **1.0000**, Recall **0.9767**, F1 **0.9882** (`TP=42`, `FP=0`, `FN=1` — unformatted domestic 10-digit phone numbers intentionally out-of-scope). This measures supported pattern-based detection only — not real-world PII coverage.

---

## 7. Benchmark Results (Verified)

**Hardware & Runtime:** `13th Gen Intel(R) Core(TM) i7-13700H` (20 logical cores), Python `3.12.3`, Rust `1.101.0` (`--release`, thin LTO), Linux WSL2.
**Small corpus:** 120,000 **unique** articles from [`fancyzhx/ag_news`](https://huggingface.co/datasets/fancyzhx/ag_news) (`34.04 MB`, 15.16% deterministic synthetic PII/secrets, `seed=42`, ext4, median of 10 warm runs).

| Engine | Median (s) | Min–Max (s) | Docs/s | MB/s | Peak PSS (MB) | Peak RSS (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Python 1T (stdlib `json` + `re`) | `7.947s` | `7.346–9.288` | `15,099.2` | `4.28` | `69.0` | `81.2` |
| Python MP (stdlib, 20w) | `1.540s` | `1.393–1.777` | `77,944.1` | `22.11` | `307.3` | `2,046.2` |
| Python 1T (`orjson` + literal guards) | `2.653s` | `2.536–3.038` | `45,224.8` | `12.83` | `67.5` | `80.5` |
| Python MP (`orjson`, 20w) | `0.855s` | `0.775–1.163` | `140,270.5` | `39.79` | `438.7` | `2,455.0` |
| `rschunk` (Rust, 1T) | `0.461s` | `0.449–0.478` | `260,172.2` | `73.81` | `67.8` | `80.7` |
| **`rschunk` (Rust + Rayon, 20w)** | **`0.321s`** | **`0.290–0.642`** | **`373,635.9`** | **`105.99`** | **`91.1`** | **`102.7`** |

Highlights from the full suite (see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md)):
- **Small (34 MB, ext4):** `rschunk` 20w is **24.75×** faster than stdlib 1T and **2.66×** faster than optimized 20-worker `orjson` Python MP at **79.2% lower PSS**. All 6 engines produced byte-for-byte identical SHA-256 outputs.
- **CPU scaling (340 MB replicated, ext4):** Peak throughput occurred at **`RAYON_NUM_THREADS=8`** (`2.449s`, **`490,061 docs/s`**, `139.0 MB/s`, `78.6 MB` PSS), outperforming both 16 threads (`6.293s`) and 20 threads (`3.533s`).
- **Layer breakdown (34 MB):** Pure-Rust compute-only `39.7 ms` (`3.02M docs/s`); Rust in-memory batch `72.4 ms`; Python `process_batch` `638.8 ms` (`88.7%` FFI object conversion); warm streaming `296.6 ms` (`404.6k docs/s`).
- **Large (1.02 GB replicated, WSL2 9p NTFS):** I/O-bound at `~21–25 MB/s` across all engines (`orjson` MP `41.52s` / `406.6 MB` PSS vs `rschunk` 20w `48.44s` / `104.1 MB` PSS).
- **Stress (5.00 GB replicated, 17.64M docs, WSL2 9p NTFS):** Completed in `228.27s` with peak **100.8 MB PSS** (`111.0 MB` RSS).

![End-to-End 6-Engine Benchmark](benchmarks/benchmark_chart.png)

![Memory Scaling & 5 GB Live Timeline](benchmarks/memory_scaling.png)

---

## 8. Reproduce Benchmarks & Tests

```bash
# Dataset (120,000 real AG News docs + 15% deterministic synthetic PII)
python scripts/prepare_dataset.py --output data/real_corpus.jsonl --num-docs 120000 --pii-rate 0.15 --seed 42

# Labeled synthetic redaction evaluation
python benchmarks/eval_redaction.py

# Multi-size benchmark suite (pass --scratch-large on a fast drive with >=20 GB free)
python benchmarks/run_benchmark.py --input data/real_corpus.jsonl --scratch-large /path/to/scratch

# Rust & Python verification
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo test --release
pytest
```

---

## 9. Correctness, Determinism & Memory Behavior

- **Determinism:** Given identical input and parameters, chunk boundaries, redaction counts, and output ordering are deterministic across Rayon worker counts (verified via identical SHA-256 hashes at `RAYON_NUM_THREADS=1, 4, 8, 20`).
- **Atomic writes:** Failures mid-stream delete the sibling temporary file and leave any pre-existing `output_path` untouched.
- **Memory model:** Streaming enforces `batch_size`, `max_batch_bytes` (default `8 MiB`), and `max_line_bytes` (default `64 MiB`), shrinks reusable buffers after oversized records, and streams oversized or high-amplification single lines directly to `BufWriter`. Duplicate JSON keys follow `serde_json` / Python `json.loads` semantics (last occurrence wins).
- **Atomic writes & permissions:** Failures mid-stream automatically delete the sibling `NamedTempFile` (`O_EXCL`, mode `0600` on Unix) and leave any pre-existing `output_path` untouched. Symlink targets are replaced rather than followed.

---

## 10. Known Limitations

- **Not a compliance/privacy guarantee:** Pattern-based detection catches supported structured tokens only. It does **not** detect names, postal addresses, SSNs, credit cards, IPv6, arbitrary secret formats, non-Latin-domain emails, or unformatted domestic 10-digit phone numbers (without `+`). Do not rely on `rschunk` alone for GDPR/HIPAA compliance.
- **`id_field` is unredacted:** Only `text_field` is passed through the redactor; `id_field` metadata is preserved verbatim.
- **Word-mode separator edge case:** `mode="words"` uses Rust `str::split_whitespace()`, which differs from Python `str.split()` on ASCII control characters `\x1c`–`\x1f`.
- **Scalar-value char chunking:** `mode="chars"` counts Unicode scalar values (matching Python `len(str)` and slicing), not extended grapheme clusters (UAX #29).
- **Crash durability:** Default `fsync=False` flushes to OS page cache only before atomic rename; pass `fsync=True` when power-loss durability is required.
- **Local UTF-8 JSONL only:** No built-in gzip/zstd streaming, Arrow/Parquet, or remote object-store readers.
- **Not strictly zero-copy end-to-end:** Clean docs avoid redaction allocations and unescaped JSON strings borrow from the batch arena, but file reads, escaped JSON strings, redacted outputs, and serialization buffers still allocate.

---

## 11. Supported Platforms

| Platform | Python Versions | Status |
| --- | --- | --- |
| Linux `x86_64` | 3.10–3.13 | Published on PyPI (`v0.1.0`); latest `main` verified locally on `3.12` |
| Linux `aarch64` | 3.10–3.13 | Published on PyPI (`v0.1.0`) |
| Windows `x64` | 3.10–3.13 | Published on PyPI (`v0.1.0`) |
| macOS `x86_64` & `arm64` | 3.12 | Published on PyPI (`v0.1.0`) |

---

## 12. Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Design decisions, memory model, and trade-offs
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Benchmark tables, CPU scaling, layer breakdown, and redaction metrics
- [docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md) — Measurement controls, baselines, and caveats
- [CHANGELOG.md](CHANGELOG.md) — Release history

---

## 13. Contributing & License

Contributions addressing verified bugs, documentation accuracy, or CI/platform fixes are welcome via pull request. Please run `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`, and `pytest` before submitting.

Licensed under the [MIT License](LICENSE).
