<h1><img src="assets/logo.png" alt="Ferris, the Rust community mascot" width="104" align="absmiddle" />&nbsp;&nbsp;rschunk</h1>

[![CI](https://github.com/awanmh/rschunk/actions/workflows/ci.yml/badge.svg)](https://github.com/awanmh/rschunk/actions/workflows/ci.yml)
[![Rust 1.85+](https://img.shields.io/badge/rust-1.85%2B-orange.svg)](https://www.rust-lang.org/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> High-performance, privacy-aware text preprocessing engine for Python and AI pipelines.

**`rschunk`** (`v0.1.1`) offloads streaming JSONL parsing, pattern-based sensitive-data redaction, and deterministic overlapping text chunking from GIL-bound Python to multi-threaded **Rust** (`PyO3` + `Rayon`), keeping a clean, zero-dependency, typed Python API.

---

## 1. Problem Statement

Preprocessing large JSONL corpora before LLM/RAG ingestion in pure Python encounters three practical bottlenecks:

1. **GIL-bound regex scanning:** Standard-library `re` executes serially under the GIL and uses backtracking, creating CPU bottlenecks and potential tail-latency spikes.
2. **Multiprocessing memory & IPC overhead:** `ProcessPoolExecutor` bypasses the GIL at the cost of worker startup, copy-on-write page divergence, and inter-process serialization.
3. **Unbounded batching:** Loading entire corpora or unconstrained document batches into memory risks OOM failures as file sizes grow.

`rschunk` addresses these with linear-time Rust regexes (`LazyLock<RegexSet>`), `py.detach(...)` GIL release (`pyo3 0.30.1`), Rayon work-stealing parallelism, and streaming micro-batches bounded by document count, raw input bytes, and estimated aggregate output bytes.

---

## 2. Installation

Install from PyPI:

```bash
pip install rschunk
```

Local source build (requires Rust `1.85+`, Python `3.10+`, and `maturin`):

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

All functions release the Python GIL during Rust execution (`py.detach`). Type annotations live in [python/rschunk/__init__.py](python/rschunk/__init__.py) and [python/rschunk/_rschunk.pyi](python/rschunk/_rschunk.pyi) (PEP 561 `py.typed` included).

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
    B --> C["GIL Release<br/>py.detach(...)"]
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

## 7. Benchmark Results

On 120,000 **unique** articles from [`fancyzhx/ag_news`](https://huggingface.co/datasets/fancyzhx/ag_news) (`34.04 MB`, 15.16% deterministic synthetic PII/secrets, `seed=42`, ext4; Intel i7-13700H, Python `3.12.3`, Rust `1.101.0`, `orjson 3.13.0`), **`rschunk v0.1.1`** achieved:

- **Small (`34.04 MB`, 10 runs):** `0.247s` median (**`485,239 docs/s`**), **`2.32×` faster** and **`71.0%` lower peak PSS** (`126.6 MB` vs `437.0 MB`) than 20-worker `orjson` Python multiprocessing (`0.575s`).
- **Medium (`340.42 MB`, 10× replicated, 3 runs):** `3.119s` median (`384,691 docs/s`), **`2.63×` faster** and **`74.0%` lower peak PSS** (`144.6 MB` vs `555.7 MB`) than 20-worker `orjson` MP (`8.206s`).
- **Python `process_batch` (`120k` docs):** **`638.8 ms` → `296.5 ms`** (`2.15×` faster from `v0.1.0` to `v0.1.1` via `pyo3::intern!` and PyO3 `0.30.1`).
- **Parity:** Byte-identical SHA-256 outputs across all 6 engines on both corpora.
- **Historical `v0.1.0` scaling & I/O limit:** See the full report for the `RAYON_NUM_THREADS=8` scaling peak (`490.1k docs/s`), the I/O-bound `1.02 GB` WSL2 9p NTFS run (`orjson` MP `41.5s` vs `rschunk` `48.4s` at `3.91×` less PSS), and the `5.00 GB` streaming run (`100.8 MB` peak PSS).

![rschunk v0.1.1 Benchmark Overview](benchmarks/benchmark_overview.png)

*SVG version: [benchmarks/benchmark_overview.svg](benchmarks/benchmark_overview.svg). For full tables, layer breakdown, historical `v0.1.0` scaling, and methodology, see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md).*

---

## 8. Reproduce Benchmarks & Tests

```bash
# Dataset (120,000 real AG News docs + 15% deterministic synthetic PII)
python scripts/prepare_dataset.py --output data/real_corpus.jsonl --num-docs 120000 --pii-rate 0.15 --seed 42

# Labeled synthetic redaction evaluation
python benchmarks/eval_redaction.py

# Multi-size benchmark suite (pass --scratch-large on a fast drive with >=20 GB free)
python benchmarks/run_benchmark.py --input data/real_corpus.jsonl --scratch-large /path/to/scratch

# Regenerate editorial benchmark overview & full report (requires matplotlib + numpy)
python benchmarks/build_editorial_benchmarks.py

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
- **Memory model:** Streaming enforces `batch_size`, `max_batch_bytes` (default `8 MiB`), `max_line_bytes` (default `64 MiB`), and an aggregate estimated per-batch output budget (`4 × max_batch_bytes`), shrinks reusable buffers after oversized records, and streams oversized or high-amplification single lines directly to `BufWriter`. Duplicate JSON keys follow `serde_json` / Python `json.loads` semantics (last occurrence wins).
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
| Linux `x86_64` | 3.10–3.13 | Published on PyPI (`v0.1.0` & `v0.1.1`) |
| Linux `aarch64` | 3.10–3.13 | Published on PyPI (`v0.1.0` & `v0.1.1`) |
| Windows `x64` | 3.10–3.13 | Published on PyPI (`v0.1.0` & `v0.1.1`) |
| macOS `x86_64` & `arm64` | 3.12 | Published on PyPI (`v0.1.0` & `v0.1.1`) |

---

## 12. Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Design decisions, memory model, and trade-offs
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Historical `v0.1.0` benchmark suite & `v0.1.1` regression gate
- [docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md) — Measurement controls, baselines, and caveats
- [SECURITY.md](SECURITY.md) — Supported versions, security reporting, and redaction scope
- [CHANGELOG.md](CHANGELOG.md) — Release history

---

## 13. Contributing & License

Contributions addressing verified bugs, documentation accuracy, or CI/platform fixes are welcome via pull request. Please run `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`, and `pytest` before submitting.

Licensed under the [MIT License](LICENSE).

Mascot artwork: *Ferris the Crab* by Karen Rustad Tölva ([rustacean.net](https://rustacean.net/)), released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) (public domain). Used as an unofficial Rust community mascot; `rschunk` is not affiliated with the official Rust Project.
