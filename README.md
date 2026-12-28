# rschunk

[![CI](https://github.com/awanmh/rschunk/actions/workflows/ci.yml/badge.svg)](https://github.com/awanmh/rschunk/actions/workflows/ci.yml)
[![Rust 1.80+](https://img.shields.io/badge/rust-1.80%2B-orange.svg)](https://www.rust-lang.org/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**`rschunk`** is a high-performance **Pre-LLM Privacy Sanitizer & Deterministic Text Chunking Engine** written in **Rust** and exposed to **Python** via **PyO3** and **maturin**.

It offloads streaming JSONL parsing, PII/secret redaction, and overlapping text chunking from GIL-bound Python to multi-threaded Rust (`rayon`) with bounded memory usage — while preserving a clean, typed, idiomatic Python API.

---

## Why `rschunk`?

In production AI/RAG ingestion pipelines, preprocessing millions of documents in pure Python hits three walls immediately:

1. **GIL Contention & Regex Overhead:** Standard-library `re` executes serially under the GIL and relies on backtracking, risking tail-latency spikes on pathological inputs.
2. **Multiprocessing Overhead:** `ProcessPoolExecutor` avoids the GIL but pays heavy IPC serialization (`pickle`), duplicated memory footprints, and worker startup cost.
3. **Unbounded RAM on Large Corpora:** Loading entire JSONL dumps into memory before chunking causes OOM failures as datasets scale.

`rschunk` eliminates all three:

- **Zero-GIL Parallel Execution:** PyO3 entry points immediately release the Python GIL (`py.allow_threads(...)`), enabling true multi-core parallelism via `rayon`.
- **Single-Pass Pre-Filtered Linear-Time Redaction:** Pre-compiled `LazyLock<RegexSet>` screens each document once; clean documents (~85% in typical corpora) return `Cow::Borrowed` with **zero heap allocations**. All regexes use Rust's NFA/DFA engine (immune to ReDoS).
- **Zero-DOM Streaming JSONL Engine:** Custom `serde::de::DeserializeSeed` with zero-copy `Cow` borrowing extracts only the target text/ID fields (skipping unrelated metadata via `IgnoredAny`) into a reused contiguous micro-batch arena (`batch_size=4096`), preserving strict document order and flat RAM usage regardless of file size.
- **Deterministic Parity:** Byte-for-byte identical redaction output and chunk boundaries across character (`chars`, Unicode scalar-safe) and word (`words`) modes.

---

## Architecture

```mermaid
flowchart LR
    A["Python Caller<br/>(list[str] or JSONL path)"] --> B["PyO3 Boundary<br/>(rschunk._rschunk)"]
    B --> C["GIL Release<br/>py.allow_threads(...)"]
    C --> D["Streaming Reader<br/>(1 MiB BufReader, bounded micro-batches)"]
    D --> E["Rayon Thread Pool<br/>(parallel work-stealing workers)"]
    E --> F["Zero-DOM serde Parser<br/>(extract text/id only)"]
    F --> G["PII/Secret Redactor<br/>(LazyLock RegexSet + Cow fast path)"]
    G --> H["Deterministic Chunker<br/>(chars or words + overlap)"]
    H --> I["Ordered Output<br/>(list[dict] or 1 MiB BufWriter JSONL)"]
    I --> J["Python Result<br/>(records + redaction stats)"]
```

---

## Supported Redaction Categories

| Category | Examples | Replacement Placeholder |
| --- | --- | --- |
| **JWT Tokens** | `header.payload.signature` (`eyJ...`) | `[REDACTED_JWT]` |
| **API Keys** | `sk-...`, `sk-proj-...`, `ghp_...`, `github_pat_...`, AWS `AKIA...` / `ASIA...` | `[REDACTED_API_KEY]` |
| **Email Addresses** | `alice.smith+ops@sub.example.co.uk` | `[REDACTED_EMAIL]` |
| **IPv4 Addresses** | Valid octets `0–255` (rejects `999.999.1.1` & `v1.2.3.4`) | `[REDACTED_IP]` |
| **Phone Numbers** | `+1-415-555-0199`, `(212) 555-0147`, `650.555.0123`, `+44 20 7946 0958` | `[REDACTED_PHONE]` |

Rules are ordered from most specific (JWT, API keys) to least specific (phone numbers) so structured tokens are never partially corrupted.

---

## Benchmarks

> **Corpus:** 120,000 real public articles from [`fancyzhx/ag_news`](https://huggingface.co/datasets/fancyzhx/ag_news) (`train` split, `34.04 MB` JSONL, avg `257.1` chars/doc) with deterministic synthetic PII/secrets injected into ~15% of documents (`seed=42`).
>
> **Hardware & Runtime:** `13th Gen Intel(R) Core(TM) i7-13700H` (20 logical cores), Python `3.12.3`, Linux (WSL2 ext4), `chunk_size=160` chars, `overlap=32` chars (`261,711` output chunks, `70.84 MB` written, `51,618` total redactions).
>
> **Methodology:** Every engine runs inside its own isolated Python subprocess with `psutil` sampling full process-tree memory (PSS on Linux to avoid double-counting copy-on-write forked pages; RSS is also recorded in `benchmarks/results.json`). Exact output parity is verified on a 2,000-document subset (`4,528` chunks), and full-corpus document counts, chunk counts, output byte counts, and per-category redaction totals are asserted identical across all three engines.

| Implementation | Wall Time (s) ↓ | Throughput (docs/s) ↑ | Throughput (MB/s) ↑ | Peak PSS (MB) ↓ | Peak RSS (MB) ↓ | Speedup vs 1T Python |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure Python (Single-threaded, `json` + `re`) | `5.030s` | `23,856.5` | `6.77` | `65.1 MB` | `77.7 MB` | `1.00×` |
| Pure Python (Multiprocessing, 20 workers) | `1.363s` | `88,070.1` | `24.98` | `221.9 MB` | `1,168.4 MB` | `3.69×` |
| **rschunk (Rust + PyO3 + Rayon, `--release`)** | **`0.251s`** | **`478,221.6`** | **`135.66`** | **`77.3 MB`** | **`89.5 MB`** | **`20.05×`** |

**Key Takeaways:**
- **`20.05×` faster** than single-threaded Pure Python (`5.03s → 0.25s`, including cold `LazyLock` regex compilation and Rayon pool startup).
- **`5.43×` faster** than 20-worker forked `ProcessPoolExecutor` Python (`1.36s → 0.25s`), while consuming **`2.87×` less PSS** (**`13.05×` less RSS**).
- **100% parity verified:** `15,145` emails, `15,151` IPv4 addresses, `6,100` API keys, `6,076` JWTs, and `9,146` phone numbers redacted identically (`70,843,784` output bytes across all three engines).

Full raw metrics live in [`benchmarks/results.json`](benchmarks/results.json).

![rschunk Benchmark Comparison](benchmarks/benchmark_chart.png)

---

## Quickstart

### 1. Build & Install from Source

Requires Rust `1.80+`, Python `3.10+`, and `maturin`.

```bash
git clone https://github.com/awanmh/rschunk.git
cd rschunk

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install -e ".[dev,benchmark]"
maturin develop --release
```

### 2. Python API

```python
import rschunk

# Single-string redaction
clean, stats = rschunk.redact_text(
    "Contact ops@example.com from 192.168.10.42 (tel +1-415-555-0199)."
)
print(clean)
# Contact [REDACTED_EMAIL] from [REDACTED_IP] (tel [REDACTED_PHONE]).
print(stats)
# {'email': 1, 'ipv4': 1, 'api_key': 0, 'jwt': 0, 'phone': 1, 'total': 3}

# In-memory parallel batch processing (GIL released)
chunks = rschunk.process_batch(
    texts=["Document one...", "Document two..."],
    chunk_size=512,
    overlap=64,
    mode="chars",  # or "words"
)

# Streaming file-to-file JSONL processing (bounded RAM, GIL released)
summary = rschunk.process_jsonl_file(
    input_path="data/real_corpus.jsonl",
    output_path="data/sanitized_chunks.jsonl",
    text_field="text",
    chunk_size=160,
    overlap=32,
    mode="chars",
    id_field="id",       # optional: preserve document ID field
    batch_size=4096,     # optional: tune micro-batch size
)
print(summary)
```

### 3. Reproduce Dataset & Benchmarks

```bash
# 1. Download real AG News corpus (120,000 docs) & inject deterministic synthetic PII (~15%)
python scripts/prepare_dataset.py --output data/real_corpus.jsonl --num-docs 120000 --pii-rate 0.15 --seed 42

# 2. Verify parity and run all 3 isolated benchmarks (generates results.json + benchmark_chart.png)
python benchmarks/run_benchmark.py --input data/real_corpus.jsonl --chunk-size 160 --overlap 32
```

### 4. Run Tests & Checks

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
pytest
```

---

## Project Structure

```text
rschunk/
├── .github/workflows/ci.yml   # fmt, clippy, cargo test, maturin release build, pytest
├── Cargo.toml                 # Rust crate config (pyo3, rayon, regex, serde, thiserror)
├── pyproject.toml             # Maturin build backend & Python package metadata
├── src/
│   ├── lib.rs                 # PyO3 module bindings & GIL release
│   ├── redactor.rs            # LazyLock<RegexSet> PII/secret engine & unit tests
│   ├── chunker.rs             # Deterministic char/word chunker & unit tests
│   ├── pipeline.rs            # Rayon batch & streaming JSONL processor & tests
│   └── error.rs               # Error enum mapped cleanly to Python exceptions
├── python/rschunk/
│   ├── __init__.py            # Public Python API & TypedDict schemas
│   ├── _rschunk.pyi           # Type stubs for the compiled extension
│   └── py.typed               # PEP 561 marker
├── scripts/
│   └── prepare_dataset.py     # Real Hugging Face corpus builder + PII injector
├── benchmarks/
│   ├── baseline.py            # Pure Python (1T & multiprocessing) reference baselines
│   ├── run_benchmark.py       # Isolated subprocess harness, parity check, chart generator
│   ├── results.json           # Generated benchmark results
│   └── benchmark_chart.png    # Generated dark-theme comparison chart
└── tests/
    ├── test_redaction.py
    ├── test_chunking.py
    ├── test_pipeline.py
    ├── test_gil_release.py
    └── test_parity.py
```

---

## License

MIT — see [LICENSE](LICENSE).
