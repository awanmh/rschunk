# Portfolio Publication Package — `rschunk` v0.1.0

*Note: PyPI URL is intentionally omitted until `rschunk` is actually published.*

---

## 1. Suggested LinkedIn Headline

`Rust & Python Systems Engineer | Building High-Throughput AI/Data Infrastructure (PyO3, Rayon, Streaming Pipelines)`

## 2. Suggested Chart Attachment

- Primary attachment: `benchmarks/benchmark_chart.png`
- Optional carousel slides: `benchmarks/memory_scaling.png` (slide 2), `benchmarks/cpu_scaling.png` (slide 3)

## 3. Concise LinkedIn Launch Post

> I just wrapped up v0.1.0 of **rschunk** — a Rust-powered text redaction & chunking engine exposed to Python via PyO3 and maturin.
>
> Preprocessing large JSONL corpora before LLM/RAG ingestion hits two walls in pure Python: GIL-bound regex work and high multiprocessing memory overhead.
>
> So I built `rschunk` to keep the Python API clean while offloading streaming parsing, linear-time pattern redaction (`RegexSet` + `Cow`), and deterministic overlapping chunking to Rayon threads with bounded micro-batching (8 MiB / 4,096 docs).
>
> On 120,000 AG News documents (34.04 MB, 15.2% synthetic PII/secrets, ext4, 10-run medians, byte-for-byte SHA-256 parity across all 6 engines):
> - Stdlib Python 1T: `7.95s` (`15.1k docs/s`)
> - Optimized Python MP (`orjson`, 20 workers): `0.86s` (`140.3k docs/s`, `439 MB` PSS)
> - **`rschunk` (Rust + Rayon, 20w): `0.32s` (`373.6k docs/s`, `91 MB` PSS)** — **`2.66×` faster** than optimized `orjson` multiprocessing with **`79.2%` lower peak PSS** (`24.8×` vs stdlib 1T)
> - Tuning `RAYON_NUM_THREADS=8` on 340 MB hit **`490k docs/s` (`139 MB/s`, `78.6 MB` PSS)**, beating 20 threads on this hybrid P/E-core CPU
> - Streaming a 5 GB replicated corpus (17.64M docs) stayed flat at **`100.8 MB` peak PSS**
> - Backed by **58 passing Rust and Python tests** (25 Rust + 33 Python)
>
> Caveat: pattern-based redaction only (not comprehensive privacy/compliance protection), and on an I/O-bound 1.02 GB WSL2 9p NTFS run, `orjson` MP finished slightly faster (`41.5s` vs `48.4s`) while `rschunk` used `104 MB` vs `407 MB` PSS.
>
> Code, audit notes, methodology, and reproducible benchmarks:
> https://github.com/awanmh/rschunk
>
> #Rust #Python #PyO3 #DataEngineering #AIInfrastructure #OpenSource

## 4. Technical Deep-Dive LinkedIn Post

> Benchmarks only matter if you try to break your own claims. Here are 4 real lessons from auditing & benchmarking **rschunk v0.1.0** (Rust + PyO3 + Rayon):
>
> **1. Eliminating allocations > adding threads.**
> My first Rust version parsed JSONL into `serde_json::Value` DOMs and allocated per-line and per-chunk `String`s (`0.54s` on 34 MB). Switching to zero-DOM `IgnoredAny`, custom `Cow`-borrowing Serde visitors (note: Serde's default `Cow<str>` impl still allocates!), a contiguous reusable batch arena, and borrowed serialization cut runtime nearly in half without adding a single line of `unsafe`.
>
> **2. Make your Python baseline genuinely fast.**
> An initial combined `|` pre-filter regex actually *slowed down* CPython's backtracking `_sre` engine (`~8.5s`). Replacing it with exact C-level literal guards (`"eyJ" in s`, `"@" in s`, etc.) plus `orjson` made single-thread Python **3× faster** (`2.65s` vs `7.95s`) with identical SHA-256 output. Against 20-worker `orjson` multiprocessing (`0.86s`, `439 MB` PSS), `rschunk` still ran `2.66×` faster at `4.8×` lower PSS (`91 MB`) — and on 1.02 GB over WSL2 9p NTFS, all engines converged at the ~21–25 MB/s I/O ceiling (`orjson` MP actually edged ahead in wall time at `41.5s` vs `48.4s`, while `rschunk` held `104 MB` PSS vs `407 MB` PSS).
>
> **3. Measure FFI separately from compute.**
> Layer breakdown on 34 MB:
> - Rust compute-only (`redact` + `chunk`): `39.7 ms` (`3.0M docs/s`)
> - Rust in-memory batch: `72.4 ms`
> - Python `process_batch`: `638.8 ms` (**88.7% PyO3 dict/list marshaling!**)
> - Streaming `process_jsonl_file`: `296.6 ms` warm (`405k docs/s`)
> Crossing the FFI boundary once per file beat in-memory batch calls by `2.15×`.
>
> **4. More threads isn't always faster.**
> On a hybrid i7-13700H (6 P-cores + 8 E-cores), sweeping `RAYON_NUM_THREADS` on 340 MB peaked at **8 threads (`490k docs/s`, `139 MB/s`)** — outperforming both 16 threads (`191k docs/s`) and 20 threads (`340k docs/s`).
>
> Full audit, raw CSV/JSON, and reproducible suite:
> https://github.com/awanmh/rschunk
>
> #RustLang #SystemsEngineering #PyO3 #PerformanceEngineering #AIEngineering

## 5. CV Bullet Points (ATS-Friendly, Claim-Accurate)

- Engineered **rschunk**, an open-source Rust + PyO3 (`maturin`) native Python extension for streaming JSONL pattern-based redaction and deterministic overlapping text chunking, releasing the GIL via `py.allow_threads` and parallelizing work with Rayon while guaranteeing deterministic output order and zero `unsafe` code.
- Cut heap allocations via custom `Cow`-borrowing zero-DOM Serde visitors, a contiguous reusable micro-batch arena with dual count/byte limits (`batch_size=4096`, `max_batch_bytes=8 MiB`), `LazyLock<RegexSet>` fast-path redaction, and atomic temp-file commits with same-file/hardlink collision protection.
- Built a reproducible 6-engine benchmark suite (10-run medians, SHA-256 parity gates, PSS memory tracking) achieving **373.6k docs/s** (**24.8×** vs stdlib Python, **2.66×** vs 20-worker `orjson` multiprocessing at **79.2% lower PSS** on 34 MB ext4), **490.1k docs/s** at `RAYON_NUM_THREADS=8` on 340 MB, and flat **100.8 MB PSS** across a 5 GB (17.64M-doc) stream.
