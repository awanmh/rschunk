# Benchmark Methodology — `rschunk` (`v0.1.0` Matrix & `v0.1.1` Gate)

## 1. Objectives

1. Compare `rschunk` honestly against both **naive** and **optimized** pure-Python implementations on identical workloads.
2. Separate **compute-only**, **Rust in-memory batch**, **Python FFI binding (`process_batch`)**, **cold-start streaming**, and **warm steady-state streaming** costs.
3. Evaluate **memory stability** across four corpus scales (`34 MB → 340 MB → 1 GB → 5 GB`).
4. Measure **Rayon CPU scaling** across `1, 2, 4, 8, 16, 20` worker threads rather than assuming all logical cores are optimal.
5. Gate every measured run on strict **correctness verification**.

## 2. Dataset Matrix & Replication Disclosure

| Tier | Approx. Size | Documents | Source & Construction | Storage Filesystem |
| --- | ---: | ---: | --- | --- |
| **Small** | ~34 MB | 120,000 | Unique real articles from `fancyzhx/ag_news` (`train` split), deterministic synthetic PII/secrets injected into 15.16% of docs (`seed=42`). | WSL2 ext4 |
| **Medium** | ~340 MB | 1,200,000 | **10× deterministic replication** of Small corpus *(not 1.2M unique documents)*. | WSL2 ext4 |
| **Large** | ~1.0 GB | 3,600,000 | **30× deterministic replication** of Small corpus *(not 3.6M unique documents)*. | NTFS via WSL2 9p (`/mnt/f`) |
| **Stress** | ~5.0 GB | 17,640,000 | **147× deterministic replication** of Small corpus *(not 17.64M unique documents)*. | NTFS via WSL2 9p (`/mnt/f`) |

**Why `/mnt/f` for Large and Stress?** The host's `C:` drive (which backs the WSL2 virtual disk) had only ~4.85 GB free space, whereas `F:` had ~90.8 GB free. Running Large (1 GB input + 2.1 GB output) and Stress (5 GB input + 10.4 GB output) sequentially on `/mnt/f` with immediate cleanup avoided exhausting host `C:` storage. Throughput on `/mnt/f` reflects 9p filesystem overhead and must **not** be directly compared against ext4 Small/Medium throughput. A 10 GB run was not performed to keep runtime and I/O within practical bounds; the 5 GB stress run already exceeds peak process memory by ~50×.

## 3. Baseline Matrix (6 Engines)

All six engines enforce identical regex patterns, rule ordering, placeholders, sliding-window chunk semantics (`chunk_size=160` chars, `overlap=32` chars), and output JSONL schema:

1. **`python_single`:** Original stdlib `json` + `re` (5 sequential `subn` passes), text-mode I/O.
2. **`python_mp`:** Original `ProcessPoolExecutor` (20 forked workers), `json` + `re`, returning `list[str]` over IPC.
3. **`python_opt_single`:** Optimized Python using **`orjson`**, binary 1 MiB buffered I/O, exact C-level literal pre-check guards (`"ey" in s`, `"@" in s`, `"sk-" in s`, `"sk_" in s`, `s.count(".") >= 3`, etc. — replacing an initial monolithic `|` regex that regressed CPython's backtracking `_sre` engine), and no double UTF-8 byte counting.
4. **`python_opt_mp`:** Optimized `ProcessPoolExecutor` (20 forked workers) using `orjson`, binary 1 MiB buffered I/O, exact C-level literal guards, and returning one concatenated `bytes` blob per micro-batch to minimize IPC pickling overhead.
5. **`rschunk_1t`:** Compiled `--release` Rust extension with `RAYON_NUM_THREADS=1` via the Python API.
6. **`rschunk`:** Compiled `--release` Rust extension with Rayon (`RAYON_NUM_THREADS=20`, default) via the Python API.

## 4. Timing, Warm-Up & Isolation Controls

- Every engine runs inside its own **fresh isolated Python subprocess** to eliminate cross-engine heap reuse, GC state, or allocator fragmentation.
- Warm-up runs precede measured runs (`warmup=1` on Small/Medium/Large; `warmup=0` explicitly for cold-start and the 5 GB Stress run).
- Target repeats:
  - Small (34 MB): **10 measured runs** for all 6 engines.
  - Medium (340 MB): **5 measured runs** for fast engines (`python_opt_mp`, `rschunk_1t`, `rschunk`) and **3 measured runs** for slower baselines (`python_single`, `python_mp`, `python_opt_single`).
  - Large (1 GB): **3 measured runs** for `python_opt_mp`, `rschunk_1t`, `rschunk`.
  - Stress (5 GB): **1 measured pass** for `rschunk` memory-stability validation across 17.64M documents.
  - CPU scaling sweep (Medium 340 MB, ext4): **5 measured runs** per thread count (`1, 2, 4, 8, 16, 20`).
- Summary metrics report **median**, **min**, **max**, **stdev**, and **coefficient of variation (CV%)**.
- Execution runs sequentially on an idle local WSL2 laptop environment; thermal throttling and OS page-cache effects cannot be fully eliminated in a desktop/WSL2 setup and are noted in [BENCHMARKS.md](BENCHMARKS.md).

## 5. Layer Breakdown Boundaries

On the Small (34 MB) corpus, five distinct boundaries are measured separately:

1. **Rust compute-only (`examples/bench_core.rs`):** `redact` + `for_each_char_chunk` over pre-loaded in-memory `Vec<String>` (no JSON, no I/O, no PyO3).
2. **Rust in-memory batch (`examples/bench_core.rs`):** `pipeline::process_batch` including owned `ChunkRecord` allocation (no PyO3).
3. **Python `process_batch`:** Full Python call including PyO3 `list[str] -> Vec<String>` and `Vec<ChunkRecord> -> list[dict]` conversion under the GIL.
4. **Cold-start streaming (`process_jsonl_file`):** Fresh subprocess, `warmup=0` (includes `LazyLock` regex compilation, Rayon thread-pool initialization, first page faults).
5. **Warm steady-state streaming (`process_jsonl_file`):** `warmup=2`, `runs=10` in the same process.

## 6. Memory Accounting

A background thread polls `psutil` across the worker subprocess **and all child processes** (`root.children(recursive=True)`):

- **Sampling interval:** 10 ms (Small), 20 ms (Medium & CPU sweep), 50 ms (Large), 100 ms (Stress live timeline).
- **Metric:** Both **PSS** (Proportional Set Size via `memory_full_info().pss` on Linux) and **RSS** are recorded.
- **Why PSS is primary for comparisons:** On Linux `fork()`, worker processes share copy-on-write pages. Summed RSS counts shared interpreter/library pages once per worker (severely overstating multiprocessing RAM), whereas PSS splits shared pages proportionally.

## 7. Correctness Gate

- Sample subset parity: first 2,000 docs (4,528 chunks) checked record-by-record across stdlib Python, optimized Python, and `rschunk`.
- Full-corpus parity per dataset: asserts exact equality of `documents_processed`, `chunks_written`, and per-category `redaction_stats` across every engine.
- **Byte-for-byte vs semantic parity:** Full-file SHA-256 hash equality is asserted across `python_single`, `python_mp`, `rschunk_1t`, and `rschunk`. If `orjson` differs on JSON escaping bytes, it is recorded honestly under `semantic_only_engines` after passing exact count/stat/sample checks. On the 5 GB stress test, scaled counts (`147×` Small) are asserted exactly while full 10.4 GB SHA-256 hashing on 9p NTFS is skipped (explicitly flagged in `results.json`).

## 8. Reproduction Commands

```bash
python scripts/prepare_dataset.py --output data/real_corpus.jsonl --num-docs 120000 --pii-rate 0.15 --seed 42
python benchmarks/eval_redaction.py
python benchmarks/run_benchmark.py \
  --input data/real_corpus.jsonl \
  --scratch-large /path/to/fast-scratch \
  --small-runs 10 --medium-runs 5 --large-runs 3 --stress-runs 1
```
