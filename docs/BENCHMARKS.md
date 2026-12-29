# Benchmarks — `rschunk` (`v0.1.0` Baseline & `v0.1.1` Gate)

**Environment:** `13th Gen Intel(R) Core(TM) i7-13700H` (20 logical cores: 6 P-cores / 12 HT + 8 E-cores), `7.6 GiB` WSL2 RAM, Linux `6.6.87.2-microsoft-standard-WSL2`, Rust `1.101.0` (`opt-level=3`, `lto="thin"`, `codegen-units=1`, `strip="symbols"`), Python `3.12.3`, `orjson 3.13.0`, `psutil 7.2.2`.
**Workload:** `chunk_size=160` chars, `overlap=32` chars, `mode="chars"`, `batch_size=4096`, `max_batch_bytes=8,388,608` (8 MiB).
**Raw artifacts:** [`benchmarks/results.json`](../benchmarks/results.json) and [`benchmarks/results.csv`](../benchmarks/results.csv) contain the **historical `v0.1.0` full matrix** (Small/Medium/Large/Stress/CPU scaling). [`benchmarks/results_v0_1_1_gate.json`](../benchmarks/results_v0_1_1_gate.json) stores the **verified `v0.1.1` regression gate** (Small & Medium, ext4). [`benchmarks/redaction_eval.json`](../benchmarks/redaction_eval.json) contains the **`v0.1.1` 44-case synthetic regression evaluation**.

![rschunk Complete Technical Benchmark Report](../benchmarks/benchmark_full.png)

*Vector version: [`benchmarks/benchmark_full.svg`](../benchmarks/benchmark_full.svg) · LinkedIn overview (`v0.1.1` only): [`benchmarks/benchmark_overview.png`](../benchmarks/benchmark_overview.png) ([SVG](../benchmarks/benchmark_overview.svg)) · Batch-size break-even & FFI study: [`docs/BATCH_SCALING.md`](BATCH_SCALING.md).*

> [!NOTE]
> Sections 1–6 report **historical `v0.1.0` measurements** (including 1.02 GB, 5.00 GB, and the `RAYON_NUM_THREADS` scaling sweep). Section 8 reports the **`v0.1.1` remediation regression gate** (Small 34.04 MB & Medium 340.42 MB only; Large/Stress were **not** re-run for `v0.1.1`).

---

## 1. Historical `v0.1.0` — Small Corpus (34.04 MB — 120,000 Unique AG News Docs, ext4)

All 6 engines ran `warmup=1`, `runs=10` in isolated subprocesses. **All 6 engines produced byte-for-byte identical output** (`261,711` chunks, `51,618` redactions, `70,843,784` bytes, SHA-256 `544d0cd91aad1900e7df17f28029a71dd1e80eccb5f669e418aa8c525ef3429d`).

| Engine | Median (s) | Min–Max (s) | CV% | Docs/s | MB/s | Peak PSS (MB) | Peak RSS (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python 1T (stdlib `json` + `re`) | `7.947s` | `7.346–9.288` | `8.3%` | `15,099.2` | `4.28` | `69.0` | `81.2` |
| Python MP (stdlib, 20w) | `1.540s` | `1.393–1.777` | `7.0%` | `77,944.1` | `22.11` | `307.3` | `2,046.2` |
| Python 1T (`orjson` + literal guards) | `2.653s` | `2.536–3.038` | `6.2%` | `45,224.8` | `12.83` | `67.5` | `80.5` |
| Python MP (`orjson`, 20w) | `0.855s` | `0.775–1.163` | `14.4%` | `140,270.5` | `39.79` | `438.7` | `2,455.0` |
| `rschunk` (Rust, 1T) | `0.461s` | `0.449–0.478` | `2.0%` | `260,172.2` | `73.81` | `67.8` | `80.7` |
| **`rschunk` (Rust + Rayon, 20w)** | **`0.321s`** | **`0.290–0.642`** | **`32.1%`** | **`373,635.9`** | **`105.99`** | **`91.1`** | **`102.7`** |

**Verified Small Speedups (`rschunk` 20w median):**
- **`24.75×`** vs stdlib Python 1T (`7.947s → 0.321s`)
- **`4.79×`** vs stdlib Python MP 20w (`1.540s → 0.321s`, **70.3% lower PSS**)
- **`8.26×`** vs optimized `orjson` Python 1T (`2.653s → 0.321s`)
- **`2.66×`** vs optimized `orjson` Python MP 20w (`0.855s → 0.321s`, **79.2% lower PSS**)
- **Note on Python baseline optimization:** An initial combined `|` alternation pre-filter regex *regressed* CPython's backtracking `_sre` engine (~8.5s). Replacing it with exact C-level literal guards (`"eyJ" in s`, `"@" in s`, etc.) plus `orjson` made `python_opt_single` **3.00× faster** than `python_single` with identical SHA-256 output.

![End-to-End 6-Engine Benchmark](../benchmarks/benchmark_chart.png)

---

## 2. Historical `v0.1.0` — Layer Breakdown (34.04 MB, 120,000 Unique Docs, ext4)

Separating compute, FFI marshaling, cold-start, and steady-state streaming (10 runs unless noted):

| Measurement Boundary | Median (s) | Min–Max (s) | Docs/s | Notes |
| --- | ---: | ---: | ---: | --- |
| Rust compute-only (`bench_core.rs`) | `0.0397s` | `0.0372–0.0480` | `3,021,925.4` | `redact` + `for_each_char_chunk` only (`741.0 MB/s` text) |
| Rust in-memory `process_batch` (no PyO3) | `0.0724s` | `0.0638–0.1883` | `1,657,752.3` | Includes owned `ChunkRecord` & `String` allocations |
| Python `rschunk.process_batch` | `0.6388s` | `0.5755–0.9025` | `187,862.9` | `~0.566s` (**88.7%**) spent in PyO3 `list[str]` / `list[dict]` conversion |
| Streaming `process_jsonl_file` (cold, 1 run) | `0.2996s` | — | `400,484.4` | Includes `LazyLock` regex compile + Rayon pool startup |
| Streaming `process_jsonl_file` (warm, 10 runs) | `0.2966s` | `0.2906–0.3321` | `404,644.3` | `114.79 MB/s` input (`~228 MB/s` output written) |

**Key takeaway:** Crossing the PyO3 boundary once per file (`process_jsonl_file`) is **2.15× faster** than marshaling 120k input strings and 261k output dicts through `process_batch`.

---

## 3. Historical `v0.1.0` — Medium Corpus (340.42 MB — 10× Replicated, 1,200,000 Docs, ext4)

*Replicated corpus — not 1.2M unique documents.* **All 6 engines matched byte-for-byte** (`2,617,110` chunks, `711,060,007` output bytes, SHA-256 `67c5fea98c1243994cfffd4a6da7b82ce64c82d568674f12a7c72b2e84607e43`).

| Engine | Runs | Median (s) | Min–Max (s) | Docs/s | MB/s | Peak PSS (MB) | Peak RSS (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python 1T (stdlib) | 3 | `78.499s` | `74.847–80.776` | `15,286.9` | `4.34` | `69.3` | `82.0` |
| Python MP (stdlib, 20w) | 3 | `12.696s` | `12.035–16.786` | `94,517.2` | `26.81` | `369.2` | `2,144.4` |
| Python 1T (`orjson` + guards) | 3 | `27.364s` | `27.137–28.931` | `43,853.1` | `12.44` | `68.2` | `79.5` |
| Python MP (`orjson`, 20w) | 5 | `8.940s` | `7.074–13.376` | `134,221.8` | `38.08` | `556.0` | `2,842.0` |
| `rschunk` (Rust, 1T) | 5 | `6.320s` | `5.489–9.227` | `189,880.8` | `53.87` | `69.2` | `80.9` |
| `rschunk` (Rust + Rayon, 20w) | 5 | `3.893s` | `3.458–4.015` | `308,265.3` | `87.45` | `100.3` | `110.9` |

Notably, **even single-threaded `rschunk` (`6.320s`, `69.2 MB` PSS) outperformed 20-worker `orjson` Python multiprocessing (`8.940s`, `556.0 MB` PSS)** by `1.41×` at `8.0×` lower PSS.

---

## 4. Historical `v0.1.0` — CPU Scaling Sweep (Medium 340.42 MB, ext4, 5 Runs Each)

| `RAYON_NUM_THREADS` | Median (s) | Docs/s | MB/s | Speedup vs 1T Rust | Peak PSS (MB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `5.629s` | `213,200.1` | `60.48` | `1.00×` | `69.8` |
| `2` | `4.108s` | `292,103.2` | `82.87` | `1.37×` | `71.4` |
| `4` | `2.636s` | `455,156.9` | `129.12` | `2.13×` | `74.0` |
| **`8`** | **`2.449s`** | **`490,061.1`** | **`139.02`** | **`2.30×`** | **`78.6`** |
| `16` | `6.293s` | `190,701.3` | `54.10` | `0.89×` | `93.0` |
| `20` | `3.533s` | `339,690.5` | `96.36` | `1.59×` | `101.6` |

**Finding:** All logical cores is **not** optimal here. **`RAYON_NUM_THREADS=8`** achieved peak throughput (`490,061 docs/s`, `139.0 MB/s`, `78.6 MB` PSS) — **32.05×** vs stdlib 1T and **3.65×** vs `orjson` MP 20w on Medium. The sharp regression at `16` threads reflects single-thread reader/writer ordering barriers interacting with WSL2 scheduling and the i7-13700H's hybrid P-core / E-core topology.

![Rayon CPU Scaling](../benchmarks/cpu_scaling.png)

---

## 5. Historical `v0.1.0` — Large (1.02 GB) & Stress (5.00 GB) Scaling (NTFS via WSL2 9p `/mnt/f`)

*Replicated corpora (30× and 147× Small) — run on `/mnt/f` to preserve host `C:` free disk space (`4.85 GB` free).*

### Large (1,021.26 MB — 3,600,000 docs, 3 runs each, SHA-256 `f6faa0fe...` identical)

| Engine | Median (s) | Min–Max (s) | Docs/s | MB/s | Peak PSS (MB) | Peak RSS (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Python MP (`orjson`, 20w) | `41.52s` | `40.65–42.66` | `86,710.7` | `24.60` | `406.6` | `2,098.2` |
| `rschunk` (Rust, 1T) | `46.98s` | `44.93–51.82` | `76,624.3` | `21.74` | `70.5` | `81.5` |
| `rschunk` (Rust + Rayon, 20w) | `48.44s` | `48.02–62.98` | `74,322.2` | `21.08` | `104.1` | `114.5` |

**Honest analysis of why `orjson` MP finished slightly faster on `/mnt/f`:** Every engine collapsed to the **same ~21–25 MB/s input ceiling** (~63–74 MB/s combined read+write), proving the workload was **9p NTFS I/O-bound, not CPU-bound**. Under WSL2 9p, `rschunk`'s atomic sibling temp-file write + final rename and single-thread `BufWriter` flushes incur extra 9p latency compared with overlapping parent writes, while **still using `3.91×` less PSS (`104.1 MB` vs `406.6 MB`) and `18.3×` less RSS (`114.5 MB` vs `2,098.2 MB`)**.

### Stress (5,004.19 MB — 17,640,000 docs, 1 pass, NTFS via WSL2 9p)

| Engine | Wall Time (s) | Docs/s | Input MB/s | Output Written | Peak PSS (MB) | Peak RSS (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rschunk` (Rust + Rayon, 20w) | `228.27s` | `77,277.2` | `21.92` | `10.50 GB` (`38,471,517` chunks) | **`100.8`** | **`111.0`** |

Exact `147×` scaled document, chunk, and per-category redaction counts verified (`sha256_checked=false` on the 10.5 GB 9p output to avoid extra I/O pass). Peak PSS stayed flat from **34 MB (`91.1 MB`) → 340 MB (`100.3 MB`) → 1.02 GB (`104.1 MB`) → 5.00 GB (`100.8 MB`)** across a **147×** corpus-size increase.

![Memory Scaling & 5 GB Live Timeline](../benchmarks/memory_scaling.png)

---

## 6. Prior Revision Comparison

*Reported separately from the v0.1.0 suite above because earlier runs used single cold passes prior to adding `max_batch_bytes`, atomic temp-file writes, and collision checks.*

| Revision | Small (34 MB) Wall Time | Docs/s | Key Change |
| --- | ---: | ---: | --- |
| Initial Rust (`Value` DOM, per-line `String`, owned `ChunkRecord`) | `0.543s` | `221,008` | First working implementation |
| Optimized Rust (`BorrowedCowStr`, contiguous arena, `ChunkRecordRef`) | `0.251s` | `478,222` | Eliminated ~750k heap allocations per 120k docs |
| Hardened v0.1.0 (10-run median, cold/warm, `max_batch_bytes` + atomic temp) | `0.297s` warm / `0.321s` median (20w) | `404,644` / `373,636` | Added safety guards & repeated-run measurement |

---

## 7. Redaction Quality Evaluation (Synthetic Labeled Corpus)

**Historical `v0.1.0` (`31` synthetic cases, pre-fix):**

| Category | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `jwt` | 4 | 0 | 0 | `1.0000` | `1.0000` | `1.0000` |
| `api_key` | 6 | 0 | 0 | `1.0000` | `1.0000` | `1.0000` |
| `email` | 5 | 0 | 0 | `1.0000` | `1.0000` | `1.0000` |
| `ipv4` | 7 | 1 | 0 | `0.8750` | `1.0000` | `0.9333` |
| `phone` | 5 | 0 | 1 | `1.0000` | `0.8333` | `0.9091` |
| **Micro-average** | **27** | **1** | **1** | **`0.9643`** | **`0.9643`** | **`0.9643`** |

**Current `v0.1.1` (`44` synthetic regression cases in `benchmarks/redaction_eval.json`):** micro-averaged Precision **`1.0000`**, Recall **`0.9767`**, F1 **`0.9882`** (`TP=42`, `FP=0`, `FN=1` — unformatted domestic 10-digit `4155550199` intentionally excluded to avoid numeric false positives in prose). Per-category F1: `jwt`, `api_key`, `email`, and `ipv4` = `1.0000`; `phone` = `0.9333` (`TP=7, FP=0, FN=1`). The earlier `1.2.3.4.5` IPv4 false positive is fixed by explicit dotted-digit boundary checks. *(Note: the historical 31-case and current 44-case sets are **different synthetic corpora and not strictly equivalent** comparisons. Both measure supported pattern-based detection on synthetic examples only — not real-world PII coverage.)*

---

## 8. `v0.1.1` Remediation Regression Gate (34.04 MB & 340.42 MB, ext4)

Measured on the exact same `fancyzhx/ag_news` corpus after upgrading to `pyo3 0.30.1`, adding `tempfile::NamedTempFile`, boundary-checked redaction, `max_line_bytes`, `CharChunkPlan`, and `pyo3::intern!` (all 6 engines byte-for-byte SHA-256 identical to `v0.1.0`, `544d0cd91aad...` on Small and `67c5fea98c12...` on Medium; `0` new false positives across all 120,000 AG News documents). Large (1.02 GB) and Stress (5.00 GB) were **not** re-run for `v0.1.1`, and the follow-on `v0.1.1` Medium CPU scaling sweep experienced laptop thermal throttling and is intentionally excluded from scaling claims.

| Metric (34.04 MB, 10 runs, ext4) | `v0.1.0` Historical | `v0.1.1` Gate | Notes |
| --- | ---: | ---: | --- |
| Rust compute-only (`bench_core.rs`) | `39.7 ms` | **`37.9 ms`** | `3.17M docs/s`, `776.8 MB/s` |
| Rust in-memory `process_batch` | `72.4 ms` | **`62.8 ms`** | `1.91M docs/s` |
| Python `process_batch` | `638.8 ms` | **`296.5 ms`** | **`2.15×` faster** (`pyo3::intern!` + `0.30.1`) |
| Warm streaming `process_jsonl_file` | `296.6 ms` | **`260.3 ms`** | **`461.0k docs/s`, `130.8 MB/s`** |
| `rschunk` 20w median (PSS) | `0.321s` (`91.1 MB`) | **`0.247s`** (`126.6 MB`) | `2.32×` vs `orjson` MP (`0.575s`, `437.0 MB` PSS) |
| `rschunk` 1T median (PSS) | `0.461s` (`67.8 MB`) | **`0.379s`** (`69.4 MB`) | Faster with flat 1T memory |

On Medium (340.42 MB, 3 runs, ext4): `rschunk` 20w **`3.119s`** (`384.7k docs/s`, `144.6 MB` PSS) vs `orjson` MP `8.206s` (`555.7 MB` PSS) — **`2.63×` faster at `74.0%` lower PSS**. The `~35 MB` PSS increase on 20-worker runs comes from per-thread lazy-DFA caches for the broadened Latin-extended email and JWT patterns. *(Note: the aggregate batch output budget `4 × max_batch_bytes` added right before tagging `v0.1.1` only affects high-amplification batches; normal prose batches at `chunk_size=160, overlap=32` average ~3.5 MiB estimated output per 4,096-doc batch, well below the 32 MiB threshold.)*

---

## 9. Reproducing the Visualizations

The editorial figures (`benchmark_overview.{png,svg}` and `benchmark_full.{png,svg}`) are generated purely from the versioned JSON files committed in `benchmarks/` — no dataset download, credentials, or benchmark rerun is required.

`matplotlib` and `numpy` are optional visualization dependencies (not runtime dependencies of `rschunk`):

```bash
pip install matplotlib numpy
python benchmarks/build_editorial_benchmarks.py
```
