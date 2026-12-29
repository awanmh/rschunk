# Batch-Size Break-Even & PyO3 FFI Overhead Study (`rschunk v0.1.1`)

This study answers a practical question raised after publishing `rschunk`'s streaming benchmarks:

> *"Where does `rschunk` break even on batch size? Keeping the corpus fixed and passing 1, 32, then 1,024 documents per PyO3 call, timed through to the Python result."*

**Short answer:** On this 120,000-document AG News corpus (`~257` chars/doc avg), **`rschunk` beats optimized pure Python even at `batch_size=1` (`4.12–4.35×` faster, `~1.6–1.7 µs`/call)** — there is no minimum batch required before `batch_size=1` wins. **However, we uncovered a real U-shaped Rayon parallelization cliff between `batch_size=2` and `128–256`:** because `rschunk v0.1.1`'s `process_batch` calls `texts.par_iter()` unconditionally without a sequential min-size threshold, multi-threaded `rschunk` (`8T`/`20T`) actually loses to single-threaded Python inside that mid-small band (`0.14–0.82×` on `8T` at `bs=2..64`, `0.15–0.61×` on `20T` at `bs=2..128`). Even `rschunk (1T)` dips briefly at `bs=2` (`0.49×`) and `bs=4` (`0.83×`) before recovering at `bs=8` (`1.35×`).

![rschunk Batch-Size Break-Even Overview](../benchmarks/batch_scaling_overview.png)

*Vector version: [`benchmarks/batch_scaling_overview.svg`](../benchmarks/batch_scaling_overview.svg) · Raw data: [`benchmarks/batch_scaling_results.json`](../benchmarks/batch_scaling_results.json), [`benchmarks/batch_scaling_results.csv`](../benchmarks/batch_scaling_results.csv) · Script: [`benchmarks/batch_scaling.py`](../benchmarks/batch_scaling.py).*

---

## 1. Environment & Methodology

- **Hardware & OS:** `13th Gen Intel(R) Core(TM) i7-13700H` (20 logical cores: 6 P-cores / 12 HT + 8 E-cores), `7.62 GiB` WSL2 RAM, Linux `6.6.87.2-microsoft-standard-WSL2`.
- **Software:** `rschunk 0.1.1` (PyO3 `0.30.1`, `--release`, thin LTO), Python `3.12.3`, `psutil 7.2.2`.
- **Fixed corpus:** `120,000` real AG News articles (`data/real_corpus.jsonl`, `15.16%` deterministic synthetic PII/secrets, `seed=42`; avg `257.1` chars, median `242`, p95 `432`, max `1,162`), `chunk_size=160` chars, `overlap=32` chars, `mode="chars"`.
- **Fixed workload, varying call granularity:** `batch_size ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 120000}`, including the final partial batch (e.g., `1,216` docs at `bs=4,096`).
- **Strictly equivalent Python-facing boundary:** Every engine accepts `list[str]` and returns the complete flattened `list[dict]` (`doc_id`, `chunk_index`, `total_chunks`, `text`, `redaction_stats`). Zero JSON parsing, disk I/O, or serialization occurs inside the timed region.
- **Baselines:**
  - `python_opt_1t`: Single-threaded optimized Python reusing `benchmarks/baseline.py`'s exact C-level literal guards and boundary-checked regexes + in-memory char chunker.
  - `python_opt_mp`: Persistent `ProcessPoolExecutor(max_workers=20)` warmed up before timing (`startup = 0.047s` recorded separately). For `bs ≤ 8`, IPC calls per run were capped at `1,000` (flagged `extrapolated_from_subset=true` in JSON/CSV; `10,000–80,000` real IPC calls measured across 10 runs).
  - `rschunk_1t`, `rschunk_8t`, `rschunk_20t`: Fresh subprocesses configuring `RAYON_NUM_THREADS=1, 8, 20`.
- **Controls:** `warmup=2`, `runs=10`, randomized engine order (`['rschunk_8t', 'python_opt_mp', 'rschunk_1t', 'rschunk_20t', 'python_opt_1t']`) and shuffled batch-size order per round. Memory polling (`psutil` tree PSS, `10 ms`) ran in a **separate pass outside timing**.
- **Sensor limitation:** WSL2 exposes only nominal CPU frequency (`2,918.4 MHz` constant in `/proc/cpuinfo`) and no `thermal_zone` hardware temperature sensors; thermal throttling could not be directly logged.
- **Output parity:** Full-corpus normalized SHA-256 matched identically across all 5 engines and representative batch sizes (`1, 32, 1024, 4096`): `1cb14c9095e96b0a6b85cb93b4a77ea8ee956570bae534251a2026c82ce156df` (`261,711` chunks, `51,618` redactions).

---

## 2. Full Results (120,000 Docs, Median of 10 Runs)

| Batch Size | `py_opt_1t` (d/s) | `py_opt_mp` 20w (d/s) | `rschunk_1t` (d/s) | `rschunk_8t` (d/s) | `rschunk_20t` (d/s) | `1T / py1` | `8T / py1` | `20T / py1` | `8T / mp` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1`** | `93.4k` | `2.7k`* | **`403.4k`** | `385.1k` | **`406.4k`** | **`4.32×`** | **`4.12×`** | **`4.35×`** | `144.79×` |
| `2` | `94.1k` | `3.6k`* | `46.1k` | `13.5k` | `16.8k` | `0.49×` | `0.14×` | `0.18×` | `3.72×` |
| `4` | `96.2k` | `4.8k`* | `80.1k` | `13.3k` | `14.9k` | `0.83×` | `0.14×` | `0.15×` | `2.75×` |
| `8` | `96.9k` | `6.3k`* | `130.9k` | `17.0k` | `16.0k` | `1.35×` | `0.17×` | `0.17×` | `2.72×` |
| `16` | `97.0k` | `7.1k` | `210.6k` | `27.9k` | `16.9k` | `2.17×` | `0.29×` | `0.17×` | `3.91×` |
| **`32`** | `96.8k` | `11.6k` | **`254.2k`** | `45.0k` | `20.5k` | **`2.62×`** | **`0.47×`** | `0.21×` | `3.88×` |
| `64` | `96.3k` | `22.0k` | `331.7k` | `79.0k` | `34.5k` | `3.45×` | `0.82×` | `0.36×` | `3.58×` |
| `128` | `97.4k` | `39.9k` | `357.9k` | `150.1k` | `59.4k` | `3.68×` | `1.54×` | `0.61×` | `3.76×` |
| `256` | `93.2k` | `66.8k` | `349.9k` | `251.1k` | `99.5k` | `3.75×` | `2.69×` | `1.07×` | `3.76×` |
| `512` | `93.1k` | `91.7k` | `389.0k` | `379.1k` | `150.4k` | `4.18×` | `4.07×` | `1.62×` | `4.13×` |
| **`1,024`** | `88.7k` | `126.8k` | `383.9k` | **`416.0k`** | `221.4k` | `4.33×` | **`4.69×`** | `2.50×` | `3.28×` |
| `2,048` | `83.7k` | `165.7k` | `388.1k` | `489.6k` | `282.3k` | `4.64×` | `5.85×` | `3.37×` | `2.96×` |
| **`4,096`** | `85.8k` | `194.4k` | **`407.3k`** | **`508.3k`** | `387.8k` | `4.75×` | **`5.92×`** | `4.52×` | `2.62×` |
| `8,192` | `84.0k` | `206.2k` | `387.6k` | `455.5k` | `434.2k` | `4.61×` | `5.42×` | `5.17×` | `2.21×` |
| `120,000` | `82.5k` | `207.6k` | `391.6k` | `389.4k` | **`483.7k`** | `4.75×` | `4.72×` | **`5.86×`** | `1.88×` |

*\*`py_opt_mp` at `bs ≤ 8` extrapolated from `1,000` real IPC calls per run (10,000 calls total across 10 runs).*

![Throughput vs Batch Size](../benchmarks/batch_scaling/throughput_vs_batch.png)

![Speedup vs Batch Size](../benchmarks/batch_scaling/speedup_vs_batch.png)

---

## 3. Break-Even Analysis & Why the U-Shaped Dip Happens

| Engine | Wins at `bs=1`? | Consistent median win vs `py_opt_1t` (after dip) | Non-overlapping min–max win | Peak throughput (`batch_size`) | `95%` of peak reached |
| --- | --- | ---: | ---: | ---: | ---: |
| `rschunk_1t` | **Yes (`4.32×`)** | `bs=8` (dip at `2, 4`) | `bs=8` | `407.3k d/s` (`4,096`) | **`bs=1`** |
| `rschunk_8t` | **Yes (`4.12×`)** | `bs=128` (dip at `2..64`) | `bs=256` | **`508.3k d/s` (`4,096`)** | `bs=2,048` |
| `rschunk_20t` | **Yes (`4.35×`)** | `bs=256` (dip at `2..128`) | `bs=512` | `483.7k d/s` (`120,000`) | `bs=120,000` |

Against `python_opt_mp` (20w persistent pool), all three `rschunk` configurations beat `python_opt_mp` in median throughput at **every** tested batch size (`1.88×–144.8×`), because IPC pickling of `list[str]` and `list[dict]` dominates multiprocessing for in-memory batches.

**Root cause of the `bs=2..128` dip:** In `rschunk v0.1.1`, `src/pipeline.rs` invokes `texts.par_iter()` unconditionally inside `process_batch`.
- At `bs=1`, Rayon executes immediately on the calling thread with no cross-thread synchronization (`1.6–1.7 µs` median call latency).
- At `bs=2`, Rayon enters its parallel split/join path; on 8–20 threads across WSL2 vCPUs, waking/parking worker threads costs `~0.1–1.5 ms` per batch — **orders of magnitude larger than the `~10–150 µs` of actual regex/chunking work**.
- Beyond `bs=4,096`, `rschunk_8t` sees diminishing returns (and higher variance, CV `27.6–39.5%` at `4k–120k`), while `rschunk_20t` only edges past `8T` at the full `120,000`-doc batch (with `37.2%` CV).

*Future maintenance note (not applied — `v0.1.1` is feature-frozen):* switching to a sequential iterator when `texts.len() < threshold` (e.g., `~128–256` for typical ~250-char docs, or a byte-volume threshold) would eliminate this entire dead zone.

---

## 4. Call Latency, Amortized Time & Native Rust FFI Estimate

Amortized per-document time (`total_time / 120,000`) is **not** individual request latency when batching. Measured single-call latencies (median / p95 / p99 in ms) vs amortized µs/doc:

| Batch Size | `py_opt_1t` med / p99 (`amort.`) | `rschunk_1t` med / p99 (`amort.`) | `rschunk_8t` med / p99 (`amort.`) | `rschunk_20t` med / p99 (`amort.`) |
| ---: | ---: | ---: | ---: | ---: |
| `1` | `0.0067 / 0.0390 ms` (`10.7 µs`) | `0.0016 / 0.0099 ms` (`2.5 µs`) | `0.0017 / 0.0112 ms` (`2.6 µs`) | `0.0017 / 0.0101 ms` (`2.5 µs`) |
| `32` | `0.3179 / 0.5700 ms` (`10.3 µs`) | `0.1054 / 0.2226 ms` (`3.9 µs`) | `0.6634 / 3.0795 ms` (`22.2 µs`) | `1.4829 / 4.1744 ms` (`48.8 µs`) |
| `128` | `1.2837 / 1.9531 ms` (`10.3 µs`) | `0.3248 / 1.8408 ms` (`2.8 µs`) | `0.8035 / 5.2497 ms` (`6.7 µs`) | `2.0088 / 5.5603 ms` (`16.8 µs`) |
| `1,024` | `10.626 / 51.804 ms` (`11.3 µs`) | `2.1481 / 4.8846 ms` (`2.6 µs`) | `1.8317 / 7.3377 ms` (`2.4 µs`) | `4.0013 / 9.5438 ms` (`4.5 µs`) |
| `4,096` | `41.846 / 93.425 ms` (`11.7 µs`) | `9.3005 / 57.427 ms` (`2.5 µs`) | `7.5735 / 51.554 ms` (`2.0 µs`) | `9.4080 / 51.834 ms` (`2.6 µs`) |
| `120,000` | `1,444.4 / 1,449.1 ms` (`12.1 µs`) | `308.5 / 365.2 ms` (`2.6 µs`) | `266.9 / 630.6 ms` (`2.6 µs`) | `258.1 / 304.1 ms` (`2.1 µs`) |

![Batch Call Latency vs Batch Size](../benchmarks/batch_scaling/latency_vs_batch.png)

**Native Rust reference (`examples/bench_core.rs`, `bs=120,000`, 10 runs, no PyO3):**

| Workers | Native Compute-Only | Native Rust `process_batch` | Python `process_batch` | **Estimated** FFI + Dict Conversion |
| --- | ---: | ---: | ---: | ---: |
| `1T` | `106.3 ms` (`1.13M d/s`) | `132.0 ms` (`909k d/s`) | `308.5 ms` | `~176.6 ms` (`~57%`) |
| `8T` | `19.5 ms` (`6.16M d/s`) | `34.1 ms` (`3.52M d/s`) | `266.9 ms` | `~232.8 ms` (`~87%`) |
| `20T` | `31.7 ms` (`3.79M d/s`) | `47.6 ms` (`2.52M d/s`) | `258.1 ms` | `~210.4 ms` (`~82%`) |

*Note: FFI + Python dict conversion values are **estimates** obtained by subtracting separately measured native Rust `process_batch` median from Python `process_batch` median, not directly instrumented spans.*

---

## 5. Document-Length Sensitivity (`20,000` Docs, 5 Runs)

Break-even depends strongly on work per document:

| Doc Length | `bs=1` (`rs1 / rs8 / rs20`) | `bs=4` (`rs1 / rs8 / rs20`) | `bs=32` (`rs1 / rs8 / rs20`) | `bs=256` (`rs1 / rs8 / rs20`) | `bs=1,024` (`rs1 / rs8 / rs20`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Short (`50` chars)** | `2.09× / 2.17× / 2.13×` | `0.12× / 0.02× / 0.02×` | `0.62× / 0.06× / 0.03×` | `1.43× / 0.39× / 0.13×` | `1.79× / 1.25× / 0.44×` |
| **Standard (`~257` chars)** | `5.38× / 4.70× / 3.80×` | `0.95× / 0.15× / 0.12×` | `3.16× / 0.48× / 0.21×` | `4.65× / 2.69× / 1.11×` | `5.30× / 5.11× / 2.13×` |
| **Long (`~2,000` chars)** | `9.85× / 8.73× / 9.27×` | `4.75× / 1.79× / 1.54×` | `6.92× / 5.70× / 2.42×` | `8.79× / 10.70× / 7.96×` | `8.42× / 12.78× / 12.00×` |

- On **short** 50-char strings, `rschunk_8t` only recovers past `python_opt_1t` at `bs=1,024` (`1.25×`).
- On **long** ~2,000-char documents, per-document work dwarfs Rayon overhead — **no dead zone occurs**, and `rschunk_8t` reaches **`12.78×`** at `bs=1,024`.

---

## 6. Peak Memory (PSS) vs Batch Size

Measured in a separate pass outside timing runs (`psutil` recursive tree PSS, `10 ms` interval):

- For `bs=1..4,096`, `rschunk_1t` holds steady at **`91.1–110.1 MB`**, `rschunk_8t` at **`91.1–130.1 MB`**, `rschunk_20t` at **`91.6–164.8 MB`**, and `python_opt_1t` at **`87.2–96.7 MB`**.
- At the full `120,000`-doc batch, materializing all `261,711` chunk dicts simultaneously pushes `rschunk` to **`375–413 MB` PSS** (Rust `Vec<ChunkRecord>` and Python `list[dict]` coexist during conversion) vs `222 MB` for `python_opt_1t`. For large corpora, prefer `process_jsonl_file` or bounded batches (`1,024–4,096`).

![Peak Memory vs Batch Size](../benchmarks/batch_scaling/memory_vs_batch.png)

---

## 7. Streaming Request Simulation *(Simulated — Not Live Network Traffic)*

Discrete-event simulation using a seeded Poisson arrival process (`4,096` requests/rate, `seed=42`) parameterized by the **measured median WSL2 batch latencies** above (modeling accumulation wait + queueing + processing; excludes network/HTTP overhead):

| Arrival Rate | Immediate (`B=1`) p95 | Fixed `B=32` p95 | Fixed `B=1024` p95 | Adaptive (`≤1024, 10 ms`) p95 | Adaptive (`≤1024, 50 ms`) p95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `10 docs/s` | **`0.002 ms`** | `3,244 ms` | `97,252 ms` | `10.1 ms` | `50.2 ms` |
| `100 docs/s` | **`0.002 ms`** | `333 ms` | `10,008 ms` | `10.2 ms` | `50.4 ms` |
| `1,000 docs/s` | **`0.002 ms`** | `32.5 ms` | `964 ms` | `10.5 ms` | `49.4 ms` |
| `10,000 docs/s` | **`0.002 ms`** | `4.0 ms` | `99.6 ms` | `10.4 ms` | `49.0 ms` |

![Streaming Request Simulation](../benchmarks/batch_scaling/streaming_latency.png)

**Takeaway:** At `10–10,000 docs/s`, **waiting to fill a batch strictly worsens user-facing latency** without saturating even a single immediate worker (`~385k docs/s` capacity at `bs=1`). Batch accumulation only helps when traffic approaches single-call capacity or when you already receive pre-grouped bulk workloads (e.g., offline RAG ingestion).

---

## 8. Practical Recommendations for `rschunk v0.1.1`

1. **Stream of individual requests (`bs=1`):** Call `rschunk.process_batch([doc], ...)` immediately — do **not** add a wait timer to fill a batch. It already beats optimized Python 1T by **`4.1–4.3×`** (`~1.7 µs` median).
2. **Pre-grouped small/medium batches (`bs=2..128`, ~250-char docs):** Set `RAYON_NUM_THREADS=1` (gives `2.2–3.7×` over Python 1T at `bs=16..128`, avoiding the multi-thread Rayon dip) — or wait until `bs ≥ 512` before enabling multi-threading.
3. **Bulk in-memory ingestion (`≥ 1,024` docs):** Use `RAYON_NUM_THREADS=8` with `batch_size=1,024–4,096` (`416–508k docs/s`, `116–130 MB` PSS). All 20 logical cores are not faster on this hybrid CPU until full-corpus batches (`120k`), where memory also spikes (`~413 MB` PSS).
4. **Files / large corpora:** Prefer `rschunk.process_jsonl_file` to avoid Python `list[dict]` conversion overhead (`~82–87%` of `process_batch` at `120k`) and keep PSS flat.

---

## 9. Reproduce

```bash
# Run full benchmark study (Linux/WSL2 recommended for PSS accounting)
python benchmarks/batch_scaling.py run --input data/real_corpus.jsonl --runs 10 --warmup 2 --seed 42 --mp-tiny-max-calls 1000

# Regenerate all charts from committed JSON (requires matplotlib, numpy, pillow)
python benchmarks/batch_scaling.py plot
```
