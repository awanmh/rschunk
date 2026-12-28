# Engineering Decisions — `rschunk` v0.1.0

This document records the core architectural decisions, trade-offs, and known limitations behind `rschunk`.

## 1. Why Rust?

Preprocessing text for AI/RAG ingestion (JSONL parsing, pattern-based redaction, overlapping sliding-window chunking) is CPU-bound and allocation-heavy. Rust delivers:

- **Linear-time regex execution:** The `regex` crate uses NFA/DFA automata without backtracking, eliminating catastrophic ReDoS tail-latency spikes on untrusted text.
- **Memory safety without GC pauses:** Compile-time ownership and borrowing keep tail latency predictable and peak memory tight.
- **Zero `unsafe` code:** The entire library and extension layer are written in safe Rust.

## 2. Why PyO3 (and staying on `0.25`)?

Python remains the dominant orchestration language for ML/data pipelines. PyO3 exposes a native extension module (`rschunk._rschunk`) with clean Python exception mapping (`PyValueError`, `PyIOError`) and minimal glue code.

PyO3 is intentionally pinned at `0.25` for v0.1.0 because it provides mature, well-tested `py.allow_threads(...)` GIL-release semantics and supports CPython 3.10–3.13 without introducing unnecessary upgrade churn during release finalization.

## 3. Why Rayon?

`rayon` provides work-stealing data parallelism over slices (`par_iter()`) with zero boilerplate and deterministic `.collect()` ordering. Unlike Python's `ProcessPoolExecutor`:

- Threads share read-only compiled regex automata (`LazyLock<RegexSet>` / `LazyLock<[RedactionRule; 5]>`) with zero duplication.
- There is no process-spawn cost, no copy-on-write page divergence, and no `pickle` IPC serialization between workers.

Rayon's global thread pool is configurable via `RAYON_NUM_THREADS` prior to the first parallel call. Creating per-call custom pools was intentionally omitted in v0.1.0 to keep resource usage predictable and avoid pool-thrashing.

## 4. Why Streaming + Dual Batch Limits (`batch_size` & `max_batch_bytes`)?

Loading an entire multi-GB JSONL dump into memory fails quickly on constrained nodes. `process_jsonl_file` streams input through a 1 MiB `BufReader`, accumulates lines into a single reusable contiguous `String` arena (`batch_data`) plus offset tuples (`batch_meta`), processes each batch in parallel on Rayon, and writes serialized chunk bytes sequentially through a 1 MiB `BufWriter`.

Flushing triggers when **either**:

1. `batch_meta.len() >= batch_size` (default: `4096` documents), **or**
2. `batch_data.len() >= max_batch_bytes` (default: `8 MiB` raw input bytes).

When a single document exceeds `max_batch_bytes`, it is processed alone as a one-item batch. After oversized records, both `line_buf` and `batch_data` shrink back toward configured bounds so one anomalous line cannot permanently bloat resident memory.

**Honest memory caveat:** Peak memory is bounded by the batch budget *plus* Rayon per-batch output buffers and the size of the largest single record. If a single input document is 500 MB, processing it requires memory proportional to that single document (it is not strictly O(1) for unbounded line lengths).

## 5. Why `Cow` Borrowing & Zero-DOM `serde` Deserialization?

Two subtle details dramatically reduce heap allocations per document:

1. **Custom `BorrowedCowStr` / `MaybeBorrowedStr` visitors:** Serde's default `Deserialize` impl for `Cow<'de, str>` always allocates an owned `String` for coherence reasons. Our custom visitors invoke `visit_borrowed_str` so unescaped JSON keys and text values borrow straight from the contiguous `batch_data` arena with zero allocation (falling back to `Cow::Owned` only when JSON escape sequences are present).
2. **`serde::de::IgnoredAny`:** Unrelated metadata fields are skipped directly by the JSON tokenizer without building a `serde_json::Value` DOM tree.
3. **`RegexSet` + `Cow<'_, str>` fast path:** Clean documents (~85% of the benchmark corpus) return `Cow::Borrowed(text)` after one `RegexSet` pre-filter scan — zero allocations for redaction. Only matched categories execute `replace_and_count`.
4. **Borrowed `ChunkRecordRef<'a>`:** Streaming serialization writes chunks straight from `&str` slices without allocating per-chunk `String`s or cloning `doc_id`.

This is **not** strictly "zero-copy end-to-end" (reading into `line_buf`, copying into `batch_data`, handling JSON escapes, redacting matching lines, and writing serialized JSONL output buffers still allocate), and documentation avoids overclaiming zero-copy everywhere.

## 6. Why Atomic Sibling Temp-File Writes?

If parsing fails at line 50,000, writing directly to `output_path` leaves truncated corrupt output and destroys any previous file at that path. Writing to a sibling `.rschunk.<pid>.<seq>.tmp` file guarded by a `Drop` cleanup struct and committing via `fs::rename` guarantees atomic replacement on success and clean rollback on failure. Non-regular special outputs (e.g., `/dev/null`) bypass temp+rename and write directly.

## 7. Why Python FFI Boundary Crossings Matter

`process_batch(texts, ...)` must convert Python `list[str]` into Rust `Vec<String>` and `Vec<ChunkRecord>` back into Python `list[dict]` **while holding the GIL**. Only the inner redaction and chunking compute executes GIL-free. In contrast, `process_jsonl_file` crosses the PyO3 boundary **once per file**, maximizing Rust's advantage and releasing the GIL for all I/O, JSON parsing, redaction, chunking, and serialization.

## 8. Why PSS Beats Summed RSS for Multiprocessing Comparisons

On Linux `fork()`, worker processes initially share parent interpreter and module pages via copy-on-write (CoW). Summing `rss` across 20 forked processes counts those shared pages up to 20 times, inflating the multiprocessing baseline unfairly (e.g., >1.1 GB RSS vs ~220 MB PSS in our runs). **PSS (Proportional Set Size)** divides shared pages proportionally across processes sharing them, giving a much more accurate picture of true physical memory footprint. We report both PSS and RSS for full transparency.

## 9. Known Architectural Limitations

- **Pattern-based redaction only:** Regex rules detect structured tokens (JWT, supported API key prefixes, email, valid-octet IPv4, separated/international phone numbers). They do **not** detect names, addresses, SSNs, credit cards, IPv6, arbitrary unknown secret formats, or unformatted 10-digit phone numbers. `rschunk` is a fast pre-filter layer — **not** a standalone privacy or regulatory compliance guarantee (e.g., GDPR/HIPAA).
- **No lookaround:** Rust `regex` forbids lookahead/lookbehind to guarantee linear-time execution, so 5-octet strings like `1.2.3.4.5` partially match `1.2.3.4`.
- **Scalar-value character chunking:** `mode="chars"` slices Unicode scalar values (`char`), matching Python `len(str)` and slicing semantics rather than UAX #29 grapheme clusters. Combining marks or ZWJ emoji sequences may split across chunk boundaries.
- **Single-thread reader/writer & batch ordering barrier:** Preserving deterministic output order requires reading and writing sequentially and synchronizing at batch boundaries. On fast 20-core CPUs, this limits scaling past ~8–16 threads.
- **No streaming compression / remote object stores:** Only local UTF-8 JSONL files and in-memory Python `list[str]` batches are supported in v0.1.0.
