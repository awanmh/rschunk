# Interview Guide — `rschunk` v0.1.0

24 project-specific senior engineering questions and concise, code-grounded answers covering Rust internals, PyO3/FFI, parallelism, memory, determinism, benchmarking, and trade-offs.

---

### Ownership, Borrowing, Lifetimes & `Cow`

1. **Where does `rschunk` use `Cow<'_, str>`, and why?**
   - In two places: (1) `redactor::redact(text: &str) -> (Cow<'_, str>, RedactionStats)` returns `Cow::Borrowed(text)` when `RegexSet` reports zero matches (~85% of docs), allocating only when a replacement occurs; (2) `BorrowedCowStr` / `MaybeBorrowedStr` in `src/pipeline.rs` borrow unescaped JSON strings directly from the contiguous `batch_data` arena, falling back to `Cow::Owned` only when escape sequences (like `\"` or `\n`) require unescaping.

2. **Why didn't you just use `map.next_key::<Cow<'de, str>>()` with Serde?**
   - Serde's standard `Deserialize` implementation for `Cow<'de, str>` always deserializes as `Cow::Owned(String)` due to trait coherence constraints. Writing a tiny custom visitor that implements `visit_borrowed_str` unlocks actual zero-allocation borrowing from `raw_line: &'de str`.

3. **How are lifetimes structured in `process_one_line`?**
   - `raw_line` borrows a `&str` slice of `batch_data` for the duration of a single Rayon closure call. `FieldExtractor` yields `ExtractedFields<'de>` referencing `raw_line`, `redact` yields `Cow<'_, str>` referencing `raw_text`, and `ChunkRecordRef<'a>` borrows `&'a Value` and `&'a str` straight into `serde_json::to_writer` before `ProcessedLine` leaves the closure. No dangling references are possible because only owned `encoded_chunks: Vec<u8>` escapes the closure.

4. **Why is `ChunkRecord` separate from `ChunkRecordRef<'a>`?**
   - `process_batch` returns owned `ChunkRecord` structs across the PyO3 boundary to build Python dicts, while `process_jsonl_file` immediately serializes chunks to bytes and drops them. Using `ChunkRecordRef<'a>` in the streaming path avoids cloning `doc_id` and allocating per-chunk `String`s (eliminating ~261k heap allocations per 120k docs).

---

### Heap Allocation & Memory Locality

5. **What optimization produced the biggest speedup between the first and second Rust implementations?**
   - Eliminating ~750k avoidable heap allocations per 120k docs: replacing `serde_json::Value` DOM parsing + `String` keys with zero-DOM `IgnoredAny` + `BorrowedCowStr`, replacing `Vec<(usize, usize, String)>` with one contiguous reusable `batch_data: String` + offset tuples, and serializing via `ChunkRecordRef` + `for_each_char_chunk`. That cut cold-start end-to-end runtime on 34 MB from `0.543s` (`221k docs/s`) to `0.251s` (`478k docs/s`).

6. **How does the contiguous batch arena help CPU caches?**
   - Instead of chasing 4,096 separate heap pointers across the allocator freelist, `batch_data` packs consecutive JSONL lines tightly into contiguous memory. Sequential reads and Rayon worker scans enjoy far better spatial locality and lower TLB/allocator contention.

7. **Wait — is `rschunk` truly "zero-copy"?**
   - No, and we don't claim it is. Reading lines from the OS into `line_buf`, appending into `batch_data`, unescaping JSON strings when needed, rewriting matched PII strings, and writing encoded JSONL bytes all copy memory. What *is* zero-allocation is skipping clean docs during redaction, borrowing unescaped JSON keys/values from the batch arena, and slicing ASCII/Unicode chunks without per-chunk `String`s.

8. **What happens if a single line is 200 MB?**
   - The byte budget `max_batch_bytes` (default 8 MiB) flushes any accumulated records before appending the oversized line, then processes that 200 MB line alone as a one-item batch. Afterward, `line_buf` shrinks back toward 64 KiB and `batch_data` shrinks toward `max_batch_bytes` so the spike isn't retained. Peak RAM during that single record is still proportional to that record.

---

### Parallelism, GIL & FFI Boundaries

9. **How does GIL release work in PyO3 0.25?**
   - `py.allow_threads(|| ...)` releases the GIL before running Rust code and reacquires it on exit. In `test_gil_release.py`, a concurrent pure-Python heartbeat thread executes `sum(range(200))` repeatedly while `process_batch` runs, confirming Python threads aren't blocked.

10. **What still happens *under* the GIL in `process_batch`?**
    - Converting Python `list[str]` into Rust `Vec<String>` before entering `allow_threads`, and converting `Vec<ChunkRecord>` back into Python `list[dict]` after returning. `process_jsonl_file` avoids per-record FFI marshaling by crossing the boundary once per file.

11. **Why does `rschunk` avoid `unsafe` in its PyO3 and Rayon layers?**
    - Safe Rust + `PyO3` + `Rayon` already hits hundreds of thousands of docs/sec without manual pointer arithmetic or lifetime transmutes. Introducing `unsafe` would add UB risk with no justified bottleneck evidence.

12. **Why does `rschunk` scale sub-linearly from 8 to 20 threads on an i7-13700H?**
    - Three real bottlenecks: (1) sequential single-thread `BufReader` parsing line boundaries and sequential `BufWriter` draining batches, (2) batch-boundary synchronization barriers, and (3) the i7-13700H's hybrid architecture (6 P-cores / 12 hyperthreads + 8 E-cores) sharing memory bandwidth.

13. **Why did `batch_size=16384` run slower than `4096` in early profiling?**
    - Larger micro-batches exceed L2/L3 cache friendliness, increase peak working-set allocation across 20 concurrent workers, and lengthen tail waits at each batch synchronization barrier before writing begins.

---

### Determinism, Correctness & Streaming

14. **How do you guarantee deterministic output order across thread counts?**
    - Each batch preserves original `(line_number, doc_index, start, end)` offsets. Rayon's `par_iter().map(...).collect::<Result<Vec<_>, _>>()` preserves input index order identically regardless of worker scheduling, and the sequential flush loop writes `ProcessedLine` buffers in that exact order. `test_deterministic_output_across_worker_counts` verifies identical SHA-256 hashes at `RAYON_NUM_THREADS=1, 4, 8, 20`.

15. **How does `rschunk` ensure Unicode correctness during chunking?**
    - ASCII strings take a fast byte-indexed path (`chars == bytes`). Non-ASCII strings build a `char_indices()` byte-offset table once and slice strictly on UTF-8 character boundaries (scalar values), preventing invalid-UTF-8 panics and matching Python `len(str)` / slicing exactly.

16. **What is the subtle limitation with `mode="chars"` and combining characters?**
    - It counts Unicode scalar values (`char`), not extended grapheme clusters (UAX #29). For example, `e\u0301` is 2 scalar values, so a chunk boundary can separate the base `e` from its acute mark `\u0301` — identical to Python's `str` slicing.

17. **How does `rschunk` prevent corrupting input files or leaving partial outputs?**
    - `paths_refer_to_same_file` checks raw equality, `canonicalize()`, and Unix `(dev, ino)` (catching symlinks and hardlinks) before opening output, rejecting collisions with `ValueError`. Regular file outputs write to a sibling `.rschunk.<pid>.<seq>.tmp` file guarded by a `Drop` cleanup struct and atomically `fs::rename` into place only after `flush()` succeeds.

---

### Regex & Redaction Trade-Offs

18. **Why does Rust's `regex` crate reject lookahead/lookbehind, and how does that affect `rschunk`?**
    - Rejecting lookaround and backreferences lets `regex` guarantee linear-time O(n) NFA/DFA matching, eliminating ReDoS risks on adversarial LLM corpora. The trade-off is minor precision limits such as `1.2.3.4.5` partially matching `1.2.3.4`.

19. **Why run `RegexSet` before `replace_and_count`?**
    - `RegexSet` evaluates all 5 patterns in a single pass. On corpora where ~85% of docs contain zero matches, clean docs skip all 5 replacement regexes and incur zero heap allocations. On dirty docs, only the specific pattern indices reported by `RegexSet` execute.

20. **Why is rule ordering `JWT -> API Key -> Email -> IPv4 -> Phone` critical?**
    - Structured tokens like JWTs and API keys could otherwise be partially matched by shorter generic patterns. Replacing specific tokens first with `[REDACTED_*]` placeholders (which contain only uppercase letters, underscores, and brackets) guarantees subsequent rules cannot corrupt them.

---

### Benchmarking, Fairness & Failure Cases

21. **How did you avoid an unfair "strawman" Python baseline?**
    - In addition to the original stdlib `json` + `re` single-threaded and multiprocessing baselines, we added **optimized Python** baselines using `orjson`, binary 1 MiB buffered I/O, a combined single-scan regex pre-filter, `fout.tell()` byte accounting (no double UTF-8 encoding), and single-`bytes` IPC payloads over `ProcessPoolExecutor`.

22. **Why compare PSS instead of summed RSS for `ProcessPoolExecutor`?**
    - Under Linux `fork()`, 20 workers share read-only interpreter/library pages via copy-on-write. Summing RSS counts those shared pages ~20 times (~1.17 GB), while PSS divides shared pages proportionally (~222 MB) — reflecting real physical memory cost.

23. **How do you distinguish byte-for-byte parity from semantic parity?**
    - Outputs from `python_single`, `python_mp`, `rschunk_1t`, and `rschunk` are compared via full-file SHA-256 hash (byte-for-byte parity). If `orjson` differs on escaping/serialization details for any character, we verify identical `documents_processed`, `chunks_written`, `redaction_stats`, and sample record-by-record equality (semantic parity) rather than fudging the hash gate.

24. **Where might `rschunk` *not* beat Python or where does it fall short?**
    - For tiny inputs (<100 docs), subprocess/cold-start `LazyLock` regex compile (~24 ms) and Rayon pool startup dominate runtime — Python is simpler and fast enough. For compliance-grade PII detection (names, addresses, SSNs, unstructured secrets, context-dependent entities), regex alone is insufficient and should be paired with NER/classifier stages or dedicated DLP tooling.
