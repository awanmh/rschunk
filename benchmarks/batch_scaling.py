"""Batch-size break-even, PyO3 FFI overhead, and streaming latency study for rschunk.

Measures end-to-end Python-facing `process_batch` throughput, latency, memory (PSS),
and break-even points against optimized pure-Python baselines across a fixed corpus.

Benchmarks (strictly equivalent in-memory `list[str]` -> `list[dict]`, no JSON/I/O):
  - python_opt_1t : Optimized single-threaded Python (`redact_text_python_opt` + char chunker)
  - python_opt_mp : Optimized persistent `ProcessPoolExecutor` (20 workers)
  - rschunk_1t    : `rschunk.process_batch` with `RAYON_NUM_THREADS=1`
  - rschunk_8t    : `rschunk.process_batch` with `RAYON_NUM_THREADS=8`
  - rschunk_20t   : `rschunk.process_batch` with `RAYON_NUM_THREADS=20`

Usage:
    # Full study (run inside WSL2/Linux for PSS measurement)
    python benchmarks/batch_scaling.py run --input data/real_corpus.jsonl --runs 10

    # Regenerate charts from committed JSON (no benchmark rerun required)
    python benchmarks/batch_scaling.py plot
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.baseline import (  # noqa: E402
    PLACEHOLDER_API_KEY,
    PLACEHOLDER_EMAIL,
    PLACEHOLDER_IPV4,
    PLACEHOLDER_JWT,
    PLACEHOLDER_PHONE,
    _HAS_DIGIT,
    _RE_API_KEY,
    _RE_EMAIL,
    _RE_IPV4,
    _RE_JWT,
    _RE_PHONE,
    _replace_bounded,
)

BENCH_DIR = Path(__file__).resolve().parent
ASSETS_DIR = REPO_ROOT / "assets"
LOGO_PATH = ASSETS_DIR / "logo.png"
CHARTS_DIR = BENCH_DIR / "batch_scaling"
DEFAULT_RESULTS = BENCH_DIR / "batch_scaling_results.json"
DEFAULT_CSV = BENCH_DIR / "batch_scaling_results.csv"

CHUNK_SIZE = 160
OVERLAP = 32
MODE = "chars"
BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 120000]
ENGINES = ["python_opt_1t", "python_opt_mp", "rschunk_1t", "rschunk_8t", "rschunk_20t"]
DOC_LEN_BATCH_SIZES = [1, 4, 16, 32, 64, 256, 1024, 4096]
ENGINE_LABELS = {
    "python_opt_1t": "Python 1T (opt)",
    "python_opt_mp": "Python MP (opt, 20w)",
    "rschunk_1t": "rschunk (1T)",
    "rschunk_8t": "rschunk (8T)",
    "rschunk_20t": "rschunk (20T)",
}
MP_WORKERS = 20


# ---------------------------------------------------------------------------
# Equivalent in-memory optimized Python implementation
# ---------------------------------------------------------------------------
def _process_batch_python_opt(
    texts: list[str],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
) -> list[dict[str, Any]]:
    """Optimized in-memory Python equivalent of `rschunk.process_batch(..., mode='chars')`."""
    has_digit = _HAS_DIGIT
    replace_bounded = _replace_bounded
    re_jwt, re_api, re_email, re_ipv4, re_phone = (
        _RE_JWT,
        _RE_API_KEY,
        _RE_EMAIL,
        _RE_IPV4,
        _RE_PHONE,
    )
    step = chunk_size - overlap
    records: list[dict[str, Any]] = []
    append = records.append

    for doc_idx, raw_text in enumerate(texts):
        c_email = c_ipv4 = c_api_key = c_jwt = c_phone = 0
        current = raw_text
        if current:
            if "ey" in current or "ew" in current:
                current, c_jwt = replace_bounded(current, re_jwt, PLACEHOLDER_JWT, False)
            if (
                "sk-" in current
                or "sk_" in current
                or "gh" in current
                or "github_pat_" in current
                or "AKIA" in current
                or "ASIA" in current
            ):
                current, c_api_key = replace_bounded(current, re_api, PLACEHOLDER_API_KEY, False)
            if "@" in current:
                current, c_email = replace_bounded(current, re_email, PLACEHOLDER_EMAIL, False)
            if current.count(".") >= 3:
                current, c_ipv4 = replace_bounded(current, re_ipv4, PLACEHOLDER_IPV4, True)
            if len(current) >= 9 and has_digit(current) is not None:
                current, c_phone = replace_bounded(current, re_phone, PLACEHOLDER_PHONE, False)

        if not current.strip():
            continue

        stats = {
            "email": c_email,
            "ipv4": c_ipv4,
            "api_key": c_api_key,
            "jwt": c_jwt,
            "phone": c_phone,
            "total": c_email + c_ipv4 + c_api_key + c_jwt + c_phone,
        }

        length = len(current)
        if length <= chunk_size:
            append(
                {
                    "doc_id": doc_idx,
                    "chunk_index": 0,
                    "total_chunks": 1,
                    "text": current,
                    "redaction_stats": stats,
                }
            )
        else:
            total_chunks = (length - chunk_size + step - 1) // step + 1
            start = 0
            cidx = 0
            while start < length:
                end = start + chunk_size
                if end > length:
                    end = length
                append(
                    {
                        "doc_id": doc_idx,
                        "chunk_index": cidx,
                        "total_chunks": total_chunks,
                        "text": current[start:end],
                        "redaction_stats": stats,
                    }
                )
                cidx += 1
                if end == length:
                    break
                start += step

    return records


def _mp_worker_init() -> None:
    """No-op initializer used to force persistent worker startup before timing."""
    return None


def _mp_worker_batch(args: tuple[list[str], int, int]) -> list[dict[str, Any]]:
    texts, chunk_size, overlap = args
    return _process_batch_python_opt(texts, chunk_size, overlap)


def _mp_call_chunks(
    pool: ProcessPoolExecutor,
    texts: list[str],
    workers: int,
    chunk_size: int,
    overlap: int,
) -> list[dict[str, Any]]:
    """Distribute one caller batch across a persistent pool and reassemble `list[dict]`.

    When `len(texts) <= 1`, execute one IPC round-trip directly so we do not create
    empty tasks. For larger batches, partition evenly across up to `workers` workers,
    fix up `doc_id` offsets, and return the complete flattened `list[dict]` to the caller.
    """
    n = len(texts)
    if n == 0:
        return []
    if n == 1 or workers <= 1:
        return pool.submit(_mp_worker_batch, (texts, chunk_size, overlap)).result()

    parts = min(workers, n)
    q, r = divmod(n, parts)
    futures = []
    offsets: list[int] = []
    pos = 0
    for i in range(parts):
        sz = q + (1 if i < r else 0)
        offsets.append(pos)
        futures.append(pool.submit(_mp_worker_batch, (texts[pos : pos + sz], chunk_size, overlap)))
        pos += sz

    out: list[dict[str, Any]] = []
    for off, fut in zip(offsets, futures):
        chunk_recs = fut.result()
        if off:
            for rec in chunk_recs:
                rec["doc_id"] += off
        out.extend(chunk_recs)
    return out


# ---------------------------------------------------------------------------
# Helpers: corpus, CPU telemetry, percentiles, parity, memory polling
# ---------------------------------------------------------------------------
def load_corpus_texts(path: Path) -> list[str]:
    texts: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            texts.append(json.loads(line)["text"])
    return texts


def read_cpu_mhz() -> float | None:
    try:
        vals: list[float] = []
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("cpu MHz"):
                    vals.append(float(line.split(":", 1)[1].strip()))
        return round(sum(vals) / len(vals), 1) if vals else None
    except OSError:
        return None


def read_thermal_celsius() -> dict[str, float] | None:
    tz_root = Path("/sys/class/thermal")
    if not tz_root.exists():
        return None
    temps: dict[str, float] = {}
    for entry in sorted(tz_root.glob("thermal_zone*/temp")):
        try:
            temps[entry.parent.name] = round(int(entry.read_text().strip()) / 1000.0, 1)
        except (OSError, ValueError):
            continue
    return temps or None


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def hash_normalized_records(
    texts: list[str],
    batch_size: int,
    fn: Any,
) -> tuple[str, int, int]:
    """Verify full-corpus deterministic output hash across batches outside timing."""
    h = hashlib.sha256()
    total_chunks = 0
    total_redactions = 0
    n = len(texts)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        recs = fn(texts[start:end])
        for rec in recs:
            global_id = start + rec["doc_id"]
            if rec["chunk_index"] == 0:
                total_redactions += rec["redaction_stats"]["total"]
            line = (
                f"{global_id}\t{rec['chunk_index']}\t{rec['total_chunks']}\t"
                f"{rec['redaction_stats']['total']}\t{rec['text']}\n"
            )
            h.update(line.encode("utf-8"))
        total_chunks += len(recs)
    return h.hexdigest(), total_chunks, total_redactions


class TreeMemorySampler:
    """Background process-tree PSS/RSS sampler used strictly outside timing runs."""

    def __init__(self, pid: int, interval_s: float = 0.01) -> None:
        self.root = psutil.Process(pid)
        self.interval_s = interval_s
        self.peak_pss_mb = 0.0
        self.peak_rss_mb = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)

    def start(self) -> None:
        self._sample_once()
        self._thread.start()

    def stop(self) -> tuple[float, float]:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._sample_once()
        return round(self.peak_pss_mb, 2), round(self.peak_rss_mb, 2)

    def _sample_once(self) -> None:
        pss = 0.0
        rss = 0.0
        try:
            procs = [self.root] + self.root.children(recursive=True)
        except psutil.Error:
            return
        for proc in procs:
            try:
                mi = proc.memory_full_info()
                rss += mi.rss / (1024 * 1024)
                pss += getattr(mi, "pss", mi.rss) / (1024 * 1024)
            except (psutil.Error, AttributeError):
                try:
                    r_mb = proc.memory_info().rss / (1024 * 1024)
                    rss += r_mb
                    pss += r_mb
                except psutil.Error:
                    continue
        if pss > self.peak_pss_mb:
            self.peak_pss_mb = pss
        if rss > self.peak_rss_mb:
            self.peak_rss_mb = rss

    def _poll(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_s)


# ---------------------------------------------------------------------------
# Subprocess worker entrypoint (one fresh process per engine/configuration)
# ---------------------------------------------------------------------------
def _worker_main(args: argparse.Namespace) -> None:
    if args.engine.startswith("rschunk"):
        import rschunk

        rs_fn = rschunk.process_batch

        def call_fn(batch: list[str]) -> list[dict[str, Any]]:
            return rs_fn(batch, CHUNK_SIZE, OVERLAP, MODE)

        pool = None
        mp_startup_s = 0.0
    elif args.engine == "python_opt_1t":
        def call_fn(batch: list[str]) -> list[dict[str, Any]]:
            return _process_batch_python_opt(batch, CHUNK_SIZE, OVERLAP)

        pool = None
        mp_startup_s = 0.0
    elif args.engine == "python_opt_mp":
        t0 = time.perf_counter()
        pool = ProcessPoolExecutor(max_workers=MP_WORKERS, initializer=_mp_worker_init)
        # Force all workers alive before timing begins.
        list(pool.map(_mp_worker_batch, [(["warmup"], CHUNK_SIZE, OVERLAP)] * MP_WORKERS))
        mp_startup_s = time.perf_counter() - t0

        def call_fn(batch: list[str]) -> list[dict[str, Any]]:
            return _mp_call_chunks(pool, batch, MP_WORKERS, CHUNK_SIZE, OVERLAP)
    else:
        raise ValueError(f"Unknown engine: {args.engine}")

    try:
        texts = load_corpus_texts(Path(args.input))
        if args.doc_limit > 0:
            texts = texts[: args.doc_limit]
        if args.doc_mode == "short":
            texts = [t[:50] for t in texts]
        elif args.doc_mode == "long":
            # Deterministic 8x concatenation of real docs (~2,000 chars each).
            n = len(texts)
            texts = [" ".join(texts[(i + k) % n] for k in range(8)) for i in range(n)]

        batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
        n_docs = len(texts)

        # Pre-slice batches once per batch_size outside timing so list slicing isn't measured.
        sliced_map: dict[int, list[list[str]]] = {}
        for bs in batch_sizes:
            eff_bs = min(bs, n_docs)
            sliced_map[bs] = [texts[i : i + eff_bs] for i in range(0, n_docs, eff_bs)]

        if args.task == "parity":
            out: dict[str, Any] = {}
            for bs in batch_sizes:
                digest, chunks, reds = hash_normalized_records(texts, min(bs, n_docs), call_fn)
                out[str(bs)] = {"sha256": digest, "chunks": chunks, "redactions": reds}
            print(json.dumps({"engine": args.engine, "parity": out}))
            return

        if args.task == "memory":
            results: dict[str, Any] = {}
            for bs in batch_sizes:
                sampler = TreeMemorySampler(os.getpid(), interval_s=0.01)
                sampler.start()
                batches = sliced_map[bs]
                # Execute enough passes to observe steady-state peak allocation cleanly.
                for b in batches:
                    _ = call_fn(b)
                pss, rss = sampler.stop()
                results[str(bs)] = {"peak_pss_mb": pss, "peak_rss_mb": rss}
            print(json.dumps({"engine": args.engine, "mp_startup_seconds": round(mp_startup_s, 4), "memory": results}))
            return

        # Timing task: randomized batch-size order per round to curb ordering/thermal bias.
        rng = random.Random(args.seed)
        # Warm-up (outside measurements)
        for bs in batch_sizes:
            batches = sliced_map[bs]
            w_count = max(1, min(len(batches), 4 if bs >= 256 else 64))
            for _ in range(args.warmup):
                for b in batches[:w_count]:
                    _ = call_fn(b)

        run_totals: dict[int, list[float]] = {bs: [] for bs in batch_sizes}
        # Collect per-call latencies (ms) from one full pass per round (capped at 120k/bs).
        call_latencies_ms: dict[int, list[float]] = {bs: [] for bs in batch_sizes}
        cpu_mhz_samples: list[float] = []
        perf_ns = time.perf_counter_ns

        for r_idx in range(args.runs):
            round_order = list(batch_sizes)
            rng.shuffle(round_order)
            mhz = read_cpu_mhz()
            if mhz is not None:
                cpu_mhz_samples.append(mhz)

            for bs in round_order:
                batches = sliced_map[bs]
                # Optional cap on total IPC calls for slow python_opt_mp at tiny batch sizes
                # is explicitly recorded in `docs_timed` so throughput remains exact.
                max_calls = args.mp_tiny_max_calls if (args.engine == "python_opt_mp" and bs <= 8) else 0
                run_batches = batches[:max_calls] if (max_calls and max_calls < len(batches)) else batches
                lats: list[float] = []
                t_start = perf_ns()
                for b in run_batches:
                    c0 = perf_ns()
                    _ = call_fn(b)
                    c1 = perf_ns()
                    lats.append((c1 - c0) / 1e6)
                t_end = perf_ns()
                wall_s = (t_end - t_start) / 1e9
                docs_timed = sum(len(b) for b in run_batches)
                # Store normalized full-corpus equivalent time if capped, alongside exact docs_timed.
                run_totals[bs].append(wall_s if docs_timed == n_docs else wall_s * (n_docs / docs_timed))
                # Record latencies from up to 3 evenly spaced runs to keep JSON compact.
                if r_idx in (0, args.runs // 2, args.runs - 1):
                    call_latencies_ms[bs].extend(lats)

        summary: dict[str, Any] = {}
        for bs in batch_sizes:
            ts = sorted(run_totals[bs])
            med = statistics.median(ts)
            stdev = statistics.stdev(ts) if len(ts) > 1 else 0.0
            cv = (stdev / statistics.mean(ts) * 100.0) if len(ts) > 1 else 0.0
            lats_s = sorted(call_latencies_ms[bs])
            capped = args.engine == "python_opt_mp" and bs <= 8 and args.mp_tiny_max_calls > 0 and args.mp_tiny_max_calls < len(sliced_map[bs])
            docs_per_run = sum(len(b) for b in sliced_map[bs][: args.mp_tiny_max_calls]) if capped else n_docs
            summary[str(bs)] = {
                "batch_size": bs,
                "effective_batch_size": min(bs, n_docs),
                "total_batches": len(sliced_map[bs]),
                "final_partial_batch_docs": len(sliced_map[bs][-1]),
                "docs_actually_timed_per_run": docs_per_run,
                "extrapolated_from_subset": capped,
                "runs": len(ts),
                "timings_seconds": [round(x, 6) for x in ts],
                "median_seconds": round(med, 6),
                "min_seconds": round(ts[0], 6),
                "max_seconds": round(ts[-1], 6),
                "stdev_seconds": round(stdev, 6),
                "cv_percent": round(cv, 2),
                "docs_per_sec": round(n_docs / med, 1),
                "amortized_us_per_doc": round((med / n_docs) * 1e6, 3),
                "batch_latency_median_ms": round(percentile(lats_s, 50), 4),
                "batch_latency_p95_ms": round(percentile(lats_s, 95), 4),
                "batch_latency_p99_ms": round(percentile(lats_s, 99), 4),
            }

        print(
            json.dumps(
                {
                    "engine": args.engine,
                    "mp_startup_seconds": round(mp_startup_s, 4),
                    "cpu_mhz_samples": cpu_mhz_samples,
                    "thermal_c": read_thermal_celsius(),
                    "results": summary,
                }
            )
        )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def _run_subprocess(
    engine: str,
    task: str,
    input_path: Path,
    batch_sizes: list[int],
    runs: int,
    warmup: int,
    seed: int,
    doc_limit: int = 0,
    doc_mode: str = "standard",
    mp_tiny_max_calls: int = 0,
) -> dict[str, Any]:
    env = os.environ.copy()
    if engine == "rschunk_1t":
        env["RAYON_NUM_THREADS"] = "1"
    elif engine == "rschunk_8t":
        env["RAYON_NUM_THREADS"] = "8"
    elif engine == "rschunk_20t":
        env["RAYON_NUM_THREADS"] = "20"

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "_worker",
        "--engine",
        engine,
        "--task",
        task,
        "--input",
        str(input_path),
        "--batch-sizes",
        ",".join(str(x) for x in batch_sizes),
        "--runs",
        str(runs),
        "--warmup",
        str(warmup),
        "--seed",
        str(seed),
        "--doc-limit",
        str(doc_limit),
        "--doc-mode",
        doc_mode,
        "--mp-tiny-max-calls",
        str(mp_tiny_max_calls),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    # Last line is JSON payload.
    return json.loads(proc.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------------------
# Native Rust batch reference (`examples/bench_core.rs`)
# ---------------------------------------------------------------------------
def run_native_rust_reference(input_path: Path, runs: int = 10) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for threads in (1, 8, 20):
        env = os.environ.copy()
        env["RAYON_NUM_THREADS"] = str(threads)
        env.setdefault("CARGO_TARGET_DIR", "/tmp/rschunk_target")
        cmd = [
            "cargo",
            "run",
            "--release",
            "--quiet",
            "--example",
            "bench_core",
            "--",
            str(input_path),
            str(runs),
        ]
        try:
            proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=True)
            out[f"{threads}t"] = json.loads(proc.stdout.strip().splitlines()[-1])
        except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
            out[f"{threads}t"] = {"error": str(exc)}
    return out


# ---------------------------------------------------------------------------
# Deterministic discrete-event streaming request simulation (Section 7)
# ---------------------------------------------------------------------------
def simulate_streaming(
    main_results: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate small-request arrival streams using measured median batch latencies.

    Clearly labeled as a discrete-event simulation parameterized by real WSL2
    `process_batch` latency measurements (not a live network server experiment).
    """
    rates = [10, 100, 1000, 10000]
    strategies = [
        {"id": "immediate", "label": "Immediate (B=1)", "max_batch": 1, "max_wait_ms": 0.0},
        {"id": "fixed_32", "label": "Fixed batch (B=32)", "max_batch": 32, "max_wait_ms": None},
        {"id": "fixed_256", "label": "Fixed batch (B=256)", "max_batch": 256, "max_wait_ms": None},
        {"id": "fixed_1024", "label": "Fixed batch (B=1024)", "max_batch": 1024, "max_wait_ms": None},
        {"id": "adaptive_10ms", "label": "Adaptive (<=1024, 10 ms)", "max_batch": 1024, "max_wait_ms": 10.0},
        {"id": "adaptive_50ms", "label": "Adaptive (<=1024, 50 ms)", "max_batch": 1024, "max_wait_ms": 50.0},
    ]

    def build_latency_fn(engine_key: str) -> Any:
        rows = main_results["engines"][engine_key]["timing"]
        pts = sorted((int(k), float(v["batch_latency_median_ms"]) / 1000.0) for k, v in rows.items())
        xs = [math.log(p[0]) for p in pts]
        ys = [p[1] for p in pts]

        def lookup_s(bs: int) -> float:
            if bs <= pts[0][0]:
                return pts[0][1]
            if bs >= pts[-1][0]:
                return pts[-1][1] * (bs / pts[-1][0])
            lx = math.log(bs)
            for i in range(len(xs) - 1):
                if xs[i] <= lx <= xs[i + 1]:
                    frac = (lx - xs[i]) / (xs[i + 1] - xs[i])
                    return ys[i] + frac * (ys[i + 1] - ys[i])
            return ys[-1]

        return lookup_s

    sim_out: dict[str, Any] = {
        "note": (
            "Deterministic seeded Poisson discrete-event simulation parameterized by "
            "measured WSL2 median batch latencies (not a live network server experiment). "
            "Tracks batch accumulation time + server queueing time + batch processing time."
        ),
        "seed": seed,
        "rates_docs_per_sec": rates,
        "engines": {},
    }

    for eng_key in ("python_opt_1t", "rschunk_8t"):
        lat_fn = build_latency_fn(eng_key)
        eng_res: dict[str, Any] = {}
        for rate in rates:
            rng = random.Random(seed + rate)
            # Fixed request count large enough to flush multiple full batches while fast to simulate.
            n_reqs = 4096
            arrivals: list[float] = []
            t = 0.0
            for _ in range(n_reqs):
                t += rng.expovariate(rate)
                arrivals.append(t)

            rate_res: dict[str, Any] = {}
            for strat in strategies:
                max_b = strat["max_batch"]
                max_w_s = None if strat["max_wait_ms"] is None else strat["max_wait_ms"] / 1000.0
                idx = 0
                server_free = 0.0
                e2e_ms: list[float] = []
                accum_ms: list[float] = []
                queue_ms: list[float] = []
                proc_ms: list[float] = []
                sizes: list[int] = []

                while idx < n_reqs:
                    first_arr = arrivals[idx]
                    deadline = None if max_w_s is None else first_arr + max_w_s
                    batch_arrs: list[float] = []

                    # Trigger time is either reaching max_b or oldest request hitting deadline.
                    if max_b == 1:
                        batch_arrs.append(first_arr)
                        idx += 1
                        trigger_t = first_arr
                    elif deadline is None:
                        end = min(idx + max_b, n_reqs)
                        batch_arrs = arrivals[idx:end]
                        idx = end
                        trigger_t = batch_arrs[-1]
                    else:
                        end = idx
                        while end < n_reqs and (end - idx) < max_b and arrivals[end] <= deadline:
                            end += 1
                        batch_arrs = arrivals[idx:end]
                        idx = end
                        # If batch filled before deadline, dispatch immediately; else wait until deadline.
                        trigger_t = batch_arrs[-1] if len(batch_arrs) == max_b else deadline
                        # Also if the server is already busy past trigger_t, absorb ready arrivals up to max_b.
                        if server_free > trigger_t and len(batch_arrs) < max_b:
                            while idx < n_reqs and len(batch_arrs) < max_b and arrivals[idx] <= server_free:
                                batch_arrs.append(arrivals[idx])
                                idx += 1
                            trigger_t = max(trigger_t, batch_arrs[-1])

                    bs = len(batch_arrs)
                    start_t = max(trigger_t, server_free)
                    dur_s = lat_fn(bs)
                    done_t = start_t + dur_s
                    server_free = done_t
                    sizes.append(bs)

                    for a in batch_arrs:
                        accum_ms.append((trigger_t - a) * 1000.0)
                        queue_ms.append((start_t - trigger_t) * 1000.0)
                        proc_ms.append(dur_s * 1000.0)
                        e2e_ms.append((done_t - a) * 1000.0)

                e2e_ms.sort()
                accum_ms.sort()
                queue_ms.sort()
                proc_ms.sort()
                total_span_s = max(server_free - arrivals[0], 1e-9)
                rate_res[strat["id"]] = {
                    "label": strat["label"],
                    "requests": n_reqs,
                    "batches": len(sizes),
                    "avg_batch_size": round(sum(sizes) / len(sizes), 1),
                    "effective_throughput_docs_per_sec": round(n_reqs / total_span_s, 1),
                    "overloaded": (server_free - arrivals[-1]) > max(2.0, n_reqs / rate * 0.25),
                    "e2e_median_ms": round(percentile(e2e_ms, 50), 3),
                    "e2e_p95_ms": round(percentile(e2e_ms, 95), 3),
                    "e2e_p99_ms": round(percentile(e2e_ms, 99), 3),
                    "accum_median_ms": round(percentile(accum_ms, 50), 3),
                    "queue_median_ms": round(percentile(queue_ms, 50), 3),
                    "proc_median_ms": round(percentile(proc_ms, 50), 3),
                }
            eng_res[str(rate)] = rate_res
        sim_out["engines"][eng_key] = eng_res

    return sim_out


# ---------------------------------------------------------------------------
# Break-even analysis
# ---------------------------------------------------------------------------
def compute_break_even(engines_data: dict[str, Any], batch_sizes: list[int]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for rs_eng in ("rschunk_1t", "rschunk_8t", "rschunk_20t"):
        if rs_eng not in engines_data:
            continue
        rs_timing = engines_data[rs_eng]["timing"]
        entry: dict[str, Any] = {}
        # Peak throughput batch size
        best_bs = max(batch_sizes, key=lambda b: rs_timing[str(b)]["docs_per_sec"])
        best_dps = rs_timing[str(best_bs)]["docs_per_sec"]
        marginal_95_bs = next(
            b for b in batch_sizes if rs_timing[str(b)]["docs_per_sec"] >= 0.95 * best_dps
        )
        entry["peak_throughput_batch_size"] = best_bs
        entry["peak_docs_per_sec"] = best_dps
        entry["batch_size_reaching_95pct_peak"] = marginal_95_bs

        for py_eng in ("python_opt_1t", "python_opt_mp"):
            if py_eng not in engines_data:
                continue
            py_timing = engines_data[py_eng]["timing"]
            curve: dict[str, float] = {}
            always_wins_from: int | None = None
            for i, bs in enumerate(batch_sizes):
                sp = py_timing[str(bs)]["median_seconds"] / rs_timing[str(bs)]["median_seconds"]
                curve[str(bs)] = round(sp, 3)
            for i, bs in enumerate(batch_sizes):
                if all(curve[str(b)] > 1.0 for b in batch_sizes[i:]):
                    always_wins_from = bs
                    break
            # Check strict non-overlap against min/max range as robustness indicator
            strict_from: int | None = None
            for i, bs in enumerate(batch_sizes):
                if all(
                    rs_timing[str(b)]["max_seconds"] < py_timing[str(b)]["min_seconds"]
                    for b in batch_sizes[i:]
                ):
                    strict_from = bs
                    break
            entry[f"vs_{py_eng}"] = {
                "speedup_by_batch_size": curve,
                "first_consistent_median_win_bs": always_wins_from,
                "first_non_overlapping_range_win_bs": strict_from,
                "wins_at_bs_1": curve[str(batch_sizes[0])] > 1.0,
            }
        out[rs_eng] = entry
    return out


# ---------------------------------------------------------------------------
# Full benchmark orchestration
# ---------------------------------------------------------------------------
def run_study(args: argparse.Namespace) -> None:
    input_path = Path(args.input).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Corpus not found: {input_path}")

    import rschunk

    texts = load_corpus_texts(input_path)
    total_chars = sum(len(t) for t in texts)
    avg_chars = total_chars / len(texts)
    lengths = sorted(len(t) for t in texts)

    print(f"Loaded {len(texts):,} docs (avg {avg_chars:.1f} chars, median {lengths[len(lengths)//2]}, max {lengths[-1]})")
    meta = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "rschunk_version": rschunk.__version__,
        "psutil_version": psutil.__version__,
        "cpu_model": _cpu_model(),
        "logical_cores": os.cpu_count(),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "thermal_sensors_available": read_thermal_celsius() is not None,
        "corpus_docs": len(texts),
        "corpus_total_chars": total_chars,
        "corpus_avg_chars": round(avg_chars, 1),
        "corpus_median_chars": lengths[len(lengths) // 2],
        "corpus_p95_chars": lengths[int(len(lengths) * 0.95)],
        "chunk_size": CHUNK_SIZE,
        "overlap": OVERLAP,
        "mode": MODE,
        "mp_workers": MP_WORKERS,
        "batch_sizes": BATCH_SIZES,
        "runs": args.runs,
        "warmup": args.warmup,
        "mp_tiny_max_calls_bs_le_8": args.mp_tiny_max_calls,
    }

    # 1. Parity gate across ALL 5 engines on representative batch sizes (1, 32, 1024, 4096) + partial
    print("Running full-corpus SHA-256 parity gate...")
    parity_sizes = [1, 32, 1024, 4096]
    parity_data: dict[str, Any] = {}
    ref_digests: dict[str, tuple[str, int, int]] = {}
    for eng in ENGINES:
        print(f"  parity: {eng}")
        p_res = _run_subprocess(
            eng, "parity", input_path, parity_sizes, 1, 0, args.seed
        )
        parity_data[eng] = p_res["parity"]
        for bs_str, info in p_res["parity"].items():
            tup = (info["sha256"], info["chunks"], info["redactions"])
            if bs_str not in ref_digests:
                ref_digests[bs_str] = tup
            elif ref_digests[bs_str] != tup:
                raise AssertionError(f"Parity mismatch for {eng} bs={bs_str}: {tup} != {ref_digests[bs_str]}")
    # Confirm cross-batch-size parity too
    unique_hashes = {v[0] for v in ref_digests.values()}
    assert len(unique_hashes) == 1, f"Cross-batch-size hash mismatch: {ref_digests}"
    parity_sha = next(iter(unique_hashes))
    print(f"PARITY_OK sha256={parity_sha}")

    # 2. Primary timing runs (shuffled engine order, randomized batch-size order inside each worker)
    engines_out: dict[str, Any] = {}
    eng_order = list(ENGINES)
    random.Random(args.seed).shuffle(eng_order)
    print(f"Timing order: {eng_order} (batch sizes shuffled per round inside each worker)")
    for eng in eng_order:
        print(f"  timing: {eng} ({args.runs} runs, {len(BATCH_SIZES)} batch sizes)...")
        t_res = _run_subprocess(
            eng,
            "timing",
            input_path,
            BATCH_SIZES,
            args.runs,
            args.warmup,
            args.seed,
            mp_tiny_max_calls=args.mp_tiny_max_calls,
        )
        engines_out[eng] = {
            "label": ENGINE_LABELS[eng],
            "mp_startup_seconds": t_res["mp_startup_seconds"],
            "cpu_mhz_samples": t_res["cpu_mhz_samples"],
            "thermal_c": t_res["thermal_c"],
            "timing": t_res["results"],
        }
        med_1 = t_res["results"]["1"]["docs_per_sec"]
        med_1k = t_res["results"]["1024"]["docs_per_sec"]
        med_4k = t_res["results"]["4096"]["docs_per_sec"]
        print(f"    -> bs=1: {med_1:,.0f} d/s | bs=1024: {med_1k:,.0f} d/s | bs=4096: {med_4k:,.0f} d/s")

    # 3. Separate memory instrumentation (PSS/RSS) outside timing runs
    print("Running separate process-tree PSS memory measurement...")
    for eng in ENGINES:
        print(f"  memory: {eng}")
        m_bs = [b for b in BATCH_SIZES if not (eng == "python_opt_mp" and b <= 4)]
        m_res = _run_subprocess(eng, "memory", input_path, m_bs, 1, 0, args.seed)
        engines_out[eng]["memory"] = m_res["memory"]

    # 4. Document-length sensitivity probe (20,000 docs, 5 runs)
    print("Running document-length sensitivity sweep (short 50c / standard / long ~2000c)...")
    doc_len_out: dict[str, Any] = {}
    for dmode in ("short", "standard", "long"):
        d_res: dict[str, Any] = {}
        for eng in ("python_opt_1t", "rschunk_1t", "rschunk_8t", "rschunk_20t"):
            print(f"  doc_mode={dmode} engine={eng}")
            r = _run_subprocess(
                eng,
                "timing",
                input_path,
                DOC_LEN_BATCH_SIZES,
                runs=5,
                warmup=1,
                seed=args.seed,
                doc_limit=20000,
                doc_mode=dmode,
            )
            d_res[eng] = r["results"]
        doc_len_out[dmode] = d_res

    # 5. Native Rust compute-only & batch reference (outside Python/PyO3)
    print("Running native Rust reference (examples/bench_core.rs)...")
    native_ref = run_native_rust_reference(input_path, runs=10)

    # 6. Break-even analysis & streaming request simulation
    study_payload = {
        "environment": meta,
        "parity": {
            "all_engines_and_sizes_match": True,
            "verified_batch_sizes": parity_sizes,
            "reference_sha256": parity_sha,
            "chunks": next(iter(ref_digests.values()))[1],
            "redactions": next(iter(ref_digests.values()))[2],
        },
        "engines": engines_out,
        "break_even": compute_break_even(engines_out, BATCH_SIZES),
        "doc_length_sensitivity": doc_len_out,
        "native_rust_reference": native_ref,
        "streaming_simulation": simulate_streaming({"engines": engines_out}, seed=args.seed),
    }

    DEFAULT_RESULTS.write_text(json.dumps(study_payload, indent=2), encoding="utf-8")
    _write_csv(study_payload, DEFAULT_CSV)
    print(f"Saved: {DEFAULT_RESULTS}")
    print(f"Saved: {DEFAULT_CSV}")


def _write_csv(data: dict[str, Any], path: Path) -> None:
    fields = [
        "engine",
        "batch_size",
        "effective_batch_size",
        "total_batches",
        "final_partial_batch_docs",
        "extrapolated_from_subset",
        "runs",
        "median_seconds",
        "min_seconds",
        "max_seconds",
        "stdev_seconds",
        "cv_percent",
        "docs_per_sec",
        "amortized_us_per_doc",
        "batch_latency_median_ms",
        "batch_latency_p95_ms",
        "batch_latency_p99_ms",
        "peak_pss_mb",
        "peak_rss_mb",
        "speedup_vs_python_opt_1t",
        "speedup_vs_python_opt_mp",
    ]
    py1 = data["engines"]["python_opt_1t"]["timing"]
    pym = data["engines"]["python_opt_mp"]["timing"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for eng in ENGINES:
            ed = data["engines"][eng]
            for bs in BATCH_SIZES:
                k = str(bs)
                row = ed["timing"][k]
                mem = ed.get("memory", {}).get(k, {})
                w.writerow(
                    {
                        "engine": eng,
                        "batch_size": row["batch_size"],
                        "effective_batch_size": row["effective_batch_size"],
                        "total_batches": row["total_batches"],
                        "final_partial_batch_docs": row["final_partial_batch_docs"],
                        "extrapolated_from_subset": row["extrapolated_from_subset"],
                        "runs": row["runs"],
                        "median_seconds": row["median_seconds"],
                        "min_seconds": row["min_seconds"],
                        "max_seconds": row["max_seconds"],
                        "stdev_seconds": row["stdev_seconds"],
                        "cv_percent": row["cv_percent"],
                        "docs_per_sec": row["docs_per_sec"],
                        "amortized_us_per_doc": row["amortized_us_per_doc"],
                        "batch_latency_median_ms": row["batch_latency_median_ms"],
                        "batch_latency_p95_ms": row["batch_latency_p95_ms"],
                        "batch_latency_p99_ms": row["batch_latency_p99_ms"],
                        "peak_pss_mb": mem.get("peak_pss_mb", ""),
                        "peak_rss_mb": mem.get("peak_rss_mb", ""),
                        "speedup_vs_python_opt_1t": round(
                            py1[k]["median_seconds"] / row["median_seconds"], 3
                        ),
                        "speedup_vs_python_opt_mp": round(
                            pym[k]["median_seconds"] / row["median_seconds"], 3
                        ),
                    }
                )


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


# ---------------------------------------------------------------------------
# Editorial chart generation (matching rschunk visual identity)
# ---------------------------------------------------------------------------
def plot_all(results_path: Path = DEFAULT_RESULTS) -> None:
    import matplotlib as mpl
    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt
    from PIL import Image

    data = json.loads(results_path.read_text(encoding="utf-8"))
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    BG = "#FAF9F6"
    INK = "#18181B"
    BODY = "#3F3F46"
    MUTED = "#6B7280"
    RULE = "#E4E4E7"
    SPINE = "#C9C9CE"
    RUST = "#C05621"
    RUST_MID = "#DD8A60"
    RUST_LIGHT = "#E9B498"
    GRAY_DARK = "#52525B"
    GRAY_SOFT = "#9CA3AF"

    COLORS = {
        "rschunk_20t": RUST,
        "rschunk_8t": "#9A3412",
        "rschunk_1t": RUST_MID,
        "python_opt_1t": GRAY_DARK,
        "python_opt_mp": GRAY_SOFT,
    }
    STYLES = {
        "rschunk_20t": ("-", "o", 2.0, 4.4),
        "rschunk_8t": ("-", "s", 2.2, 4.6),
        "rschunk_1t": ("--", "^", 1.7, 4.2),
        "python_opt_1t": ("-", "D", 1.8, 3.8),
        "python_opt_mp": (":", "v", 1.7, 3.8),
    }

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"],
            "svg.fonttype": "none",
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "savefig.facecolor": BG,
            "text.color": INK,
            "axes.edgecolor": SPINE,
            "axes.linewidth": 0.75,
            "xtick.color": BODY,
            "ytick.color": INK,
            "axes.labelcolor": MUTED,
        }
    )

    bss = data["environment"]["batch_sizes"]
    xticks = [1, 4, 16, 32, 128, 512, 1024, 4096, 16384, 120000]
    xtick_lbls = ["1", "4", "16", "32", "128", "512", "1k", "4k", "16k", "120k"]

    def style_ax(ax: Any, grid: str = "both") -> None:
        ax.set_facecolor(BG)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(SPINE)
        ax.spines["bottom"].set_color(SPINE)
        if grid in ("x", "both"):
            ax.grid(axis="x", color=RULE, lw=0.6, zorder=0)
        if grid in ("y", "both"):
            ax.grid(axis="y", color=RULE, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=3, width=0.65, color=SPINE, labelsize=8.4)

    def hline(fig: Any, y: float, x0: float = 0.06, x1: float = 0.94, color: str = RULE, lw: float = 0.85) -> None:
        fig.lines.append(mlines.Line2D([x0, x1], [y, y], transform=fig.transFigure, color=color, linewidth=lw))

    def finish_logo_png(png_path: Path, right_x: float, center_y: float, width_frac: float) -> None:
        if not LOGO_PATH.exists():
            return
        canvas = Image.open(png_path).convert("RGBA")
        logo = Image.open(LOGO_PATH).convert("RGBA")
        tw = round(canvas.width * width_frac)
        th = round(tw * logo.height / logo.width)
        lr = logo.resize((tw, th), Image.Resampling.LANCZOS)
        canvas.alpha_composite(lr, (round(canvas.width * right_x) - tw, round(canvas.height * (1.0 - center_y)) - th // 2))
        canvas.convert("RGB").save(png_path, optimize=True)

    def finish_logo_svg(svg_path: Path, fw: float, fh: float, right_x: float, center_y: float, width_frac: float) -> None:
        if not LOGO_PATH.exists():
            return
        import base64, io, xml.etree.ElementTree as ET
        logo = Image.open(LOGO_PATH).convert("RGBA")
        sw, sh = fw * 72.0, fh * 72.0
        iw = sw * width_frac
        ih = iw * (logo.height / logo.width)
        buf = io.BytesIO()
        hw = max(256, round(iw * 3))
        logo.resize((hw, round(hw * logo.height / logo.width)), Image.Resampling.LANCZOS).save(buf, format="PNG", optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        ET.register_namespace("", "http://www.w3.org/2000/svg")
        tree = ET.parse(svg_path)
        tree.getroot().append(
            ET.Element(
                "{http://www.w3.org/2000/svg}image",
                {
                    "x": f"{sw * right_x - iw:.2f}",
                    "y": f"{sh * (1.0 - center_y) - ih / 2.0:.2f}",
                    "width": f"{iw:.2f}",
                    "height": f"{ih:.2f}",
                    "href": f"data:image/png;base64,{b64}",
                    "preserveAspectRatio": "xMidYMid meet",
                },
            )
        )
        tree.write(svg_path, encoding="utf-8", xml_declaration=True)

    # 1. Throughput vs batch size
    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=200)
    style_ax(ax)
    for eng in ENGINES:
        ls, mk, lw, ms = STYLES[eng]
        ys = [data["engines"][eng]["timing"][str(b)]["docs_per_sec"] / 1000.0 for b in bss]
        ax.plot(bss, ys, ls=ls, marker=mk, lw=lw, ms=ms, color=COLORS[eng], label=ENGINE_LABELS[eng], zorder=3)
    ax.set_xscale("log", base=2)
    ax.set_xticks([b for b in xticks if b <= max(bss)])
    ax.set_xticklabels([l for b, l in zip(xticks, xtick_lbls) if b <= max(bss)])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Documents per PyO3 / Python call (log₂ scale)", fontsize=9.5)
    ax.set_ylabel("Throughput (thousand docs / sec)", fontsize=9.5)
    ax.set_title("Throughput vs batch size — 120,000 AG News docs (in-memory, Python result)", fontsize=11.5, fontweight="bold", loc="left", pad=12)
    ax.legend(frameon=False, fontsize=8.5, loc="best")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "throughput_vs_batch.png", dpi=200, facecolor=BG)
    plt.close(fig)

    # 2. Speedup vs batch size (with 1x break-even line)
    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=200)
    style_ax(ax)
    ax.axhline(1.0, color=INK, lw=1.2, ls="--", zorder=2, label="1.0× break-even")
    for eng in ("rschunk_1t", "rschunk_8t", "rschunk_20t"):
        ls, mk, lw, ms = STYLES[eng]
        vs1 = [data["break_even"][eng]["vs_python_opt_1t"]["speedup_by_batch_size"][str(b)] for b in bss]
        ax.plot(bss, vs1, ls=ls, marker=mk, lw=lw, ms=ms, color=COLORS[eng], label=f"{ENGINE_LABELS[eng]} vs Python 1T (opt)", zorder=4)
    ax.set_xscale("log", base=2)
    ax.set_xticks([b for b in xticks if b <= max(bss)])
    ax.set_xticklabels([l for b, l in zip(xticks, xtick_lbls) if b <= max(bss)])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Documents per PyO3 call (log₂ scale)", fontsize=9.5)
    ax.set_ylabel("Speedup vs optimized Python 1T (>1× = rschunk faster)", fontsize=9.5)
    ax.set_title("Speedup vs batch size — break-even analysis against optimized Python 1T", fontsize=11.5, fontweight="bold", loc="left", pad=12)
    ax.legend(frameon=False, fontsize=8.5, loc="best")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "speedup_vs_batch.png", dpi=200, facecolor=BG)
    plt.close(fig)

    # 3. Batch call latency vs batch size (median + p99)
    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=200)
    style_ax(ax)
    for eng in ("python_opt_1t", "rschunk_1t", "rschunk_8t", "rschunk_20t"):
        ls, mk, lw, ms = STYLES[eng]
        med = [data["engines"][eng]["timing"][str(b)]["batch_latency_median_ms"] for b in bss]
        p99 = [data["engines"][eng]["timing"][str(b)]["batch_latency_p99_ms"] for b in bss]
        ax.plot(bss, med, ls=ls, marker=mk, lw=lw, ms=ms, color=COLORS[eng], label=f"{ENGINE_LABELS[eng]} (median)", zorder=3)
        ax.fill_between(bss, med, p99, color=COLORS[eng], alpha=0.09, zorder=1)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([b for b in xticks if b <= max(bss)])
    ax.set_xticklabels([l for b, l in zip(xticks, xtick_lbls) if b <= max(bss)])
    ax.set_xlabel("Documents per call (log₂ scale)", fontsize=9.5)
    ax.set_ylabel("Batch call latency in ms (log scale; band = median–p99)", fontsize=9.5)
    ax.set_title("Batch call latency vs batch size (median and p99)", fontsize=11.5, fontweight="bold", loc="left", pad=12)
    ax.legend(frameon=False, fontsize=8.3, loc="upper left")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "latency_vs_batch.png", dpi=200, facecolor=BG)
    plt.close(fig)

    # 4. Streaming request simulation latency vs arrival rate
    sim = data["streaming_simulation"]
    rates = sim["rates_docs_per_sec"]
    strat_show = [
        ("immediate", "Immediate (B=1)", GRAY_DARK, "-", "o"),
        ("fixed_32", "Fixed (B=32)", GRAY_SOFT, "--", "s"),
        ("fixed_1024", "Fixed (B=1024)", "#CBD5E1", ":", "^"),
        ("adaptive_10ms", "Adaptive (≤1024, 10 ms)", RUST, "-", "D"),
        ("adaptive_50ms", "Adaptive (≤1024, 50 ms)", RUST_MID, "--", "v"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0), dpi=200, sharey=True)
    for ax_s, eng_k, title_s in zip(axes, ("python_opt_1t", "rschunk_8t"), ("Python 1T (opt)", "rschunk (8T)")):
        style_ax(ax_s)
        for sid, slbl, col, ls, mk in strat_show:
            ys = [sim["engines"][eng_k][str(rt)][sid]["e2e_p95_ms"] for rt in rates]
            ax_s.plot(rates, ys, ls=ls, marker=mk, lw=1.9, ms=4.5, color=col, label=slbl, zorder=3)
        ax_s.set_xscale("log")
        ax_s.set_yscale("log")
        ax_s.set_xticks(rates)
        ax_s.set_xticklabels([f"{r:,}" for r in rates])
        ax_s.set_xlabel("Arrival rate (docs / sec, Poisson sim)", fontsize=9.0)
        ax_s.set_title(title_s, fontsize=10.5, fontweight="bold", loc="left", pad=8)
    axes[0].set_ylabel("Simulated end-to-end p95 latency (ms, log)", fontsize=9.0)
    axes[1].legend(frameon=False, fontsize=7.8, loc="best")
    fig.suptitle("Streaming simulation: p95 per-document latency vs arrival rate (empirical latency model)", fontsize=11.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(CHARTS_DIR / "streaming_latency.png", dpi=200, facecolor=BG)
    plt.close(fig)

    # 5. Peak PSS vs batch size
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=200)
    style_ax(ax)
    for eng in ENGINES:
        mem = data["engines"][eng].get("memory", {})
        pts = [(b, mem[str(b)]["peak_pss_mb"]) for b in bss if str(b) in mem]
        if not pts:
            continue
        ls, mk, lw, ms = STYLES[eng]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], ls=ls, marker=mk, lw=lw, ms=ms, color=COLORS[eng], label=ENGINE_LABELS[eng], zorder=3)
    ax.set_xscale("log", base=2)
    ax.set_xticks([b for b in xticks if b <= max(bss)])
    ax.set_xticklabels([l for b, l in zip(xticks, xtick_lbls) if b <= max(bss)])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Documents per call (log₂ scale)", fontsize=9.5)
    ax.set_ylabel("Process-tree peak PSS (MB)", fontsize=9.5)
    ax.set_title("Peak memory (PSS) vs batch size — measured outside timing runs", fontsize=11.5, fontweight="bold", loc="left", pad=12)
    ax.legend(frameon=False, fontsize=8.5, loc="best")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "memory_vs_batch.png", dpi=200, facecolor=BG)
    plt.close(fig)

    # 6. LinkedIn-ready 4:5 editorial overview (2400 x 3000 px)
    fig = plt.figure(figsize=(10, 12.5), dpi=240, facecolor=BG)
    hline(fig, 0.968, 0.055, 0.945, color=INK, lw=1.7)
    hline(fig, 0.968, 0.055, 0.165, color=RUST, lw=2.8)
    fig.text(0.055, 0.938, "rschunk v0.1.1 — Batch-Size Break-Even", fontsize=21.0, fontweight="bold", color=INK, va="center")
    fig.text(0.055, 0.910, "Where does Rust + PyO3 beat Python? Fixed 120k AG News docs, timed to Python list[dict]", fontsize=9.8, color=MUTED, va="center")
    hline(fig, 0.888, 0.055, 0.945, color=RULE, lw=0.9)

    # Band 1: Throughput vs batch size
    fig.text(0.055, 0.863, "1. Throughput vs batch size", fontsize=13.0, fontweight="bold", color=INK)
    fig.text(0.055, 0.843, "End-to-end Python call (input -> PyO3 -> Rust -> Python list[dict]); median of 10 runs", fontsize=8.9, color=MUTED)
    ax_o1 = fig.add_axes([0.115, 0.650, 0.820, 0.175])
    style_ax(ax_o1)
    for eng in ("python_opt_mp", "python_opt_1t", "rschunk_1t", "rschunk_8t", "rschunk_20t"):
        ls, mk, lw, ms = STYLES[eng]
        ys = [data["engines"][eng]["timing"][str(b)]["docs_per_sec"] / 1000.0 for b in bss]
        ax_o1.plot(bss, ys, ls=ls, marker=mk, lw=lw, ms=ms, color=COLORS[eng], label=ENGINE_LABELS[eng], zorder=3)
    ax_o1.set_xscale("log", base=2)
    ax_o1.set_xticks([1, 4, 16, 32, 128, 512, 1024, 4096, 16384, 120000])
    ax_o1.set_xticklabels(["1", "4", "16", "32", "128", "512", "1k", "4k", "16k", "120k"], fontsize=8.6)
    ax_o1.set_ylim(bottom=0)
    ax_o1.set_ylabel("k docs / sec", fontsize=9.2)
    ax_o1.set_xlabel("Documents per call (log₂ scale)", fontsize=8.9)
    ax_o1.legend(frameon=False, fontsize=8.2, ncol=3, loc="upper left")

    hline(fig, 0.598, 0.055, 0.945, color=RULE, lw=0.8)

    # Band 2: Speedup vs optimized Python 1T (break-even line)
    fig.text(0.055, 0.573, "2. Speedup vs optimized Python 1T (break-even = 1.0×)", fontsize=13.0, fontweight="bold", color=INK)
    fig.text(0.055, 0.553, "Values above 1.0× mean rschunk returns the Python result faster than optimized single-thread Python", fontsize=8.9, color=MUTED)
    ax_o2 = fig.add_axes([0.115, 0.365, 0.820, 0.170])
    style_ax(ax_o2)
    ax_o2.axhline(1.0, color=INK, lw=1.2, ls="--", zorder=2)
    ax_o2.text(118000, 1.12, "1.0× break-even", fontsize=7.8, color=INK, va="bottom", ha="right")
    for eng in ("rschunk_1t", "rschunk_8t", "rschunk_20t"):
        ls, mk, lw, ms = STYLES[eng]
        vs1 = [data["break_even"][eng]["vs_python_opt_1t"]["speedup_by_batch_size"][str(b)] for b in bss]
        ax_o2.plot(bss, vs1, ls=ls, marker=mk, lw=lw, ms=ms, color=COLORS[eng], label=ENGINE_LABELS[eng], zorder=4)
    ax_o2.set_xscale("log", base=2)
    ax_o2.set_xticks([1, 4, 16, 32, 128, 512, 1024, 4096, 16384, 120000])
    ax_o2.set_xticklabels(["1", "4", "16", "32", "128", "512", "1k", "4k", "16k", "120k"], fontsize=8.6)
    ax_o2.set_ylim(bottom=0)
    ax_o2.set_ylabel("Speedup (×)", fontsize=9.2)
    ax_o2.set_xlabel("Documents per call (log₂ scale)", fontsize=8.9)
    ax_o2.legend(frameon=False, fontsize=8.4, ncol=3, loc="upper left")

    hline(fig, 0.312, 0.055, 0.945, color=RULE, lw=0.8)

    # Band 3: Streaming sim (left) + Selected headline ratios (right, plain table)
    fig.text(0.055, 0.287, "3. Simulated streaming p95 latency (rschunk 8T)", fontsize=11.8, fontweight="bold", color=INK)
    fig.text(0.055, 0.269, "Seeded Poisson arrivals; empirical WSL2 latencies", fontsize=8.4, color=MUTED)
    ax_o3 = fig.add_axes([0.115, 0.145, 0.395, 0.110])
    style_ax(ax_o3)
    for sid, slbl, col, ls, mk in [
        ("immediate", "Immediate (B=1)", GRAY_DARK, "-", "o"),
        ("fixed_1024", "Fixed (B=1024)", GRAY_SOFT, ":", "^"),
        ("adaptive_10ms", "Adaptive (10 ms)", RUST, "-", "D"),
    ]:
        ys = [sim["engines"]["rschunk_8t"][str(rt)][sid]["e2e_p95_ms"] for rt in rates]
        ax_o3.plot(rates, ys, ls=ls, marker=mk, lw=1.8, ms=4.0, color=col, label=slbl, zorder=3)
    ax_o3.set_xscale("log")
    ax_o3.set_yscale("log")
    ax_o3.set_xticks(rates)
    ax_o3.set_xticklabels(["10", "100", "1k", "10k"], fontsize=8.2)
    ax_o3.set_xlabel("Arrival rate (docs/s)", fontsize=8.5)
    ax_o3.set_ylabel("p95 ms (log)", fontsize=8.5)
    ax_o3.legend(
        frameon=False,
        fontsize=7.3,
        loc="center left",
        bbox_to_anchor=(0.01, 0.29),
        ncol=1,
    )

    # Right side: concise plain-text key batch sizes table
    fig.text(0.548, 0.287, "4. Key batch sizes (rschunk 8T vs Py 1T)", fontsize=11.8, fontweight="bold", color=INK)
    fig.text(0.548, 0.269, "Complete Python result; SHA-256 identical", fontsize=8.4, color=MUTED)
    hline(fig, 0.253, 0.548, 0.945, color=INK, lw=0.8)
    for x, hdr in [(0.548, "Batch"), (0.625, "Py 1T"), (0.715, "rschunk 8T"), (0.838, "Speedup")]:
        fig.text(x, 0.241, hdr, fontsize=8.1, fontweight="bold", color=INK, va="center")
    hline(fig, 0.230, 0.548, 0.945, color=SPINE, lw=0.7)
    for idx_r, kb in enumerate((1, 32, 256, 1024, 4096, 120000)):
        yy = 0.214 - idx_r * 0.0145
        p_dps = data["engines"]["python_opt_1t"]["timing"][str(kb)]["docs_per_sec"] / 1000.0
        r_dps = data["engines"]["rschunk_8t"]["timing"][str(kb)]["docs_per_sec"] / 1000.0
        sp = data["break_even"]["rschunk_8t"]["vs_python_opt_1t"]["speedup_by_batch_size"][str(kb)]
        b_lbl = "120k" if kb == 120000 else f"{kb:,}"
        fig.text(0.548, yy, b_lbl, fontsize=8.0, color=INK, va="center")
        fig.text(0.625, yy, f"{p_dps:.0f}k d/s", fontsize=8.0, color=BODY, va="center")
        fig.text(0.715, yy, f"{r_dps:.0f}k d/s", fontsize=8.0, fontweight="bold", color=INK, va="center")
        fig.text(0.838, yy, f"{sp:.2f}×", fontsize=8.0, fontweight="bold", color=RUST if sp > 1.0 else MUTED, va="center")
    hline(fig, 0.130, 0.548, 0.945, color=INK, lw=0.7)

    # Footer
    hline(fig, 0.100, 0.055, 0.945, color=INK, lw=0.85)
    env = data["environment"]
    fig.text(
        0.055, 0.078,
        f"Intel i7-13700H ({env['logical_cores']}T) · {env['total_ram_gb']:.1f} GiB WSL2  |  "
        f"rschunk v{env['rschunk_version']} · Python {env['python_version']} · chunk_size={env['chunk_size']}, overlap={env['overlap']}",
        fontsize=8.2, color=BODY, va="center",
    )
    fig.text(
        0.055, 0.055,
        f"Fixed corpus: {env['corpus_docs']:,} AG News docs (avg {env['corpus_avg_chars']:.0f} chars, 15.16% synthetic PII)  ·  "
        "In-memory list[str] -> list[dict], zero I/O or JSON parsing",
        fontsize=8.2, color=BODY, va="center",
    )
    fig.text(
        0.055, 0.032,
        "Streaming chart is a discrete-event simulation (not live HTTP)  |  pip install rschunk  ·  github.com/awanmh/rschunk",
        fontsize=8.2, color=MUTED, va="center",
    )

    out_png = BENCH_DIR / "batch_scaling_overview.png"
    out_svg = BENCH_DIR / "batch_scaling_overview.svg"
    fig.savefig(out_png, dpi=240, facecolor=BG)
    fig.savefig(out_svg, facecolor=BG)
    plt.close(fig)
    finish_logo_png(out_png, right_x=0.945, center_y=0.927, width_frac=0.082)
    finish_logo_svg(out_svg, 10.0, 12.5, right_x=0.945, center_y=0.927, width_frac=0.082)
    print(f"Charts written to {CHARTS_DIR}, {out_png.name}, and {out_svg.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="rschunk batch-size break-even study")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run the full study and write JSON/CSV")
    p_run.add_argument("--input", default=str(REPO_ROOT / "data" / "real_corpus.jsonl"))
    p_run.add_argument("--runs", type=int, default=10)
    p_run.add_argument("--warmup", type=int, default=2)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument(
        "--mp-tiny-max-calls",
        type=int,
        default=0,
        help="Optional cap on calls per run for python_opt_mp at bs<=8 (0 = full 120k corpus).",
    )

    p_plot = sub.add_parser("plot", help="Regenerate charts from batch_scaling_results.json")
    p_plot.add_argument("--results", default=str(DEFAULT_RESULTS))

    p_w = sub.add_parser("_worker", help=argparse.SUPPRESS)
    p_w.add_argument("--engine", required=True)
    p_w.add_argument("--task", required=True, choices=["timing", "parity", "memory"])
    p_w.add_argument("--input", required=True)
    p_w.add_argument("--batch-sizes", required=True)
    p_w.add_argument("--runs", type=int, default=10)
    p_w.add_argument("--warmup", type=int, default=2)
    p_w.add_argument("--seed", type=int, default=42)
    p_w.add_argument("--doc-limit", type=int, default=0)
    p_w.add_argument("--doc-mode", default="standard", choices=["standard", "short", "long"])
    p_w.add_argument("--mp-tiny-max-calls", type=int, default=0)

    args = parser.parse_args()
    if args.cmd == "run":
        run_study(args)
    elif args.cmd == "plot":
        plot_all(Path(args.results))
    elif args.cmd == "_worker":
        _worker_main(args)


if __name__ == "__main__":
    main()
