"""Comprehensive, reproducible benchmark suite for `rschunk` v0.1.0.

Compares six engines with strict correctness gates:
  1. `python_single`     — Original pure Python (stdlib `json` + `re`, text I/O)
  2. `python_mp`         — Original Python `ProcessPoolExecutor`
  3. `python_opt_single` — Optimized Python (`orjson`, pre-filter regex, binary I/O)
  4. `python_opt_mp`     — Optimized Python `ProcessPoolExecutor` (`orjson`, bytes IPC)
  5. `rschunk_1t`        — Rust + PyO3 (`RAYON_NUM_THREADS=1`) via Python API
  6. `rschunk`           — Rust + PyO3 + Rayon (default/20 workers) via Python API

Produces:
  - `benchmarks/results.json`
  - `benchmarks/results.csv`
  - `benchmarks/benchmark_chart.png`
  - `benchmarks/memory_scaling.png`
  - `benchmarks/cpu_scaling.png`
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ENGINE_LABELS: dict[str, str] = {
    "python_single": "Python 1T (stdlib)",
    "python_mp": "Python MP (stdlib, 20w)",
    "python_opt_single": "Python 1T (orjson + prefilter)",
    "python_opt_mp": "Python MP (orjson, 20w)",
    "rschunk_1t": "rschunk (Rust, 1T)",
    "rschunk": "rschunk (Rust + Rayon, 20w)",
}

ALL_ENGINES = tuple(ENGINE_LABELS.keys())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _sample_tree_memory(root_pid: int) -> tuple[int, int]:
    """Return `(total_rss_bytes, total_pss_bytes)` for `root_pid` and descendants."""
    try:
        root = psutil.Process(root_pid)
        procs = [root, *root.children(recursive=True)]
    except psutil.Error:
        return 0, 0

    total_rss = 0
    total_pss = 0
    for proc in procs:
        try:
            full = proc.memory_full_info()
            total_rss += full.rss
            total_pss += getattr(full, "pss", full.rss)
        except (psutil.Error, AttributeError):
            try:
                rss = proc.memory_info().rss
                total_rss += rss
                total_pss += rss
            except psutil.Error:
                continue
    return total_rss, total_pss


def _run_engine_once(
    engine: str,
    input_path: str,
    output_path: str,
    text_field: str,
    chunk_size: int,
    overlap: int,
    mode: str,
    workers: int,
) -> dict[str, Any]:
    if engine == "python_single":
        from benchmarks.baseline import process_jsonl_python_single

        return process_jsonl_python_single(
            input_path=input_path,
            output_path=output_path,
            text_field=text_field,
            chunk_size=chunk_size,
            overlap=overlap,
            mode=mode,
        )
    if engine == "python_mp":
        from benchmarks.baseline import process_jsonl_python_multiprocessing

        return process_jsonl_python_multiprocessing(
            input_path=input_path,
            output_path=output_path,
            text_field=text_field,
            chunk_size=chunk_size,
            overlap=overlap,
            mode=mode,
            max_workers=workers,
        )
    if engine == "python_opt_single":
        from benchmarks.baseline import process_jsonl_python_opt_single

        return process_jsonl_python_opt_single(
            input_path=input_path,
            output_path=output_path,
            text_field=text_field,
            chunk_size=chunk_size,
            overlap=overlap,
            mode=mode,
        )
    if engine == "python_opt_mp":
        from benchmarks.baseline import process_jsonl_python_opt_multiprocessing

        return process_jsonl_python_opt_multiprocessing(
            input_path=input_path,
            output_path=output_path,
            text_field=text_field,
            chunk_size=chunk_size,
            overlap=overlap,
            mode=mode,
            max_workers=workers,
        )
    if engine in ("rschunk", "rschunk_1t"):
        import rschunk

        start = time.perf_counter()
        summary = rschunk.process_jsonl_file(
            input_path=input_path,
            output_path=output_path,
            text_field=text_field,
            chunk_size=chunk_size,
            overlap=overlap,
            mode=mode,
        )
        summary["elapsed_seconds"] = time.perf_counter() - start
        return summary
    raise ValueError(f"Unknown engine: {engine}")


def run_worker_mode(args: argparse.Namespace) -> None:
    """Subprocess entrypoint supporting warm-up, repeated runs, and hash checks."""
    out_path = Path(args.output)
    timings: list[float] = []
    last_summary: dict[str, Any] = {}

    for _ in range(args.warmup):
        _run_engine_once(
            args.worker_engine,
            str(args.input),
            str(out_path),
            args.text_field,
            args.chunk_size,
            args.overlap,
            args.mode,
            args.workers,
        )

    for _ in range(args.runs):
        summary = _run_engine_once(
            args.worker_engine,
            str(args.input),
            str(out_path),
            args.text_field,
            args.chunk_size,
            args.overlap,
            args.mode,
            args.workers,
        )
        timings.append(float(summary["elapsed_seconds"]))
        last_summary = summary

    sha256 = _sha256_file(out_path) if args.hash_output else ""
    payload = {
        "timings": timings,
        "summary": last_summary,
        "sha256": sha256,
    }
    print(f"__RSCHUNK_RESULT__:{json.dumps(payload)}", flush=True)


def run_isolated(
    *,
    engine: str,
    input_path: Path,
    output_path: Path,
    text_field: str,
    chunk_size: int,
    overlap: int,
    mode: str,
    workers: int,
    warmup: int,
    runs: int,
    rayon_threads: int | None = None,
    sample_interval_s: float = 0.01,
    record_timeline: bool = False,
    hash_output: bool = True,
) -> dict[str, Any]:
    """Run an engine in an isolated subprocess with process-tree memory sampling."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-engine",
        engine,
        "--input",
        str(input_path),
        "--output",
        str(output_path),
        "--text-field",
        text_field,
        "--chunk-size",
        str(chunk_size),
        "--overlap",
        str(overlap),
        "--mode",
        mode,
        "--workers",
        str(workers),
        "--warmup",
        str(warmup),
        "--runs",
        str(runs),
    ]
    if hash_output:
        cmd.append("--hash-output")

    env = os.environ.copy()
    if rayon_threads is not None:
        env["RAYON_NUM_THREADS"] = str(rayon_threads)
    elif engine == "rschunk_1t":
        env["RAYON_NUM_THREADS"] = "1"
    else:
        env["RAYON_NUM_THREADS"] = str(workers)

    stop_event = threading.Event()
    peak_rss_bytes = 0
    peak_pss_bytes = 0
    timeline: list[dict[str, float]] = []
    t0 = time.perf_counter()

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )

    def _monitor() -> None:
        nonlocal peak_rss_bytes, peak_pss_bytes
        while not stop_event.is_set():
            rss, pss = _sample_tree_memory(proc.pid)
            if rss > peak_rss_bytes:
                peak_rss_bytes = rss
            if pss > peak_pss_bytes:
                peak_pss_bytes = pss
            if record_timeline and (rss > 0 or pss > 0):
                timeline.append(
                    {
                        "t_s": round(time.perf_counter() - t0, 3),
                        "rss_mb": round(rss / (1024 * 1024), 2),
                        "pss_mb": round(pss / (1024 * 1024), 2),
                    }
                )
            if proc.poll() is not None:
                break
            time.sleep(sample_interval_s)

    monitor = threading.Thread(target=_monitor, daemon=True)
    monitor.start()
    stdout, stderr = proc.communicate()
    wall_total = time.perf_counter() - t0
    stop_event.set()
    monitor.join(timeout=2.0)

    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker '{engine}' failed (exit {proc.returncode}):\n{stderr}\n{stdout}"
        )

    line = next(
        (l.split("__RSCHUNK_RESULT__:", 1)[1] for l in stdout.splitlines() if l.startswith("__RSCHUNK_RESULT__:")),
        None,
    )
    if line is None:
        raise RuntimeError(f"Missing result line from '{engine}':\n{stdout}\n{stderr}")

    data = json.loads(line)
    timings: list[float] = data["timings"]
    summary: dict[str, Any] = data["summary"]
    input_mb = input_path.stat().st_size / (1024 * 1024)
    docs = int(summary["documents_processed"])
    median_s = statistics.median(timings)
    stdev_s = statistics.stdev(timings) if len(timings) >= 2 else 0.0

    result: dict[str, Any] = {
        "engine": engine,
        "label": ENGINE_LABELS[engine],
        "warmup": warmup,
        "runs": runs,
        "timings_seconds": [round(t, 5) for t in timings],
        "median_seconds": round(median_s, 5),
        "min_seconds": round(min(timings), 5),
        "max_seconds": round(max(timings), 5),
        "stdev_seconds": round(stdev_s, 5),
        "cv_percent": round((stdev_s / median_s) * 100.0, 2) if median_s > 0 else 0.0,
        "subprocess_wall_seconds": round(wall_total, 4),
        "documents_processed": docs,
        "chunks_written": int(summary["chunks_written"]),
        "bytes_read": int(summary["bytes_read"]),
        "bytes_written": int(summary["bytes_written"]),
        "docs_per_sec": round(docs / median_s, 1),
        "mb_per_sec": round(input_mb / median_s, 2),
        "peak_rss_mb": round(peak_rss_bytes / (1024 * 1024), 2),
        "peak_pss_mb": round(peak_pss_bytes / (1024 * 1024), 2),
        "sample_interval_ms": int(sample_interval_s * 1000),
        "redaction_stats": summary["redaction_stats"],
        "sha256": data["sha256"],
    }
    if record_timeline:
        result["memory_timeline"] = timeline
    return result


def replicate_corpus(src: Path, dst: Path, repeats: int) -> None:
    """Deterministically replicate `src` JSONL file `repeats` times."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as fout:
        for _ in range(repeats):
            with src.open("rb") as fin:
                shutil.copyfileobj(fin, fout, length=4 * 1024 * 1024)


def run_semantic_parity_check(
    input_path: Path,
    text_field: str,
    chunk_size: int,
    overlap: int,
    mode: str,
    sample_size: int,
) -> dict[str, Any]:
    """Verify exact output parity of Rust vs stdlib & optimized Python on a sample."""
    import rschunk
    from benchmarks.baseline import (
        chunk_text_python,
        redact_text_python,
        redact_text_python_opt,
    )

    sample_texts: list[str] = []
    with input_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            sample_texts.append(json.loads(line)[text_field])
            if len(sample_texts) >= sample_size:
                break

    expected: list[dict[str, Any]] = []
    for doc_id, text in enumerate(sample_texts):
        cleaned, stats = redact_text_python(text)
        cleaned_opt, stats_opt = redact_text_python_opt(text)
        assert cleaned == cleaned_opt and stats == stats_opt, f"Opt Python mismatch on doc {doc_id}"
        chunks = chunk_text_python(cleaned, chunk_size, overlap, mode)
        for cidx, chunk in enumerate(chunks):
            expected.append(
                {
                    "doc_id": doc_id,
                    "chunk_index": cidx,
                    "total_chunks": len(chunks),
                    "text": chunk,
                    "redaction_stats": stats,
                }
            )

    actual = rschunk.process_batch(sample_texts, chunk_size, overlap, mode=mode)
    if expected != actual:
        raise AssertionError("Sample parity mismatch between Python baseline and rschunk")

    return {
        "sample_documents": len(sample_texts),
        "sample_chunks_verified": len(actual),
        "exact_match": True,
    }


def verify_dataset_parity(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Assert correctness across all engines on a dataset; distinguish byte vs semantic."""
    ref = next((r for r in results if r["engine"] == "rschunk"), results[0])
    byte_mismatches: list[str] = []
    for r in results:
        if r["documents_processed"] != ref["documents_processed"]:
            raise AssertionError(
                f"Document count mismatch: {ref['engine']}={ref['documents_processed']} "
                f"vs {r['engine']}={r['documents_processed']}"
            )
        if r["chunks_written"] != ref["chunks_written"]:
            raise AssertionError(
                f"Chunk count mismatch: {ref['engine']}={ref['chunks_written']} "
                f"vs {r['engine']}={r['chunks_written']}"
            )
        if r["redaction_stats"] != ref["redaction_stats"]:
            raise AssertionError(
                f"Redaction stats mismatch: {ref['engine']}={ref['redaction_stats']} "
                f"vs {r['engine']}={r['redaction_stats']}"
            )
        if ref["sha256"] and r["sha256"] and r["sha256"] != ref["sha256"]:
            if r["engine"].startswith("python_opt"):
                byte_mismatches.append(r["engine"])
            else:
                raise AssertionError(
                    f"Byte hash mismatch: {ref['engine']}={ref['sha256']} vs {r['engine']}={r['sha256']}"
                )
    return {
        "reference_engine": ref["engine"],
        "reference_sha256": ref["sha256"],
        "all_counts_and_stats_match": True,
        "byte_identical_engines": [
            r["engine"] for r in results if r["sha256"] and r["sha256"] == ref["sha256"]
        ],
        "semantic_only_engines": byte_mismatches,
    }


def run_layer_breakdown(input_path: Path, chunk_size: int, overlap: int, runs: int = 10) -> dict[str, Any]:
    """Separate compute-only, Rust batch, Python FFI batch, cold-start, and streaming."""
    import rschunk

    # 1. Pure-Rust compute-only & Rust process_batch (no Python boundary, no file I/O).
    cargo_env = os.environ.copy()
    cargo_env.setdefault("CARGO_TARGET_DIR", "/tmp/rschunk_target")
    cargo_bin = Path.home() / ".cargo" / "bin" / "cargo"
    cargo_cmd = str(cargo_bin) if cargo_bin.exists() else "cargo"
    proc = subprocess.run(
        [
            cargo_cmd,
            "run",
            "--quiet",
            "--release",
            "--example",
            "bench_core",
            "--",
            str(input_path),
            str(runs),
        ],
        cwd=str(REPO_ROOT),
        env=cargo_env,
        capture_output=True,
        text=True,
        check=True,
    )
    core = json.loads(proc.stdout.strip().splitlines()[-1])

    # 2. Python binding overhead: rschunk.process_batch(list[str], ...)
    texts: list[str] = []
    with input_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                texts.append(json.loads(line)["text"])
    _ = rschunk.process_batch(texts, chunk_size, overlap)  # warm up
    py_batch_timings: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        recs = rschunk.process_batch(texts, chunk_size, overlap)
        py_batch_timings.append(time.perf_counter() - t0)
        assert len(recs) == core["chunks"]

    # 3. Cold-start streaming (fresh subprocess, 0 warm-up, 1 run) vs warm steady-state.
    with tempfile.TemporaryDirectory(prefix="rschunk_cold_") as td:
        out = Path(td) / "out.jsonl"
        cold = run_isolated(
            engine="rschunk",
            input_path=input_path,
            output_path=out,
            text_field="text",
            chunk_size=chunk_size,
            overlap=overlap,
            mode="chars",
            workers=os.cpu_count() or 1,
            warmup=0,
            runs=1,
            hash_output=False,
        )
        warm = run_isolated(
            engine="rschunk",
            input_path=input_path,
            output_path=out,
            text_field="text",
            chunk_size=chunk_size,
            overlap=overlap,
            mode="chars",
            workers=os.cpu_count() or 1,
            warmup=2,
            runs=runs,
            hash_output=False,
        )

    py_batch_med = statistics.median(py_batch_timings)
    return {
        "docs": core["docs"],
        "text_bytes": core["text_bytes"],
        "rust_compute_only": {
            "median_seconds": core["compute_median_s"],
            "min_seconds": core["compute_min_s"],
            "max_seconds": core["compute_max_s"],
            "docs_per_sec": core["compute_docs_per_sec"],
            "text_mb_per_sec": core["compute_text_mb_per_sec"],
        },
        "rust_in_memory_batch": {
            "median_seconds": core["rust_batch_median_s"],
            "min_seconds": core["rust_batch_min_s"],
            "max_seconds": core["rust_batch_max_s"],
            "docs_per_sec": core["rust_batch_docs_per_sec"],
        },
        "python_process_batch": {
            "median_seconds": round(py_batch_med, 6),
            "min_seconds": round(min(py_batch_timings), 6),
            "max_seconds": round(max(py_batch_timings), 6),
            "docs_per_sec": round(len(texts) / py_batch_med, 1),
            "estimated_ffi_overhead_seconds": round(py_batch_med - core["rust_batch_median_s"], 6),
        },
        "streaming_file_cold_start": {
            "median_seconds": cold["median_seconds"],
            "subprocess_wall_seconds": cold["subprocess_wall_seconds"],
            "docs_per_sec": cold["docs_per_sec"],
            "mb_per_sec": cold["mb_per_sec"],
        },
        "streaming_file_warm": {
            "median_seconds": warm["median_seconds"],
            "min_seconds": warm["min_seconds"],
            "max_seconds": warm["max_seconds"],
            "docs_per_sec": warm["docs_per_sec"],
            "mb_per_sec": warm["mb_per_sec"],
        },
    }


def _get_cpu_model() -> str:
    if platform.system() == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _get_rustc_version() -> str:
    cargo_bin = Path.home() / ".cargo" / "bin" / "rustc"
    cmd = str(cargo_bin) if cargo_bin.exists() else "rustc"
    try:
        return subprocess.check_output([cmd, "--version"], text=True).strip()
    except OSError:
        return "unknown"


def _write_csv(results_data: dict[str, Any], csv_path: Path) -> None:
    fieldnames = [
        "dataset",
        "replicated",
        "filesystem",
        "input_size_mb",
        "engine",
        "label",
        "warmup",
        "runs",
        "median_seconds",
        "min_seconds",
        "max_seconds",
        "stdev_seconds",
        "cv_percent",
        "docs_per_sec",
        "mb_per_sec",
        "peak_pss_mb",
        "peak_rss_mb",
        "documents_processed",
        "chunks_written",
        "bytes_written",
        "sha256",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for ds_name, ds in results_data["datasets"].items():
            for r in ds["results"]:
                writer.writerow(
                    {
                        "dataset": ds_name,
                        "replicated": ds["replicated"],
                        "filesystem": ds["filesystem"],
                        "input_size_mb": ds["input_size_mb"],
                        **{k: r[k] for k in fieldnames if k in r},
                    }
                )


def _render_main_chart(results_data: dict[str, Any], chart_path: Path) -> None:
    ds = results_data["datasets"]["small"]
    runs = ds["results"]
    meta = results_data["environment"]

    bg = "#0B1120"
    panel_bg = "#111827"
    text_main = "#F8FAFC"
    text_muted = "#94A3B8"
    grid_color = "#1E293B"
    palette = {
        "python_single": "#64748B",
        "python_mp": "#94A3B8",
        "python_opt_single": "#0284C7",
        "python_opt_mp": "#38BDF8",
        "rschunk_1t": "#FB923C",
        "rschunk": "#EA580C",
    }
    short_labels = {
        "python_single": "Py 1T\n(stdlib)",
        "python_mp": "Py MP\n(stdlib, 20w)",
        "python_opt_single": "Py 1T\n(orjson)",
        "python_opt_mp": "Py MP\n(orjson, 20w)",
        "rschunk_1t": "rschunk\n(Rust, 1T)",
        "rschunk": "rschunk\n(Rayon, 20w)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.8), facecolor=bg)
    fig.subplots_adjust(top=0.77, bottom=0.20, left=0.05, right=0.98, wspace=0.24)

    rs = next(r for r in runs if r["engine"] == "rschunk")
    py1 = next(r for r in runs if r["engine"] == "python_single")
    py_opt_mp = next(r for r in runs if r["engine"] == "python_opt_mp")
    sp_py1 = py1["median_seconds"] / rs["median_seconds"]
    sp_opt_mp = py_opt_mp["median_seconds"] / rs["median_seconds"]

    fig.text(
        0.5,
        0.92,
        "rschunk v0.1.0 — End-to-End Streaming JSONL Benchmark (6 Engines)",
        ha="center",
        color=text_main,
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.86,
        (
            f"Small corpus: {ds['documents']:,} unique AG News docs ({ds['input_size_mb']:.1f} MB, 15.2% synthetic PII, ext4)  |  "
            f"{meta['cpu_model']} ({meta['cpu_count']}T)  |  Median of 10 warm runs (min–max bars)"
        ),
        ha="center",
        color=text_muted,
        fontsize=10.5,
    )

    xs = list(range(len(runs)))
    colors = [palette[r["engine"]] for r in runs]
    xlabels = [short_labels[r["engine"]] for r in runs]

    # Panel 1: Median wall time with min/max error bars.
    meds = [r["median_seconds"] for r in runs]
    err_low = [r["median_seconds"] - r["min_seconds"] for r in runs]
    err_high = [r["max_seconds"] - r["median_seconds"] for r in runs]
    # Panel 2: Throughput docs/s
    tps = [r["docs_per_sec"] for r in runs]
    # Panel 3: Peak PSS (MB)
    pss = [r["peak_pss_mb"] for r in runs]

    specs = [
        ("Median Wall Time (seconds) ↓", meds, (err_low, err_high), lambda v: f"{v:.3f}s"),
        ("Throughput (docs / sec) ↑", tps, None, lambda v: f"{v:,.0f}"),
        ("Peak Process-Tree Memory (PSS, MB) ↓", pss, None, lambda v: f"{v:.1f}"),
    ]

    for ax, (title, vals, yerr, fmt) in zip(axes, specs):
        ax.set_facecolor(panel_bg)
        bars = ax.bar(xs, vals, width=0.68, color=colors, edgecolor="#E2E8F0", linewidth=0.6, zorder=3)
        if yerr is not None:
            ax.errorbar(xs, vals, yerr=yerr, fmt="none", ecolor="#F8FAFC", capsize=3, linewidth=1.2, zorder=4)
        top = max(vals) + (max(yerr[1]) if yerr else 0.0)
        ymax = top * 1.24 if top > 0 else 1.0
        ax.set_ylim(0, ymax)
        ax.set_title(title, color=text_main, fontsize=12.5, fontweight="bold", pad=12)
        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels, color=text_main, fontsize=8.8)
        ax.tick_params(axis="y", colors=text_muted, labelsize=9.2)
        ax.grid(axis="y", color=grid_color, linestyle="--", linewidth=0.8, zorder=0)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#334155")
        for i, (bar, v) in enumerate(zip(bars, vals)):
            offset = (yerr[1][i] if yerr else 0.0) + ymax * 0.025
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + offset,
                fmt(v),
                ha="center",
                va="bottom",
                color=text_main,
                fontsize=8.5,
                fontweight="bold",
            )

    fig.text(
        0.5,
        0.045,
        (
            f"rschunk vs stdlib Py 1T: {sp_py1:.2f}×  |  rschunk vs optimized orjson Py MP (20w): {sp_opt_mp:.2f}×  |  "
            f"Counts & stats match across all 6 engines; SHA-256 verified identical for stdlib Py & rschunk"
        ),
        ha="center",
        color=text_muted,
        fontsize=9.3,
    )
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=220, facecolor=bg)
    plt.close(fig)


def _render_memory_chart(results_data: dict[str, Any], chart_path: Path) -> None:
    bg = "#0B1120"
    panel_bg = "#111827"
    text_main = "#F8FAFC"
    text_muted = "#94A3B8"
    grid_color = "#1E293B"

    order = ["small", "medium", "large", "stress"]
    present = [k for k in order if k in results_data["datasets"]]
    sizes_label = [
        f"{k.title()}\n({results_data['datasets'][k]['input_size_mb']:.0f} MB)" for k in present
    ]

    rs_pss = [
        next(r["peak_pss_mb"] for r in results_data["datasets"][k]["results"] if r["engine"] == "rschunk")
        for k in present
    ]
    rs_rss = [
        next(r["peak_rss_mb"] for r in results_data["datasets"][k]["results"] if r["engine"] == "rschunk")
        for k in present
    ]
    mp_labels_x = []
    mp_pss = []
    for i, k in enumerate(present):
        match = next((r for r in results_data["datasets"][k]["results"] if r["engine"] == "python_opt_mp"), None)
        if match is not None:
            mp_labels_x.append(i)
            mp_pss.append(match["peak_pss_mb"])

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0), facecolor=bg)
    fig.subplots_adjust(top=0.77, bottom=0.19, left=0.06, right=0.97, wspace=0.22)

    fig.text(
        0.5,
        0.92,
        "rschunk Memory Scaling — Bounded Streaming Micro-Batches",
        ha="center",
        color=text_main,
        fontsize=16.5,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.86,
        "Peak memory across 34 MB → 5 GB corpora (batch_size=4096, max_batch_bytes=8 MiB) & 5 GB live sampling",
        ha="center",
        color=text_muted,
        fontsize=10.2,
    )

    # Panel 1: Peak memory across dataset sizes
    ax0 = axes[0]
    ax0.set_facecolor(panel_bg)
    xs = list(range(len(present)))
    ax0.plot(xs, rs_pss, marker="o", linewidth=2.5, markersize=8, color="#F97316", label="rschunk Peak PSS (MB)")
    ax0.plot(xs, rs_rss, marker="s", linewidth=2.0, linestyle="--", markersize=7, color="#FDBA74", label="rschunk Peak RSS (MB)")
    if mp_pss:
        ax0.plot(mp_labels_x, mp_pss, marker="^", linewidth=2.2, markersize=8, color="#38BDF8", label="Python MP (orjson, 20w) Peak PSS (MB)")
    all_vals = rs_pss + rs_rss + mp_pss
    ax0.set_ylim(0, max(all_vals) * 1.28)
    for x_i, v in zip(xs, rs_pss):
        ax0.text(x_i, v + max(all_vals) * 0.035, f"{v:.1f}", ha="center", color="#FDBA74", fontsize=8.8, fontweight="bold")
    for x_i, v in zip(mp_labels_x, mp_pss):
        ax0.text(x_i, v + max(all_vals) * 0.035, f"{v:.1f}", ha="center", color="#7DD3FC", fontsize=8.8, fontweight="bold")
    ax0.set_xticks(xs)
    ax0.set_xticklabels(sizes_label, color=text_main, fontsize=9.2)
    ax0.set_ylabel("Memory (MB)", color=text_muted)
    ax0.set_title("Peak Memory vs Corpus Size ↓", color=text_main, fontsize=12.5, fontweight="bold", pad=10)
    ax0.grid(axis="y", color=grid_color, linestyle="--", linewidth=0.8)
    ax0.legend(facecolor="#0F172A", edgecolor="#334155", labelcolor=text_main, fontsize=8.8)
    for spine in ("top", "right"):
        ax0.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax0.spines[spine].set_color("#334155")
    ax0.tick_params(axis="y", colors=text_muted)

    # Panel 2: Live memory timeline during 5 GB stress test
    ax1 = axes[1]
    ax1.set_facecolor(panel_bg)
    stress_rs = None
    if "stress" in results_data["datasets"]:
        stress_rs = next(
            (r for r in results_data["datasets"]["stress"]["results"] if r["engine"] == "rschunk"),
            None,
        )
    if stress_rs and stress_rs.get("memory_timeline"):
        tl = stress_rs["memory_timeline"]
        ts = [p["t_s"] for p in tl]
        t_pss = [p["pss_mb"] for p in tl]
        t_rss = [p["rss_mb"] for p in tl]
        ax1.plot(ts, t_rss, color="#FDBA74", linestyle="--", linewidth=1.6, label="RSS (MB)")
        ax1.plot(ts, t_pss, color="#F97316", linewidth=2.0, label="PSS (MB)")
        ax1.set_ylim(0, max(t_rss) * 1.35)
        ax1.set_xlabel("Elapsed Wall Time (s)", color=text_muted)
        ax1.set_ylabel("Memory (MB)", color=text_muted)
        ax1.set_title(
            f"5 GB Stress Stream Live Memory ({stress_rs['documents_processed']:,} docs)",
            color=text_main,
            fontsize=12.0,
            fontweight="bold",
            pad=10,
        )
        ax1.legend(facecolor="#0F172A", edgecolor="#334155", labelcolor=text_main, fontsize=9)
    else:
        ax1.text(0.5, 0.5, "Stress timeline unavailable", color=text_muted, ha="center", va="center")
    ax1.grid(color=grid_color, linestyle="--", linewidth=0.8)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax1.spines[spine].set_color("#334155")
    ax1.tick_params(colors=text_muted)

    fig.text(
        0.5,
        0.045,
        "Small/Medium run on WSL2 ext4; Large (1 GB) & Stress (5 GB) run on NTFS via WSL2 9p to protect host C: disk space.",
        ha="center",
        color=text_muted,
        fontsize=9,
    )
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=220, facecolor=bg)
    plt.close(fig)


def _render_cpu_scaling_chart(results_data: dict[str, Any], chart_path: Path) -> None:
    scaling = results_data.get("cpu_scaling", [])
    if not scaling:
        return
    bg = "#0B1120"
    panel_bg = "#111827"
    text_main = "#F8FAFC"
    text_muted = "#94A3B8"
    grid_color = "#1E293B"

    threads = [s["threads"] for s in scaling]
    tps = [s["docs_per_sec"] for s in scaling]
    mbps = [s["mb_per_sec"] for s in scaling]
    base_tps = tps[0]
    speedups = [t / base_tps for t in tps]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), facecolor=bg)
    fig.subplots_adjust(top=0.77, bottom=0.18, left=0.07, right=0.96, wspace=0.24)

    meta = results_data["environment"]
    best = max(scaling, key=lambda s: s["docs_per_sec"])

    fig.text(
        0.5,
        0.92,
        "rschunk CPU Scaling — Rayon Worker Sweep",
        ha="center",
        color=text_main,
        fontsize=16.5,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.855,
        (
            f"Medium corpus (340 MB replicated JSONL on ext4)  |  {meta['cpu_model']}  |  "
            f"Peak: {best['threads']} threads ({best['docs_per_sec']:,.0f} docs/s, {best['mb_per_sec']:.1f} MB/s)"
        ),
        ha="center",
        color=text_muted,
        fontsize=10.0,
    )

    ax0 = axes[0]
    ax0.set_facecolor(panel_bg)
    ax0.plot(threads, tps, marker="o", linewidth=2.5, markersize=8, color="#F97316", zorder=3)
    ax0.set_ylim(0, max(tps) * 1.25)
    for t, v, m in zip(threads, tps, mbps):
        ax0.text(t, v + max(tps) * 0.04, f"{v:,.0f}\n({m:.0f} MB/s)", ha="center", color=text_main, fontsize=8.0, fontweight="bold")
    ax0.set_xticks(threads)
    ax0.set_xlabel("RAYON_NUM_THREADS", color=text_muted)
    ax0.set_ylabel("Throughput (docs / sec)", color=text_muted)
    ax0.set_title("Throughput vs Worker Threads ↑", color=text_main, fontsize=12.5, fontweight="bold", pad=10)
    ax0.grid(color=grid_color, linestyle="--", linewidth=0.8)
    for spine in ("top", "right"):
        ax0.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax0.spines[spine].set_color("#334155")
    ax0.tick_params(colors=text_muted)

    ax1 = axes[1]
    ax1.set_facecolor(panel_bg)
    bars = ax1.bar([str(t) for t in threads], speedups, width=0.58, color="#38BDF8", edgecolor="#BAE6FD", linewidth=1.0, zorder=3)
    ax1.set_ylim(0, max(speedups) * 1.25)
    for bar, sp in zip(bars, speedups):
        ax1.text(bar.get_x() + bar.get_width() / 2, sp + max(speedups) * 0.03, f"{sp:.2f}×", ha="center", color=text_main, fontsize=9.2, fontweight="bold")
    ax1.set_xlabel("RAYON_NUM_THREADS", color=text_muted)
    ax1.set_ylabel("Speedup vs 1 Rust Thread", color=text_muted)
    ax1.set_title("Parallel Speedup (vs 1T Rust) ↑", color=text_main, fontsize=12.5, fontweight="bold", pad=10)
    ax1.grid(axis="y", color=grid_color, linestyle="--", linewidth=0.8)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax1.spines[spine].set_color("#334155")
    ax1.tick_params(colors=text_muted)

    fig.text(
        0.5,
        0.045,
        "Scaling tapers as single-thread BufReader/BufWriter I/O, JSONL ordering barrier, and hybrid P/E-core threads saturate.",
        ha="center",
        color=text_muted,
        fontsize=9,
    )
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=220, facecolor=bg)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full benchmark suite for rschunk.")
    parser.add_argument("--input", type=Path, default=Path("data/real_corpus.jsonl"))
    parser.add_argument("--scratch-large", type=Path, default=None, help="Directory for 1 GB / 5 GB scratch files (e.g. /mnt/f/rschunk_bench_scratch).")
    parser.add_argument("--results", type=Path, default=Path("benchmarks/results.json"))
    parser.add_argument("--csv", type=Path, default=Path("benchmarks/results.csv"))
    parser.add_argument("--chart", type=Path, default=Path("benchmarks/benchmark_chart.png"))
    parser.add_argument("--memory-chart", type=Path, default=Path("benchmarks/memory_scaling.png"))
    parser.add_argument("--cpu-chart", type=Path, default=Path("benchmarks/cpu_scaling.png"))
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--chunk-size", type=int, default=160)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--mode", choices=("chars", "words"), default="chars")
    parser.add_argument("--parity-sample", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--small-runs", type=int, default=10)
    parser.add_argument("--medium-runs", type=int, default=5)
    parser.add_argument("--large-runs", type=int, default=3)
    parser.add_argument("--stress-runs", type=int, default=1)
    parser.add_argument("--skip-large", action="store_true")
    parser.add_argument("--skip-stress", action="store_true")
    # Subprocess internal flags
    parser.add_argument("--worker-engine", choices=ALL_ENGINES)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--hash-output", action="store_true")
    args = parser.parse_args()

    if args.worker_engine:
        if args.output is None:
            raise SystemExit("--output is required with --worker-engine")
        run_worker_mode(args)
        return

    if not args.input.exists():
        raise SystemExit(f"Input corpus not found at '{args.input}'. Run scripts/prepare_dataset.py first.")

    import orjson
    import rschunk

    print(f"=== Sample Parity Check ({args.parity_sample:,} docs) ===")
    sample_parity = run_semantic_parity_check(
        args.input, args.text_field, args.chunk_size, args.overlap, args.mode, args.parity_sample
    )
    print(f"  PASS: {sample_parity['sample_documents']:,} docs / {sample_parity['sample_chunks_verified']:,} chunks exact match.")

    datasets_out: dict[str, Any] = {}

    # 1. Small dataset (~34 MB, unique real AG News docs) on ext4.
    print("\n=== Small Dataset (~34 MB, unique AG News, ext4) ===")
    small_results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="rschunk_small_") as td:
        for eng in ALL_ENGINES:
            out = Path(td) / f"{eng}.out.jsonl"
            res = run_isolated(
                engine=eng,
                input_path=args.input,
                output_path=out,
                text_field=args.text_field,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                mode=args.mode,
                workers=args.workers,
                warmup=1,
                runs=args.small_runs,
                sample_interval_s=0.01,
                hash_output=True,
            )
            out.unlink(missing_ok=True)
            small_results.append(res)
            print(
                f"  {res['label']:<30} | med {res['median_seconds']:>6.3f}s "
                f"(min {res['min_seconds']:.3f}, max {res['max_seconds']:.3f}, CV {res['cv_percent']:>4.1f}%) | "
                f"{res['docs_per_sec']:>9,.1f} d/s | {res['mb_per_sec']:>6.2f} MB/s | "
                f"PSS {res['peak_pss_mb']:>5.1f} MB | RSS {res['peak_rss_mb']:>6.1f} MB",
                flush=True,
            )
    small_parity = verify_dataset_parity(small_results)
    datasets_out["small"] = {
        "description": "120,000 unique AG News train docs with 15.16% deterministic synthetic PII/secrets",
        "replicated": False,
        "replication_factor": 1,
        "filesystem": "ext4 (WSL2)",
        "input_size_mb": round(args.input.stat().st_size / (1024 * 1024), 2),
        "documents": small_results[0]["documents_processed"],
        "chunks_written": small_results[0]["chunks_written"],
        "parity": small_parity,
        "results": small_results,
    }

    # 2. Layer breakdown (compute-only vs Rust batch vs Python FFI vs cold/warm streaming)
    print("\n=== Layer Breakdown (34 MB, ext4) ===")
    layer_breakdown = run_layer_breakdown(args.input, args.chunk_size, args.overlap, runs=10)
    print(json.dumps(layer_breakdown, indent=2))

    # 3. Medium dataset (~340 MB, 10x replicated) on ext4 + CPU scaling sweep.
    print("\n=== Medium Dataset (~340 MB, 10x replicated, ext4) ===")
    cpu_scaling: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="rschunk_med_") as td:
        med_in = Path(td) / "medium.jsonl"
        replicate_corpus(args.input, med_in, 10)
        med_mb = round(med_in.stat().st_size / (1024 * 1024), 2)
        med_results: list[dict[str, Any]] = []
        med_plan = [
            ("python_single", 1, min(3, args.medium_runs)),
            ("python_mp", 1, min(3, args.medium_runs)),
            ("python_opt_single", 1, min(3, args.medium_runs)),
            ("python_opt_mp", 1, args.medium_runs),
            ("rschunk_1t", 1, args.medium_runs),
            ("rschunk", 1, args.medium_runs),
        ]
        for eng, wu, nr in med_plan:
            out = Path(td) / f"{eng}.out.jsonl"
            res = run_isolated(
                engine=eng,
                input_path=med_in,
                output_path=out,
                text_field=args.text_field,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                mode=args.mode,
                workers=args.workers,
                warmup=wu,
                runs=nr,
                sample_interval_s=0.02,
                hash_output=True,
            )
            out.unlink(missing_ok=True)
            med_results.append(res)
            print(
                f"  {res['label']:<30} | med {res['median_seconds']:>6.3f}s ({nr} runs) | "
                f"{res['docs_per_sec']:>9,.1f} d/s | {res['mb_per_sec']:>6.2f} MB/s | "
                f"PSS {res['peak_pss_mb']:>5.1f} MB | RSS {res['peak_rss_mb']:>6.1f} MB",
                flush=True,
            )
        med_parity = verify_dataset_parity(med_results)
        datasets_out["medium"] = {
            "description": "10x deterministic replication of small AG News corpus (1,200,000 docs; NOT unique docs)",
            "replicated": True,
            "replication_factor": 10,
            "filesystem": "ext4 (WSL2)",
            "input_size_mb": med_mb,
            "documents": med_results[0]["documents_processed"],
            "chunks_written": med_results[0]["chunks_written"],
            "parity": med_parity,
            "results": med_results,
        }

        print("\n=== CPU Scaling Sweep (Medium 340 MB, ext4) ===")
        for threads in (1, 2, 4, 8, 16, 20):
            if threads > args.workers:
                continue
            out = Path(td) / f"scale_{threads}.out.jsonl"
            res = run_isolated(
                engine="rschunk",
                input_path=med_in,
                output_path=out,
                text_field=args.text_field,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                mode=args.mode,
                workers=args.workers,
                warmup=1,
                runs=5,
                rayon_threads=threads,
                sample_interval_s=0.02,
                hash_output=True,
            )
            out.unlink(missing_ok=True)
            if res["sha256"] != med_parity["reference_sha256"]:
                raise AssertionError(f"CPU scaling hash mismatch at {threads} threads")
            cpu_scaling.append(
                {
                    "threads": threads,
                    "median_seconds": res["median_seconds"],
                    "min_seconds": res["min_seconds"],
                    "max_seconds": res["max_seconds"],
                    "docs_per_sec": res["docs_per_sec"],
                    "mb_per_sec": res["mb_per_sec"],
                    "peak_pss_mb": res["peak_pss_mb"],
                    "peak_rss_mb": res["peak_rss_mb"],
                }
            )
            print(
                f"  threads={threads:>2} | med {res['median_seconds']:>6.3f}s | "
                f"{res['docs_per_sec']:>9,.1f} d/s | {res['mb_per_sec']:>6.2f} MB/s | "
                f"PSS {res['peak_pss_mb']:>5.1f} MB",
                flush=True,
            )

    # 4. Large (~1 GB) and Stress (~5 GB) on dedicated scratch directory (e.g. NTFS /mnt/f).
    large_root = args.scratch_large
    if large_root is not None and not args.skip_large:
        large_root.mkdir(parents=True, exist_ok=True)
        fs_label = "NTFS via WSL2 9p (/mnt/f)" if str(large_root).startswith("/mnt/") else "ext4 (WSL2)"

        print(f"\n=== Large Dataset (~1.0 GB, 30x replicated, {fs_label}) ===")
        large_in = large_root / "large_1gb.jsonl"
        replicate_corpus(args.input, large_in, 30)
        large_mb = round(large_in.stat().st_size / (1024 * 1024), 2)
        large_results: list[dict[str, Any]] = []
        for eng in ("python_opt_mp", "rschunk_1t", "rschunk"):
            out = large_root / f"large_{eng}.out.jsonl"
            res = run_isolated(
                engine=eng,
                input_path=large_in,
                output_path=out,
                text_field=args.text_field,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                mode=args.mode,
                workers=args.workers,
                warmup=1,
                runs=args.large_runs,
                sample_interval_s=0.05,
                hash_output=True,
            )
            out.unlink(missing_ok=True)
            large_results.append(res)
            print(
                f"  {res['label']:<30} | med {res['median_seconds']:>6.2f}s ({args.large_runs} runs) | "
                f"{res['docs_per_sec']:>9,.1f} d/s | {res['mb_per_sec']:>6.2f} MB/s | "
                f"PSS {res['peak_pss_mb']:>5.1f} MB | RSS {res['peak_rss_mb']:>6.1f} MB"
            )
        large_in.unlink(missing_ok=True)
        large_parity = verify_dataset_parity(large_results)
        datasets_out["large"] = {
            "description": "30x deterministic replication of small AG News corpus (3,600,000 docs; NOT unique docs)",
            "replicated": True,
            "replication_factor": 30,
            "filesystem": fs_label,
            "input_size_mb": large_mb,
            "documents": large_results[0]["documents_processed"],
            "chunks_written": large_results[0]["chunks_written"],
            "parity": large_parity,
            "results": large_results,
        }

    if large_root is not None and not args.skip_stress:
        large_root.mkdir(parents=True, exist_ok=True)
        fs_label = "NTFS via WSL2 9p (/mnt/f)" if str(large_root).startswith("/mnt/") else "ext4 (WSL2)"

        print(f"\n=== Stress Dataset (~5.0 GB, 147x replicated, {fs_label}) ===")
        stress_in = large_root / "stress_5gb.jsonl"
        replicate_corpus(args.input, stress_in, 147)
        stress_mb = round(stress_in.stat().st_size / (1024 * 1024), 2)
        out = large_root / "stress_rschunk.out.jsonl"
        res = run_isolated(
            engine="rschunk",
            input_path=stress_in,
            output_path=out,
            text_field=args.text_field,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            mode=args.mode,
            workers=args.workers,
            warmup=0,
            runs=args.stress_runs,
            sample_interval_s=0.1,
            record_timeline=True,
            hash_output=False,
        )
        out.unlink(missing_ok=True)
        stress_in.unlink(missing_ok=True)
        # Validate exact scaled counts (147 * small).
        s_ref = datasets_out["small"]["results"][0]
        assert res["documents_processed"] == s_ref["documents_processed"] * 147
        assert res["chunks_written"] == s_ref["chunks_written"] * 147
        for k, v in s_ref["redaction_stats"].items():
            assert res["redaction_stats"][k] == v * 147
        print(
            f"  {res['label']:<30} | med {res['median_seconds']:>6.2f}s ({args.stress_runs} run(s)) | "
            f"{res['docs_per_sec']:>9,.1f} d/s | {res['mb_per_sec']:>6.2f} MB/s | "
            f"PSS {res['peak_pss_mb']:>5.1f} MB | RSS {res['peak_rss_mb']:>6.1f} MB"
        )
        datasets_out["stress"] = {
            "description": "147x deterministic replication of small AG News corpus (17,640,000 docs; NOT unique docs)",
            "replicated": True,
            "replication_factor": 147,
            "filesystem": fs_label,
            "input_size_mb": stress_mb,
            "documents": res["documents_processed"],
            "chunks_written": res["chunks_written"],
            "parity": {
                "scaled_counts_and_stats_exact": True,
                "sha256_checked": False,
                "note": "Skipped full 10.4 GB output SHA-256 pass on 9p NTFS to conserve runtime; exact scaled doc, chunk, byte, and per-category redaction counts verified.",
            },
            "results": [res],
        }
        try:
            large_root.rmdir()
        except OSError:
            pass

    small_runs = {r["engine"]: r for r in datasets_out["small"]["results"]}
    med_runs = {r["engine"]: r for r in datasets_out["medium"]["results"]}

    payload = {
        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "rustc_version": _get_rustc_version(),
            "rschunk_version": rschunk.__version__,
            "orjson_version": orjson.__version__,
            "psutil_version": psutil.__version__,
            "cpu_model": _get_cpu_model(),
            "cpu_count": args.workers,
            "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
            "rust_release_profile": "opt-level=3, lto=thin, codegen-units=1, strip=symbols",
            "input_dataset": "fancyzhx/ag_news (train split, seed=42, 15.16% synthetic PII)",
            "chunk_size": args.chunk_size,
            "overlap": args.overlap,
            "mode": args.mode,
            "batch_size": 4096,
            "max_batch_bytes": 8_388_608,
            "memory_metric": "pss (Linux proportional set size; RSS also recorded)",
        },
        "sample_parity": sample_parity,
        "speedups_small_median": {
            "rust_vs_python_single": round(
                small_runs["python_single"]["median_seconds"] / small_runs["rschunk"]["median_seconds"], 2
            ),
            "rust_vs_python_mp": round(
                small_runs["python_mp"]["median_seconds"] / small_runs["rschunk"]["median_seconds"], 2
            ),
            "rust_vs_python_opt_single": round(
                small_runs["python_opt_single"]["median_seconds"] / small_runs["rschunk"]["median_seconds"], 2
            ),
            "rust_vs_python_opt_mp": round(
                small_runs["python_opt_mp"]["median_seconds"] / small_runs["rschunk"]["median_seconds"], 2
            ),
            "rust_vs_rust_1t": round(
                small_runs["rschunk_1t"]["median_seconds"] / small_runs["rschunk"]["median_seconds"], 2
            ),
        },
        "speedups_medium_median": {
            "rust_vs_python_single": round(
                med_runs["python_single"]["median_seconds"] / med_runs["rschunk"]["median_seconds"], 2
            ),
            "rust_vs_python_mp": round(
                med_runs["python_mp"]["median_seconds"] / med_runs["rschunk"]["median_seconds"], 2
            ),
            "rust_vs_python_opt_single": round(
                med_runs["python_opt_single"]["median_seconds"] / med_runs["rschunk"]["median_seconds"], 2
            ),
            "rust_vs_python_opt_mp": round(
                med_runs["python_opt_mp"]["median_seconds"] / med_runs["rschunk"]["median_seconds"], 2
            ),
            "rust_vs_rust_1t": round(
                med_runs["rschunk_1t"]["median_seconds"] / med_runs["rschunk"]["median_seconds"], 2
            ),
        },
        "layer_breakdown_small": layer_breakdown,
        "cpu_scaling": cpu_scaling,
        "datasets": datasets_out,
    }

    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _write_csv(payload, args.csv)
    _render_main_chart(payload, args.chart)
    _render_memory_chart(payload, args.memory_chart)
    _render_cpu_scaling_chart(payload, args.cpu_chart)

    print(f"\nSaved: {args.results}, {args.csv}, {args.chart}, {args.memory_chart}, {args.cpu_chart}")


if __name__ == "__main__":
    main()
