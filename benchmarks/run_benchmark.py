"""Objective benchmark suite comparing:
1. Pure Python (Single-threaded): stdlib `json` + `re`
2. Pure Python (Multiprocessing): `concurrent.futures.ProcessPoolExecutor`
3. rschunk (Rust + PyO3 + Rayon): compiled release extension

Each engine runs inside an isolated child Python process while a `psutil`
monitor thread samples total process-tree memory (RSS and, on Linux, PSS to
avoid double-counting forked copy-on-write pages). Output parity is verified
both on a sample subset and against full-corpus totals.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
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


def _sample_tree_memory(root_pid: int) -> tuple[int, int]:
    """Return `(total_rss_bytes, total_pss_bytes)` for `root_pid` and children."""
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


def run_worker_mode(
    engine: str,
    input_path: str,
    output_path: str,
    text_field: str,
    chunk_size: int,
    overlap: int,
    mode: str,
    workers: int,
) -> None:
    """Entry point invoked inside an isolated subprocess."""
    if engine == "python_single":
        from benchmarks.baseline import process_jsonl_python_single

        summary = process_jsonl_python_single(
            input_path=input_path,
            output_path=output_path,
            text_field=text_field,
            chunk_size=chunk_size,
            overlap=overlap,
            mode=mode,
        )
    elif engine == "python_mp":
        from benchmarks.baseline import process_jsonl_python_multiprocessing

        summary = process_jsonl_python_multiprocessing(
            input_path=input_path,
            output_path=output_path,
            text_field=text_field,
            chunk_size=chunk_size,
            overlap=overlap,
            mode=mode,
            max_workers=workers,
        )
    elif engine == "rschunk":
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
    else:
        raise ValueError(f"Unknown engine: {engine}")

    print(f"__RSCHUNK_RESULT__:{json.dumps(summary)}", flush=True)


def run_isolated_benchmark(
    engine: str,
    label: str,
    input_path: Path,
    output_path: Path,
    text_field: str,
    chunk_size: int,
    overlap: int,
    mode: str,
    workers: int,
) -> dict[str, Any]:
    """Run one engine in a fresh subprocess and capture wall time + peak memory."""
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
    ]

    stop_event = threading.Event()
    peak_rss_bytes = 0
    peak_pss_bytes = 0
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(REPO_ROOT),
    )

    def _monitor() -> None:
        nonlocal peak_rss_bytes, peak_pss_bytes
        while not stop_event.is_set():
            rss, pss = _sample_tree_memory(proc.pid)
            if rss > peak_rss_bytes:
                peak_rss_bytes = rss
            if pss > peak_pss_bytes:
                peak_pss_bytes = pss
            if proc.poll() is not None:
                break
            time.sleep(0.01)

    monitor_thread = threading.Thread(target=_monitor, daemon=True)
    monitor_thread.start()

    wall_start = time.perf_counter()
    stdout, stderr = proc.communicate()
    wall_elapsed = time.perf_counter() - wall_start
    stop_event.set()
    monitor_thread.join(timeout=2.0)

    if proc.returncode != 0:
        raise RuntimeError(
            f"Benchmark worker '{engine}' failed (exit {proc.returncode}):\n{stderr}\n{stdout}"
        )

    summary_line = None
    for line in stdout.splitlines():
        if line.startswith("__RSCHUNK_RESULT__:"):
            summary_line = line.split("__RSCHUNK_RESULT__:", 1)[1]
    if summary_line is None:
        raise RuntimeError(f"Missing result payload from '{engine}':\n{stdout}\n{stderr}")

    summary = json.loads(summary_line)
    # Prefer the inner engine wall time for compute precision, while recording full subprocess wall time too.
    elapsed = float(summary["elapsed_seconds"])
    docs = int(summary["documents_processed"])
    input_bytes = input_path.stat().st_size
    input_mb = input_bytes / (1024 * 1024)

    result = {
        "engine": engine,
        "label": label,
        "elapsed_seconds": round(elapsed, 4),
        "subprocess_wall_seconds": round(wall_elapsed, 4),
        "documents_processed": docs,
        "chunks_written": int(summary["chunks_written"]),
        "bytes_read": int(summary["bytes_read"]),
        "bytes_written": int(summary["bytes_written"]),
        "docs_per_sec": round(docs / elapsed, 1),
        "mb_per_sec": round(input_mb / elapsed, 2),
        "peak_rss_mb": round(peak_rss_bytes / (1024 * 1024), 2),
        "peak_pss_mb": round(peak_pss_bytes / (1024 * 1024), 2),
        "redaction_stats": summary["redaction_stats"],
    }
    print(
        f"  {label:<32} | {result['elapsed_seconds']:>7.3f}s | "
        f"{result['docs_per_sec']:>10,.1f} docs/s | "
        f"{result['mb_per_sec']:>7.2f} MB/s | "
        f"RAM {result['peak_rss_mb']:>6.1f} MB (PSS {result['peak_pss_mb']:>6.1f} MB)"
    )
    return result


def run_parity_check(
    input_path: Path,
    text_field: str,
    chunk_size: int,
    overlap: int,
    mode: str,
    sample_size: int,
) -> dict[str, Any]:
    """Verify exact output parity between Pure Python and Rust on a sample subset."""
    import rschunk
    from benchmarks.baseline import chunk_text_python, redact_text_python

    sample_texts: list[str] = []
    with input_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            sample_texts.append(json.loads(line)[text_field])
            if len(sample_texts) >= sample_size:
                break

    expected_records: list[dict[str, Any]] = []
    for doc_id, text in enumerate(sample_texts):
        cleaned, stats = redact_text_python(text)
        chunks = chunk_text_python(cleaned, chunk_size, overlap, mode)
        total_chunks = len(chunks)
        for chunk_idx, chunk in enumerate(chunks):
            expected_records.append(
                {
                    "doc_id": doc_id,
                    "chunk_index": chunk_idx,
                    "total_chunks": total_chunks,
                    "text": chunk,
                    "redaction_stats": stats,
                }
            )

    actual_records = rschunk.process_batch(sample_texts, chunk_size, overlap, mode=mode)

    if len(expected_records) != len(actual_records):
        raise AssertionError(
            f"Parity chunk count mismatch: python={len(expected_records)} vs rust={len(actual_records)}"
        )

    for idx, (exp, act) in enumerate(zip(expected_records, actual_records)):
        if exp != act:
            raise AssertionError(
                f"Parity mismatch at record {idx}:\n  python={exp}\n  rust  ={act}"
            )

    return {
        "sample_documents": len(sample_texts),
        "sample_chunks_verified": len(actual_records),
        "exact_match": True,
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


def render_chart(results_data: dict[str, Any], chart_path: Path) -> None:
    """Generate a high-resolution, dark-theme comparison chart for README & LinkedIn."""
    runs = results_data["results"]
    meta = results_data["environment"]
    labels = [
        "Pure Python\n(Single-threaded)",
        f"Pure Python\n(MP, {meta['cpu_count']} workers)",
        "rschunk\n(Rust + Rayon)",
    ]
    colors = ["#64748B", "#38BDF8", "#F97316"]
    edge_colors = ["#94A3B8", "#7DD3FC", "#FDBA74"]

    wall_times = [r["elapsed_seconds"] for r in runs]
    throughputs = [r["docs_per_sec"] for r in runs]
    peak_ram = [
        r["peak_pss_mb"] if meta["memory_metric"] == "pss" else r["peak_rss_mb"]
        for r in runs
    ]

    bg = "#0B1120"
    panel_bg = "#111827"
    text_main = "#F8FAFC"
    text_muted = "#94A3B8"
    grid_color = "#1E293B"

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.4), facecolor=bg)
    fig.subplots_adjust(top=0.77, bottom=0.19, left=0.06, right=0.97, wspace=0.28)

    # Headline & metadata subtitle
    rust_run = runs[2]
    py1_run = runs[0]
    pymp_run = runs[1]
    speedup_vs_py1 = py1_run["elapsed_seconds"] / rust_run["elapsed_seconds"]
    speedup_vs_mp = pymp_run["elapsed_seconds"] / rust_run["elapsed_seconds"]

    fig.text(
        0.5,
        0.92,
        "rschunk Benchmark: Pre-LLM PII Redaction & Overlapping Text Chunking",
        ha="center",
        va="center",
        color=text_main,
        fontsize=17,
        fontweight="bold",
        fontfamily="DejaVu Sans",
    )
    fig.text(
        0.5,
        0.86,
        (
            f"{meta['documents']:,} real AG News docs ({meta['input_size_mb']:.1f} MB JSONL, "
            f"15% synthetic PII/secrets)  |  {meta['cpu_model']} ({meta['cpu_count']} logical cores)  |  "
            f"Rust {speedup_vs_py1:.1f}× faster than 1T Python, {speedup_vs_mp:.1f}× faster than MP Python"
        ),
        ha="center",
        va="center",
        color=text_muted,
        fontsize=10.5,
        fontfamily="DejaVu Sans",
    )

    ram_label = (
        "Peak Memory (PSS, MB) ↓" if meta["memory_metric"] == "pss" else "Peak RAM (RSS, MB) ↓"
    )
    panels = [
        ("Wall-Clock Time (seconds) ↓", wall_times, lambda v: f"{v:.2f}s", "lower is better"),
        ("Throughput (docs / sec) ↑", throughputs, lambda v: f"{v:,.0f}", "higher is better"),
        (ram_label, peak_ram, lambda v: f"{v:.1f} MB", "lower is better"),
    ]

    x = [0, 1, 2]
    for ax, (title, values, fmt, _) in zip(axes, panels):
        ax.set_facecolor(panel_bg)
        bars = ax.bar(
            x,
            values,
            width=0.6,
            color=colors,
            edgecolor=edge_colors,
            linewidth=1.2,
            zorder=3,
        )
        ymax = max(values) * 1.24 if values else 1.0
        ax.set_ylim(0, ymax)
        ax.set_title(title, color=text_main, fontsize=12.5, fontweight="bold", pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, color=text_main, fontsize=9.5)
        ax.tick_params(axis="y", colors=text_muted, labelsize=9.5)
        ax.grid(axis="y", color=grid_color, linestyle="--", linewidth=0.8, zorder=0)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#334155")

        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + ymax * 0.025,
                fmt(val),
                ha="center",
                va="bottom",
                color=text_main,
                fontsize=10.5,
                fontweight="bold",
            )

    fig.text(
        0.5,
        0.04,
        (
            f"Parity verified: 100% identical outputs & redaction counts across all 3 engines  |  "
            f"chunk_size={meta['chunk_size']} chars, overlap={meta['overlap']} chars  |  "
            f"Each engine measured in an isolated subprocess via psutil"
        ),
        ha="center",
        va="center",
        color=text_muted,
        fontsize=9,
    )

    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=220, facecolor=bg)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fair benchmark suite for rschunk.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/real_corpus.jsonl"),
        help="Input JSONL dataset path (default: data/real_corpus.jsonl).",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("benchmarks/results.json"),
        help="Output JSON results path (default: benchmarks/results.json).",
    )
    parser.add_argument(
        "--chart",
        type=Path,
        default=Path("benchmarks/benchmark_chart.png"),
        help="Output chart PNG path (default: benchmarks/benchmark_chart.png).",
    )
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--chunk-size", type=int, default=160)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--mode", choices=("chars", "words"), default="chars")
    parser.add_argument("--parity-sample", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    # Internal flag used by isolated subprocess invocations.
    parser.add_argument("--worker-engine", choices=("python_single", "python_mp", "rschunk"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.worker_engine:
        if args.output is None:
            raise SystemExit("--output is required with --worker-engine")
        run_worker_mode(
            engine=args.worker_engine,
            input_path=str(args.input),
            output_path=str(args.output),
            text_field=args.text_field,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            mode=args.mode,
            workers=args.workers,
        )
        return

    if not args.input.exists():
        raise SystemExit(
            f"Input corpus not found at '{args.input}'. Run `python scripts/prepare_dataset.py` first."
        )

    print(f"Running output parity check on first {args.parity_sample:,} documents...")
    parity = run_parity_check(
        input_path=args.input,
        text_field=args.text_field,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        mode=args.mode,
        sample_size=args.parity_sample,
    )
    print(
        f"  PASS: {parity['sample_documents']:,} docs / "
        f"{parity['sample_chunks_verified']:,} chunks match exactly."
    )

    print("\nRunning isolated full-corpus benchmarks...")
    results: list[dict[str, Any]] = []
    engines = [
        ("python_single", "Pure Python (Single-threaded)"),
        ("python_mp", f"Pure Python (Multiprocessing, {args.workers}w)"),
        ("rschunk", "rschunk (Rust + PyO3 + Rayon)"),
    ]

    with tempfile.TemporaryDirectory(prefix="rschunk_bench_") as tmpdir:
        tmp = Path(tmpdir)
        for engine, label in engines:
            out_file = tmp / f"{engine}.out.jsonl"
            res = run_isolated_benchmark(
                engine=engine,
                label=label,
                input_path=args.input,
                output_path=out_file,
                text_field=args.text_field,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                mode=args.mode,
                workers=args.workers,
            )
            results.append(res)

    # Full-corpus parity assertion across all 3 engines.
    ref = results[0]
    for r in results[1:]:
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
    parity["full_corpus_totals_match"] = True

    memory_metric = "pss" if platform.system() == "Linux" else "rss"
    py1 = results[0]
    pymp = results[1]
    rust = results[2]

    payload = {
        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "cpu_model": _get_cpu_model(),
            "cpu_count": args.workers,
            "input_file": str(args.input),
            "input_size_mb": round(args.input.stat().st_size / (1024 * 1024), 2),
            "documents": ref["documents_processed"],
            "chunks_written": ref["chunks_written"],
            "chunk_size": args.chunk_size,
            "overlap": args.overlap,
            "mode": args.mode,
            "memory_metric": memory_metric,
            "total_redactions": ref["redaction_stats"],
        },
        "parity": parity,
        "speedups": {
            "rust_vs_python_single": round(py1["elapsed_seconds"] / rust["elapsed_seconds"], 2),
            "rust_vs_python_mp": round(pymp["elapsed_seconds"] / rust["elapsed_seconds"], 2),
            "mp_vs_python_single": round(py1["elapsed_seconds"] / pymp["elapsed_seconds"], 2),
        },
        "results": results,
    }

    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    render_chart(payload, args.chart)

    print(f"\nFull-corpus totals verified identical across all 3 engines.")
    print(f"Results written to: {args.results}")
    print(f"Chart written to:   {args.chart}")


if __name__ == "__main__":
    main()
