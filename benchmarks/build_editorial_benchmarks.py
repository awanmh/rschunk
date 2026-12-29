"""Generate editorial benchmark visualizations for rschunk.

Requires Matplotlib and NumPy (not runtime dependencies of rschunk):
    pip install matplotlib numpy

Reads versioned repository artifacts only:
  - benchmarks/results.json              (historical v0.1.0 full matrix)
  - benchmarks/results_v0_1_1_gate.json  (verified v0.1.1 regression gate)
  - benchmarks/redaction_eval.json       (v0.1.1 44-case synthetic evaluation)

Exports:
  - benchmarks/benchmark_overview.png & .svg  (4:5 portrait, 2400x3000 px, v0.1.1 only)
  - benchmarks/benchmark_full.png & .svg      (technical report, v0.1.1 + historical v0.1.0)
  - assets/social-preview.png                 (GitHub social preview, 1280x640 px)

Usage:
    python benchmarks/build_editorial_benchmarks.py
"""

from __future__ import annotations

import base64
import io
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib as mpl
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

BENCH = Path(__file__).resolve().parent
ASSETS = BENCH.parent / "assets"
LOGO_PATH = ASSETS / "logo.png"

# --- Load versioned benchmark artifacts ---
res_v010 = json.loads((BENCH / "results.json").read_text(encoding="utf-8"))
res_v011 = json.loads((BENCH / "results_v0_1_1_gate.json").read_text(encoding="utf-8"))
eval_v011 = json.loads((BENCH / "redaction_eval.json").read_text(encoding="utf-8"))

# --- Editorial Design System ---
BG = "#FAF9F6"          # warm off-white canvas
INK = "#18181B"         # primary dark charcoal
BODY = "#3F3F46"        # secondary charcoal
MUTED = "#6B7280"       # captions, units, footnotes
RULE = "#E4E4E7"        # hairline dividers and gridlines
SPINE = "#C9C9CE"       # hairline axis spines

RUST = "#C05621"        # muted Rust terracotta (rschunk 20w / v0.1.1)
RUST_LIGHT = "#DC9A77"  # secondary Rust tint (rschunk 1T)
GRAY_DARK = "#52525B"   # Python MP (orjson) / Python v0.1.1
GRAY_MID = "#71717A"    # Python 1T (orjson)
GRAY_SOFT = "#9CA3AF"   # Python MP (stdlib) / v0.1.0 historical
GRAY_PALE = "#CBD5E1"   # Python 1T (stdlib) / summed RSS

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Segoe UI",
            "Helvetica Neue",
            "Arial",
            "Liberation Sans",
            "DejaVu Sans",
        ],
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
        "axes.unicode_minus": True,
    }
)


def eng_color(eng: str) -> str:
    return {
        "rschunk": RUST,
        "rschunk_1t": RUST_LIGHT,
        "python_opt_mp": GRAY_DARK,
        "python_opt_single": GRAY_MID,
        "python_mp": GRAY_SOFT,
        "python_single": GRAY_PALE,
    }[eng]


def clean_axes(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.set_facecolor(BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    if grid_axis in ("x", "both"):
        ax.grid(axis="x", color=RULE, linestyle="-", linewidth=0.65, zorder=0)
    if grid_axis in ("y", "both"):
        ax.grid(axis="y", color=RULE, linestyle="-", linewidth=0.65, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.65, color=SPINE)


def hline(
    fig: plt.Figure,
    y: float,
    x0: float = 0.055,
    x1: float = 0.945,
    color: str = RULE,
    lw: float = 0.85,
) -> None:
    fig.lines.append(
        mlines.Line2D([x0, x1], [y, y], transform=fig.transFigure, color=color, linewidth=lw)
    )


def vline(
    fig: plt.Figure,
    x: float,
    y0: float,
    y1: float,
    color: str = RULE,
    lw: float = 0.75,
) -> None:
    fig.lines.append(
        mlines.Line2D([x, x], [y0, y1], transform=fig.transFigure, color=color, linewidth=lw)
    )


def composite_mascot_png(
    png_path: Path,
    right_x: float,
    center_y: float,
    width_frac: float,
) -> None:
    """Composite assets/logo.png onto an exported PNG using Pillow LANCZOS resampling.

    Avoids Matplotlib imshow Lanczos ringing artifacts along sharp RGBA edges.
    """
    canvas = Image.open(png_path).convert("RGBA")
    logo = Image.open(LOGO_PATH).convert("RGBA")
    target_w = round(canvas.width * width_frac)
    target_h = round(target_w * logo.height / logo.width)
    logo_r = logo.resize((target_w, target_h), Image.Resampling.LANCZOS)
    px = round(canvas.width * right_x) - target_w
    py = round(canvas.height * (1.0 - center_y)) - target_h // 2
    canvas.alpha_composite(logo_r, (px, py))
    canvas.convert("RGB").save(png_path, optimize=True)


def embed_mascot_svg(
    svg_path: Path,
    fig_w_in: float,
    fig_h_in: float,
    right_x: float,
    center_y: float,
    width_frac: float,
) -> None:
    """Embed assets/logo.png directly into an SVG as a clean lossless PNG data URI."""
    logo = Image.open(LOGO_PATH).convert("RGBA")
    svg_w = fig_w_in * 72.0
    svg_h = fig_h_in * 72.0
    img_w = svg_w * width_frac
    img_h = img_w * (logo.height / logo.width)
    x = svg_w * right_x - img_w
    y = svg_h * (1.0 - center_y) - img_h / 2.0

    # Resize to 2x target SVG pixel width for crisp Retina rendering without bloat
    buf = io.BytesIO()
    hi_w = max(256, round(img_w * 3))
    hi_h = round(hi_w * logo.height / logo.width)
    logo.resize((hi_w, hi_h), Image.Resampling.LANCZOS).save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    ET.register_namespace("", "http://www.w3.org/2000/svg")
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    tree = ET.parse(svg_path)
    root = tree.getroot()
    el = ET.Element(
        "{http://www.w3.org/2000/svg}image",
        {
            "x": f"{x:.2f}",
            "y": f"{y:.2f}",
            "width": f"{img_w:.2f}",
            "height": f"{img_h:.2f}",
            "href": f"data:image/png;base64,{b64}",
            "preserveAspectRatio": "xMidYMid meet",
        },
    )
    root.append(el)
    tree.write(svg_path, encoding="utf-8", xml_declaration=True)


# =============================================================================
# DELIVERABLE A — LINKEDIN BENCHMARK OVERVIEW (4:5 PORTRAIT, v0.1.1 ONLY)
# =============================================================================
def build_overview() -> None:
    # 10 x 12.5 in @ 240 DPI -> 2400 x 3000 px (exact 4:5 portrait)
    fig = plt.figure(figsize=(10, 12.5), dpi=240, facecolor=BG)

    small = res_v011["datasets"]["small"]
    medium = res_v011["datasets"]["medium"]
    lb0 = res_v010["layer_breakdown_small"]
    lb1 = res_v011["layer_breakdown_small"]
    verif = res_v011["verification"]

    # Sort slowest -> fastest so fastest Rust bar sits at top
    small_order = [
        "python_single",
        "python_opt_single",
        "python_mp",
        "python_opt_mp",
        "rschunk_1t",
        "rschunk",
    ]
    s1_map = {r["engine"]: r for r in small["results"]}
    m1_map = {r["engine"]: r for r in medium["results"]}
    speedup_small = small["speedup_vs_python_opt_mp"]
    pss_pct_small = small["pss_reduction_pct_vs_python_opt_mp"]
    speedup_med = medium["speedup_vs_python_opt_mp"]
    pss_pct_med = medium["pss_reduction_pct_vs_python_opt_mp"]

    # Restrained top rule
    hline(fig, 0.968, 0.055, 0.945, color=INK, lw=1.7)
    hline(fig, 0.968, 0.055, 0.165, color=RUST, lw=2.8)

    # Header + top-right Ferris mascot (~8.2% of canvas width)
    fig.text(
        0.055, 0.938,
        "rschunk v0.1.1 — Benchmark Overview",
        fontsize=21.5, fontweight="bold", color=INK, va="center",
    )
    fig.text(
        0.055, 0.910,
        "End-to-end JSONL preprocessing (parse, redact, chunk)  ·  Rust (PyO3 + Rayon) vs Python",
        fontsize=10.6, color=MUTED, va="center",
    )
    hline(fig, 0.888, 0.055, 0.945, color=RULE, lw=0.9)

    # -------------------------------------------------------------------------
    # CHART 1 (Full Width) — Processing Throughput (34.04 MB, v0.1.1)
    # -------------------------------------------------------------------------
    fig.text(0.055, 0.863, "1. Processing throughput", fontsize=13.5, fontweight="bold", color=INK)
    fig.text(
        0.055, 0.843,
        f"{small['input_size_mb']:.2f} MB, {small['documents']:,} unique AG News docs (ext4, median of {small['runs']} runs)",
        fontsize=9.4, color=MUTED,
    )

    ax1 = fig.add_axes([0.275, 0.676, 0.648, 0.150])
    clean_axes(ax1, "x")
    y1 = np.arange(len(small_order))
    vals1 = [s1_map[e]["docs_per_sec"] / 1000.0 for e in small_order]
    cols1 = [eng_color(e) for e in small_order]
    ax1.barh(y1, vals1, height=0.60, color=cols1, edgecolor="none", zorder=3)

    for i, e in enumerate(small_order):
        dps = s1_map[e]["docs_per_sec"]
        txt = f"{dps:,.0f}  ({speedup_small:.2f}× vs orjson MP)" if e == "rschunk" else f"{dps:,.0f}"
        ax1.text(
            vals1[i] + 10, i, txt, va="center", ha="left",
            fontsize=9.3, color=INK if e == "rschunk" else BODY,
            fontweight="bold" if e == "rschunk" else "normal",
        )

    ax1.set_yticks(y1)
    ax1.set_yticklabels([s1_map[e]["label"] for e in small_order], fontsize=9.6, color=INK)
    ax1.set_xlim(0, 705)
    ax1.set_xticks([0, 150, 300, 450, 600])
    ax1.set_xticklabels(["0", "150k", "300k", "450k", "600k"], fontsize=9.1)
    ax1.set_xlabel("Documents per second (higher is better)", fontsize=9.4, labelpad=6)

    hline(fig, 0.630, 0.055, 0.945, color=RULE, lw=0.8)

    # -------------------------------------------------------------------------
    # CHART 2 (Full Width) — Peak Memory Consumption (PSS, 34.04 MB, v0.1.1)
    # -------------------------------------------------------------------------
    fig.text(0.055, 0.605, "2. Peak memory consumption (PSS)", fontsize=13.5, fontweight="bold", color=INK)
    fig.text(
        0.055, 0.585,
        f"{small['input_size_mb']:.2f} MB corpus; PSS divides shared forked pages proportionally across workers",
        fontsize=9.4, color=MUTED,
    )

    ax2 = fig.add_axes([0.275, 0.418, 0.648, 0.150])
    clean_axes(ax2, "x")
    pss2 = [s1_map[e]["peak_pss_mb"] for e in small_order]
    ax2.barh(y1, pss2, height=0.60, color=cols1, edgecolor="none", zorder=3)

    for i, e in enumerate(small_order):
        pss = s1_map[e]["peak_pss_mb"]
        txt = f"{pss:.1f} MB  (−{pss_pct_small:.0f}% vs orjson MP)" if e == "rschunk" else f"{pss:.1f} MB"
        ax2.text(
            pss + 8, i, txt, va="center", ha="left",
            fontsize=9.3, color=INK if e == "rschunk" else BODY,
            fontweight="bold" if e == "rschunk" else "normal",
        )

    ax2.set_yticks(y1)
    ax2.set_yticklabels([s1_map[e]["label"] for e in small_order], fontsize=9.6, color=INK)
    ax2.set_xlim(0, 540)
    ax2.set_xticks([0, 100, 200, 300, 400, 500])
    ax2.set_xticklabels(["0", "100", "200", "300", "400", "500"], fontsize=9.1)
    ax2.set_xlabel("Peak PSS in MB (lower is better)", fontsize=9.4, labelpad=6)

    hline(fig, 0.372, 0.055, 0.945, color=RULE, lw=0.8)
    vline(fig, 0.520, 0.130, 0.356, color=RULE, lw=0.75)

    # -------------------------------------------------------------------------
    # CHART 3 (Bottom-Left) — Processing Time: 34 MB vs 340 MB
    # -------------------------------------------------------------------------
    fig.text(0.055, 0.346, "3. Processing time: 34 MB vs 340 MB", fontsize=12.6, fontweight="bold", color=INK)
    fig.text(
        0.055, 0.327,
        "Median seconds (ext4); 340 MB is 10× replicated",
        fontsize=8.7, color=MUTED,
    )

    comp_engs = ["python_opt_mp", "rschunk_1t", "rschunk"]
    comp_labels = ["orjson\nMP", "rschunk\n1T", "rschunk\n20w"]
    x3 = np.arange(3)
    s_cols = [eng_color(e) for e in comp_engs]

    ax3a = fig.add_axes([0.118, 0.168, 0.175, 0.128])
    clean_axes(ax3a, "y")
    s_times = [s1_map[e]["median_seconds"] for e in comp_engs]
    ax3a.bar(x3, s_times, width=0.58, color=s_cols, zorder=3)
    ax3a.set_title("34 MB (10 runs)", fontsize=9.0, fontweight="bold", color=BODY, pad=7)
    for i, e in enumerate(comp_engs):
        v = s_times[i]
        lbl = f"{v:.3f}s\n({speedup_small:.2f}×)" if e == "rschunk" else f"{v:.3f}s"
        ax3a.text(
            i, v + 0.025, lbl, ha="center", va="bottom", fontsize=7.9,
            fontweight="bold" if e == "rschunk" else "normal",
            color=INK if e == "rschunk" else BODY,
        )
    ax3a.set_xticks(x3)
    ax3a.set_xticklabels(comp_labels, fontsize=8.3, color=INK)
    ax3a.set_ylim(0, 0.80)
    ax3a.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax3a.set_ylabel("Seconds", fontsize=8.9)
    ax3a.tick_params(axis="y", labelsize=8.4)

    ax3b = fig.add_axes([0.326, 0.168, 0.175, 0.128])
    clean_axes(ax3b, "y")
    m_times = [m1_map[e]["median_seconds"] for e in comp_engs]
    ax3b.bar(x3, m_times, width=0.58, color=s_cols, zorder=3)
    ax3b.set_title("340 MB (3 runs)", fontsize=9.0, fontweight="bold", color=BODY, pad=7)
    for i, e in enumerate(comp_engs):
        v = m_times[i]
        lbl = f"{v:.2f}s\n({speedup_med:.2f}×)" if e == "rschunk" else f"{v:.2f}s"
        ax3b.text(
            i, v + 0.32, lbl, ha="center", va="bottom", fontsize=7.9,
            fontweight="bold" if e == "rschunk" else "normal",
            color=INK if e == "rschunk" else BODY,
        )
    ax3b.set_xticks(x3)
    ax3b.set_xticklabels(comp_labels, fontsize=8.3, color=INK)
    ax3b.set_ylim(0, 10.9)
    ax3b.set_yticks([0, 2, 4, 6, 8, 10])
    ax3b.tick_params(axis="y", labelsize=8.4)

    fig.text(
        0.278, 0.126,
        f"340 MB PSS: 144.6 vs 555.7 MB (−{pss_pct_med:.0f}%)",
        fontsize=8.3, color=MUTED, ha="center",
    )

    # -------------------------------------------------------------------------
    # CHART 4 (Bottom-Right) — Python Batch API: v0.1.0 to v0.1.1
    # -------------------------------------------------------------------------
    fig.text(0.542, 0.346, "4. Python batch API: v0.1.0 → v0.1.1", fontsize=12.6, fontweight="bold", color=INK)
    fig.text(
        0.542, 0.327,
        "process_batch (120k docs); pyo3::intern! + PyO3 0.30.1",
        fontsize=8.7, color=MUTED,
    )

    ax4 = fig.add_axes([0.605, 0.168, 0.330, 0.128])
    clean_axes(ax4, "y")

    rust_ms = [lb0["rust_in_memory_batch"]["median_seconds"] * 1000.0, lb1["rust_in_memory_batch_ms"]]
    ffi_ms = [
        lb0["python_process_batch"]["estimated_ffi_overhead_seconds"] * 1000.0,
        lb1["python_process_batch_ms"] - lb1["rust_in_memory_batch_ms"],
    ]
    totals = [r + f for r, f in zip(rust_ms, ffi_ms)]
    ffi_drop_pct = (ffi_ms[0] - ffi_ms[1]) / ffi_ms[0] * 100.0
    batch_speedup = totals[0] / totals[1]
    x4 = np.arange(2)

    ax4.bar(x4, rust_ms, width=0.46, color=INK, zorder=3)
    ax4.bar(x4, ffi_ms, bottom=rust_ms, width=0.46, color=[GRAY_SOFT, RUST], zorder=3)

    ax4.text(0, rust_ms[0] / 2, f"{rust_ms[0]:.1f}", ha="center", va="center", fontsize=8.0, color="#FFFFFF", fontweight="bold")
    ax4.text(0, rust_ms[0] + ffi_ms[0] / 2, f"{ffi_ms[0]:.1f} ms\nFFI", ha="center", va="center", fontsize=8.2, color="#FFFFFF", fontweight="bold")
    ax4.text(1, rust_ms[1] / 2, f"{rust_ms[1]:.1f}", ha="center", va="center", fontsize=8.0, color="#FFFFFF", fontweight="bold")
    ax4.text(1, rust_ms[1] + ffi_ms[1] / 2, f"{ffi_ms[1]:.1f} ms\nFFI", ha="center", va="center", fontsize=8.0, color="#FFFFFF", fontweight="bold")

    ax4.text(0, totals[0] + 20, f"{totals[0]:.1f} ms", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=BODY)
    ax4.text(1, totals[1] + 20, f"{totals[1]:.1f} ms ({batch_speedup:.2f}×)", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=RUST)

    ax4.annotate(
        f"−{ffi_drop_pct:.1f}% FFI",
        xy=(0.76, 260),
        xytext=(0.50, 505),
        fontsize=8.2, color=BODY, ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.95, connectionstyle="arc3,rad=-0.10"),
    )

    ax4.set_xticks(x4)
    ax4.set_xticklabels(["v0.1.0\n(PyO3 0.25.1)", "v0.1.1\n(PyO3 0.30.1)"], fontsize=8.5, color=INK)
    ax4.set_ylim(0, 775)
    ax4.set_yticks([0, 200, 400, 600])
    ax4.set_ylabel("Milliseconds", fontsize=8.9)
    ax4.tick_params(axis="y", labelsize=8.4)

    for sx, scol, slbl in [
        (0.556, INK, "Rust compute"),
        (0.692, GRAY_SOFT, "FFI (v0.1.0)"),
        (0.816, RUST, "FFI (v0.1.1)"),
    ]:
        fig.patches.append(
            mpl.patches.Rectangle(
                (sx, 0.123), 0.010, 0.0068,
                transform=fig.transFigure, facecolor=scol, edgecolor="none",
            )
        )
        fig.text(sx + 0.0135, 0.1264, slbl, fontsize=7.9, color=MUTED, va="center")

    # -------------------------------------------------------------------------
    # COMPACT METHODOLOGY FOOTER
    # -------------------------------------------------------------------------
    hline(fig, 0.101, 0.055, 0.945, color=INK, lw=0.85)
    env = res_v011["environment"]
    fig.text(
        0.055, 0.079,
        f"Intel i7-13700H ({env['cpu_count']}T) · {env['total_ram_gb']:.1f} GiB WSL2 (ext4)  |  "
        f"Rust 1.101.0 (--release, thin LTO) · PyO3 0.30.1 · Python {env['python_version']} · orjson {env['orjson_version']}",
        fontsize=8.3, color=BODY, va="center",
    )
    fig.text(
        0.055, 0.056,
        f"fancyzhx/ag_news ({small['documents']:,} unique, 15.16% synthetic PII, seed=42; 340 MB = 10× replicated)  ·  "
        f"chunk_size={env['chunk_size']}, overlap={env['overlap']}",
        fontsize=8.3, color=BODY, va="center",
    )
    fig.text(
        0.055, 0.033,
        f"{verif['total_tests_passed']} passing tests ({verif['rust_tests_passed']} Rust + {verif['python_tests_passed']} Python)  ·  "
        "Byte-identical SHA-256 parity (v0.1.1 metrics only)  |  pip install rschunk  ·  github.com/awanmh/rschunk",
        fontsize=8.3, color=MUTED, va="center",
    )

    out_png = BENCH / "benchmark_overview.png"
    out_svg = BENCH / "benchmark_overview.svg"
    fig.savefig(out_png, dpi=240, facecolor=BG)
    fig.savefig(out_svg, facecolor=BG)
    plt.close(fig)
    composite_mascot_png(out_png, right_x=0.945, center_y=0.927, width_frac=0.082)
    embed_mascot_svg(out_svg, 10.0, 12.5, right_x=0.945, center_y=0.927, width_frac=0.082)
    print(f"OVERVIEW_PNG: {out_png.name} ({out_png.stat().st_size:,} bytes)")
    print(f"OVERVIEW_SVG: {out_svg.name} ({out_svg.stat().st_size:,} bytes)")


# =============================================================================
# DELIVERABLE B — COMPLETE TECHNICAL BENCHMARK REPORT (v0.1.1 + HISTORICAL v0.1.0)
# =============================================================================
def build_full() -> None:
    # 14 x 17.5 in @ 200 DPI -> 2800 x 3500 px
    fig = plt.figure(figsize=(14, 17.5), dpi=200, facecolor=BG)

    small_v0 = {r["engine"]: r for r in res_v010["datasets"]["small"]["results"]}
    med_v0 = {r["engine"]: r for r in res_v010["datasets"]["medium"]["results"]}
    small_v1 = {r["engine"]: r for r in res_v011["datasets"]["small"]["results"]}
    med_v1 = {r["engine"]: r for r in res_v011["datasets"]["medium"]["results"]}
    lb0 = res_v010["layer_breakdown_small"]
    lb1 = res_v011["layer_breakdown_small"]
    eval_v0 = res_v011["historical_v0_1_0_redaction_eval"]
    verif = res_v011["verification"]

    order = [
        "python_single",
        "python_opt_single",
        "python_mp",
        "python_opt_mp",
        "rschunk_1t",
        "rschunk",
    ]
    lbl_map = {e: small_v1[e]["label"] for e in order}

    hline(fig, 0.980, 0.042, 0.958, color=INK, lw=1.6)
    hline(fig, 0.980, 0.042, 0.130, color=RUST, lw=2.6)

    fig.text(
        0.042, 0.959,
        "rschunk — Complete Technical Benchmark Report",
        fontsize=22.0, fontweight="bold", color=INK, va="center",
    )
    fig.text(
        0.042, 0.939,
        "Verified v0.1.1 regression gate (ext4) alongside historical v0.1.0 full scaling matrix (CPU sweep, 1 GB & 5 GB 9p NTFS, redaction evaluation)",
        fontsize=9.4, color=MUTED, va="center",
    )
    fig.text(
        0.042, 0.922,
        "Intel Core i7-13700H (20 logical cores) · 7.6 GiB WSL2 RAM · Rust 1.101.0 (--release, lto=thin, cgu=1) · Python 3.12.3 · orjson 3.13.0 · chunk_size=160, overlap=32",
        fontsize=8.2, color=BODY, va="center",
    )

    for x, col, lbl in [
        (0.588, RUST, "rschunk v0.1.1"),
        (0.688, GRAY_SOFT, "v0.1.0 (historical)"),
        (0.800, GRAY_DARK, "Python v0.1.1"),
    ]:
        fig.patches.append(
            mpl.patches.Rectangle((x, 0.9552), 0.009, 0.0072, transform=fig.transFigure, facecolor=col, edgecolor="none")
        )
        fig.text(x + 0.012, 0.959, lbl, fontsize=7.5, color=BODY, va="center")

    hline(fig, 0.909, 0.042, 0.958, color=RULE, lw=0.9)
    for ry in (0.716, 0.514, 0.312):
        hline(fig, ry, 0.042, 0.958, color=RULE, lw=0.75)
    vline(fig, 0.500, 0.145, 0.896, color=RULE, lw=0.75)

    # Panel 1 — Small corpus throughput (v0.1.0 vs v0.1.1)
    fig.text(0.042, 0.891, "1. Small corpus throughput — 34.04 MB (120k unique docs, ext4)", fontsize=10.8, fontweight="bold", color=INK)
    fig.text(0.042, 0.877, "Median of 10 warm runs; byte-identical SHA-256 across all 6 engines on both versions", fontsize=7.7, color=MUTED)

    ax1 = fig.add_axes([0.168, 0.742, 0.305, 0.123])
    clean_axes(ax1, "x")
    y1 = np.arange(len(order))
    v0_dps = [small_v0[e]["docs_per_sec"] / 1000.0 for e in order]
    v1_dps = [small_v1[e]["docs_per_sec"] / 1000.0 for e in order]
    bar_cols_v1 = [RUST if e == "rschunk" else (RUST_LIGHT if e == "rschunk_1t" else GRAY_DARK) for e in order]

    ax1.barh(y1 - 0.18, v0_dps, height=0.34, color=GRAY_SOFT, zorder=3)
    ax1.barh(y1 + 0.18, v1_dps, height=0.34, color=bar_cols_v1, zorder=3)
    for i, e in enumerate(order):
        ax1.text(v0_dps[i] + 7, i - 0.18, f"{v0_dps[i]:.1f}k", va="center", fontsize=6.5, color=MUTED)
        ax1.text(
            v1_dps[i] + 7, i + 0.18, f"{v1_dps[i]:.1f}k", va="center", fontsize=6.7,
            fontweight="bold" if e == "rschunk" else "normal",
            color=INK if e == "rschunk" else BODY,
        )
    ax1.set_yticks(y1)
    ax1.set_yticklabels([lbl_map[e] for e in order], fontsize=7.3, color=INK)
    ax1.set_xlim(0, 595)
    ax1.set_xticks([0, 100, 200, 300, 400, 500])
    ax1.set_xticklabels(["0", "100k", "200k", "300k", "400k", "500k"], fontsize=7.2)
    ax1.set_xlabel("Documents / sec (higher is better)", fontsize=7.5)

    # Panel 2 — Medium corpus wall time (v0.1.0 vs v0.1.1)
    fig.text(0.522, 0.891, "2. Medium corpus wall time — 340.42 MB (1.2M replicated, ext4)", fontsize=10.8, fontweight="bold", color=INK)
    fig.text(0.522, 0.877, "10× replicated AG News (not unique); v0.1.1: 3 runs/engine, v0.1.0: 3–5 runs/engine", fontsize=7.7, color=MUTED)

    ax2 = fig.add_axes([0.648, 0.742, 0.305, 0.123])
    clean_axes(ax2, "x")
    v0_s = [med_v0[e]["median_seconds"] for e in order]
    v1_s = [med_v1[e]["median_seconds"] for e in order]
    ax2.barh(y1 - 0.18, v0_s, height=0.34, color=GRAY_SOFT, zorder=3)
    ax2.barh(y1 + 0.18, v1_s, height=0.34, color=bar_cols_v1, zorder=3)
    for i, e in enumerate(order):
        ax2.text(v0_s[i] + 1.1, i - 0.18, f"{v0_s[i]:.1f}s", va="center", fontsize=6.5, color=MUTED)
        ax2.text(
            v1_s[i] + 1.1, i + 0.18,
            f"{v1_s[i]:.2f}s" if v1_s[i] < 10 else f"{v1_s[i]:.1f}s",
            va="center", fontsize=6.7,
            fontweight="bold" if e == "rschunk" else "normal",
            color=INK if e == "rschunk" else BODY,
        )
    ax2.set_yticks(y1)
    ax2.set_yticklabels([lbl_map[e] for e in order], fontsize=7.3, color=INK)
    ax2.set_xlim(0, 94)
    ax2.set_xlabel("Median seconds (lower is better; 1T Rust beats 20w orjson MP)", fontsize=7.5)
    ax2.tick_params(axis="x", labelsize=7.2)

    # Panel 3 — Peak memory: PSS vs summed RSS (34.04 MB, v0.1.1)
    fig.text(0.042, 0.692, "3. Peak memory: PSS vs summed RSS — 34.04 MB (v0.1.1)", fontsize=10.8, fontweight="bold", color=INK)
    fig.text(0.042, 0.678, "Summed RSS counts forked CoW pages repeatedly; PSS is the fair comparison metric", fontsize=7.7, color=MUTED)

    ax3 = fig.add_axes([0.168, 0.542, 0.305, 0.123])
    clean_axes(ax3, "x")
    pss_v1 = [small_v1[e]["peak_pss_mb"] for e in order]
    rss_v1 = [small_v1[e]["peak_rss_mb"] for e in order]
    ax3.barh(y1 - 0.18, rss_v1, height=0.34, color=GRAY_PALE, zorder=2)
    ax3.barh(y1 + 0.18, pss_v1, height=0.34, color=bar_cols_v1, zorder=3)
    for i, e in enumerate(order):
        ax3.text(rss_v1[i] + 35, i - 0.18, f"{rss_v1[i]:,.0f} MB RSS", va="center", fontsize=6.2, color=MUTED)
        ax3.text(
            pss_v1[i] + 35, i + 0.18, f"{pss_v1[i]:.1f} MB PSS", va="center", fontsize=6.5,
            fontweight="bold" if e == "rschunk" else "normal",
            color=INK if e == "rschunk" else BODY,
        )
    ax3.set_yticks(y1)
    ax3.set_yticklabels([lbl_map[e] for e in order], fontsize=7.3, color=INK)
    ax3.set_xlim(0, 3100)
    ax3.set_xticks([0, 750, 1500, 2250, 3000])
    ax3.set_xticklabels(["0", "750", "1,500", "2,250", "3,000"], fontsize=7.2)
    ax3.set_xlabel("Megabytes (lower is better; v0.1.0 20w PSS was 91.1 MB)", fontsize=7.5)

    # Panel 4 — Layer breakdown (zero-based linear, v0.1.0 vs v0.1.1)
    fig.text(0.522, 0.692, "4. Layer breakdown — 34.04 MB (v0.1.0 vs v0.1.1)", fontsize=10.8, fontweight="bold", color=INK)
    fig.text(0.522, 0.678, "Separating compute, Rust batch, cold/warm streaming, and PyO3 FFI marshaling", fontsize=7.7, color=MUTED)

    ax4 = fig.add_axes([0.652, 0.542, 0.300, 0.123])
    clean_axes(ax4, "x")
    layers = [
        ("Rust compute-only", lb0["rust_compute_only"]["median_seconds"] * 1000, lb1["rust_compute_only_ms"]),
        ("Rust in-mem batch", lb0["rust_in_memory_batch"]["median_seconds"] * 1000, lb1["rust_in_memory_batch_ms"]),
        ("Warm streaming", lb0["streaming_file_warm"]["median_seconds"] * 1000, lb1["warm_streaming_ms"]),
        ("Cold streaming", lb0["streaming_file_cold_start"]["median_seconds"] * 1000, None),
        ("Python process_batch", lb0["python_process_batch"]["median_seconds"] * 1000, lb1["python_process_batch_ms"]),
    ]
    yl = np.arange(len(layers))
    for i, (_, v0, v1) in enumerate(layers):
        if v1 is not None:
            ax4.barh(i - 0.18, v0, height=0.33, color=GRAY_SOFT, zorder=3)
            ax4.barh(i + 0.18, v1, height=0.33, color=RUST, zorder=3)
            ax4.text(v0 + 9, i - 0.18, f"{v0:.1f} ms", va="center", fontsize=6.5, color=MUTED)
            sfx = f" ({v0 / v1:.2f}×)" if i == 4 else ""
            ax4.text(
                v1 + 9, i + 0.18, f"{v1:.1f} ms{sfx}", va="center", fontsize=6.7,
                fontweight="bold" if i in (2, 4) else "normal", color=INK,
            )
        else:
            ax4.barh(i, v0, height=0.36, color=GRAY_SOFT, zorder=3)
            ax4.text(v0 + 9, i, f"{v0:.1f} ms (v0.1.0 only)", va="center", fontsize=6.5, color=MUTED)
    ax4.set_yticks(yl)
    ax4.set_yticklabels([l[0] for l in layers], fontsize=7.5, color=INK)
    ax4.set_xlim(0, 790)
    ax4.set_xlabel("Median time in ms (zero-based; lower is better)", fontsize=7.5)
    ax4.tick_params(axis="x", labelsize=7.2)

    # Panel 5 — Rayon CPU scaling (historical v0.1.0)
    fig.text(0.042, 0.490, "5. Rayon CPU scaling — 340.42 MB (historical v0.1.0, ext4)", fontsize=10.8, fontweight="bold", color=INK)
    fig.text(0.042, 0.476, "5 runs/point on i7-13700H hybrid P/E cores; v0.1.1 sweep excluded (thermal throttling)", fontsize=7.7, color=MUTED)

    ax5 = fig.add_axes([0.088, 0.340, 0.362, 0.122])
    clean_axes(ax5, "y")
    cs = res_v010["cpu_scaling"]
    xc = np.arange(len(cs))
    dps_c = [c["docs_per_sec"] / 1000.0 for c in cs]
    lo_c = [(1_200_000 / c["max_seconds"]) / 1000.0 for c in cs]
    hi_c = [(1_200_000 / c["min_seconds"]) / 1000.0 for c in cs]
    pss_c = [c["peak_pss_mb"] for c in cs]

    ax5.fill_between(xc, lo_c, hi_c, color=RUST, alpha=0.12, zorder=1)
    ax5.plot(xc, dps_c, color=RUST, lw=2.0, marker="o", markersize=5.2, zorder=4)
    ax5.annotate(
        "Peak: 8T — 490.1k docs/s (78.6 MB PSS)",
        xy=(3, dps_c[3]),
        xytext=(1.7, 560),
        fontsize=6.9, fontweight="bold", color=INK,
        arrowprops=dict(arrowstyle="->", color=RUST, lw=0.9),
        ha="center", va="center",
    )
    ax5.annotate(
        "16T barrier\nregression",
        xy=(4, dps_c[4]),
        xytext=(4.0, 92),
        fontsize=6.4, color=MUTED,
        arrowprops=dict(arrowstyle="->", color=GRAY_MID, lw=0.8),
        ha="center", va="center",
    )
    ax5r = ax5.twinx()
    ax5r.patch.set_visible(False)
    ax5r.spines["top"].set_visible(False)
    ax5r.spines["left"].set_visible(False)
    ax5r.spines["bottom"].set_visible(False)
    ax5r.spines["right"].set_color(SPINE)
    ax5r.plot(xc, pss_c, color=GRAY_DARK, lw=1.3, ls="--", marker="s", markersize=3.5, zorder=3)
    ax5r.set_ylim(0, 130)
    ax5r.set_ylabel("Peak PSS (MB)", fontsize=7.3, color=GRAY_DARK)
    ax5r.tick_params(labelsize=7.0, colors=GRAY_DARK, length=3)

    ax5.set_xticks(xc)
    ax5.set_xticklabels([f"{c['threads']}T" for c in cs], fontsize=7.7, color=INK)
    ax5.set_ylim(0, 640)
    ax5.set_ylabel("Thousand docs / sec", fontsize=7.4, color=RUST)
    ax5.set_xlabel("RAYON_NUM_THREADS", fontsize=7.5)
    ax5.tick_params(axis="y", labelsize=7.1, colors=BODY)

    # Panel 6 — 5.00 GB stress memory timeline (historical v0.1.0)
    fig.text(0.522, 0.490, "6. 5.00 GB stress memory timeline (historical v0.1.0, NTFS 9p)", fontsize=10.8, fontweight="bold", color=INK)
    fig.text(0.522, 0.476, "17.64M replicated docs → 10.50 GB out in 228.3s; 2,250 samples (100 ms); not re-run in v0.1.1", fontsize=7.6, color=MUTED)

    ax6 = fig.add_axes([0.564, 0.340, 0.285, 0.122])
    clean_axes(ax6, "y")
    stress_r = res_v010["datasets"]["stress"]["results"][0]
    tl = stress_r["memory_timeline"]
    ts = [p["t_s"] for p in tl]
    pss_t = [p["pss_mb"] for p in tl]
    rss_t = [p["rss_mb"] for p in tl]
    ax6.plot(ts, rss_t, color=GRAY_SOFT, lw=1.0, ls="--", zorder=2)
    ax6.plot(ts, pss_t, color=RUST, lw=1.35, zorder=3)
    ax6.text(max(ts) * 0.99, 117.5, f"RSS peak {stress_r['peak_rss_mb']:.1f} MB", ha="right", fontsize=6.5, color=MUTED)
    ax6.text(max(ts) * 0.99, 86.0, f"PSS peak {stress_r['peak_pss_mb']:.1f} MB", ha="right", fontsize=6.5, fontweight="bold", color=RUST)
    ax6.set_xlim(0, max(ts))
    ax6.set_ylim(0, 140)
    ax6.set_xlabel("Elapsed seconds (streaming, no linear RAM growth)", fontsize=7.5)
    ax6.set_ylabel("Memory (MB)", fontsize=7.4)
    ax6.tick_params(labelsize=7.1)

    ax6s = fig.add_axes([0.875, 0.340, 0.080, 0.122])
    clean_axes(ax6s, "y")
    tiers = ["34M", "340M", "1G", "5G"]
    t_pss = [
        small_v0["rschunk"]["peak_pss_mb"],
        med_v0["rschunk"]["peak_pss_mb"],
        next(r for r in res_v010["datasets"]["large"]["results"] if r["engine"] == "rschunk")["peak_pss_mb"],
        stress_r["peak_pss_mb"],
    ]
    tx = np.arange(4)
    ax6s.bar(tx, t_pss, width=0.60, color=[GRAY_SOFT, GRAY_SOFT, GRAY_SOFT, RUST], zorder=3)
    for i, val in enumerate(t_pss):
        ax6s.text(i, val + 3.0, f"{val:.0f}", ha="center", va="bottom", fontsize=6.4, color=INK, fontweight="bold" if i == 3 else "normal")
    ax6s.set_xticks(tx)
    ax6s.set_xticklabels(tiers, fontsize=6.8, color=INK)
    ax6s.set_ylim(0, 140)
    ax6s.set_yticks([])
    ax6s.set_title("Peak PSS\n(MB, 147×)", fontsize=6.8, color=MUTED, pad=4)

    # Panel 7 — Large 1.02 GB I/O-bound workload (historical v0.1.0)
    fig.text(0.042, 0.289, "7. I/O-bound workload — 1.02 GB on NTFS 9p (historical v0.1.0)", fontsize=10.8, fontweight="bold", color=INK)
    fig.text(0.042, 0.275, "3.6M replicated docs, 3 runs; 9p ceiling (~21–25 MB/s) dominates; rschunk uses 3.91× less PSS", fontsize=7.6, color=MUTED)

    ax7 = fig.add_axes([0.168, 0.172, 0.305, 0.088])
    clean_axes(ax7, "x")
    lg_map = {r["engine"]: r for r in res_v010["datasets"]["large"]["results"]}
    lg_order = ["python_opt_mp", "rschunk_1t", "rschunk"]
    lg_lbl = ["Python MP (orjson, 20w)", "rschunk (Rust, 1T)", "rschunk (Rayon, 20w)"]
    y7 = np.arange(3)
    ax7.barh(y7, [lg_map[e]["median_seconds"] for e in lg_order], height=0.52, color=[GRAY_DARK, RUST_LIGHT, RUST], zorder=3)
    for i, e in enumerate(lg_order):
        r = lg_map[e]
        ax7.text(
            r["median_seconds"] + 1.0, i,
            f"{r['median_seconds']:.1f}s ({r['mb_per_sec']:.1f} MB/s)  ·  {r['peak_pss_mb']:.0f} MB PSS",
            va="center", fontsize=6.8, color=INK if e == "rschunk" else BODY,
        )
    ax7.set_yticks(y7)
    ax7.set_yticklabels(lg_lbl, fontsize=7.4, color=INK)
    ax7.set_xlim(0, 86)
    ax7.set_xlabel("Median seconds (lower is better; SHA-256 identical)", fontsize=7.4)
    ax7.tick_params(axis="x", labelsize=7.1)

    # Panel 8 — Synthetic redaction F1 (separate corpora explicitly labeled)
    fig.text(0.522, 0.289, "8. Synthetic redaction F1 — 31-case (v0.1.0) vs 44-case (v0.1.1)", fontsize=10.8, fontweight="bold", color=INK)
    fig.text(
        0.522, 0.275,
        f"Different synthetic corpora (not equivalent) · v0.1.1 micro P={eval_v011['micro_average']['precision']:.3f}, "
        f"R={eval_v011['micro_average']['recall']:.3f}, F1={eval_v011['micro_average']['f1']:.4f}",
        fontsize=7.2, color=MUTED,
    )

    ax8 = fig.add_axes([0.562, 0.172, 0.242, 0.088])
    clean_axes(ax8, "y")
    cats = ["jwt", "api_key", "email", "ipv4", "phone"]
    clabels = ["JWT", "API Key", "Email", "IPv4", "Phone*"]
    xk = np.arange(len(cats))
    f0 = [eval_v0["per_category_f1"][c] for c in cats]
    f1 = [eval_v011["per_category"][c]["f1"] for c in cats]
    ax8.bar(xk - 0.18, f0, width=0.34, color=GRAY_SOFT, zorder=3)
    ax8.bar(xk + 0.18, f1, width=0.34, color=RUST, zorder=3)
    for i, val in enumerate(f1):
        ax8.text(i + 0.18, val + 0.025, f"{val:.2f}", ha="center", va="bottom", fontsize=6.4, color=INK, fontweight="bold")
    ax8.set_xticks(xk)
    ax8.set_xticklabels(clabels, fontsize=7.3, color=INK)
    ax8.set_ylim(0, 1.20)
    ax8.set_yticks([0.0, 0.5, 1.0])
    ax8.set_ylabel("F1 score", fontsize=7.4)
    ax8.tick_params(axis="y", labelsize=7.1)
    fig.text(
        0.683, 0.146,
        "Gray: v0.1.0 (31 cases, F1=0.964)  ·  Orange: v0.1.1 (44 cases)",
        fontsize=6.2, color=MUTED, ha="center",
    )

    st = small_v0["python_single"]["redaction_stats"]
    fig.text(0.822, 0.249, f"120k corpus hits ({st['total']:,})", fontsize=7.5, fontweight="bold", color=INK)
    hline(fig, 0.242, 0.822, 0.954, color=RULE, lw=0.7)
    for i, (nm, val) in enumerate([
        ("IPv4", st["ipv4"]),
        ("Email", st["email"]),
        ("Phone", st["phone"]),
        ("API key", st["api_key"]),
        ("JWT", st["jwt"]),
    ]):
        yy = 0.230 - i * 0.0135
        fig.text(0.822, yy, nm, fontsize=7.2, color=BODY, va="center")
        fig.text(0.954, yy, f"{val:,}", fontsize=7.2, color=INK, fontweight="bold", va="center", ha="right")

    # Booktabs summary table
    hline(fig, 0.132, 0.042, 0.958, color=INK, lw=1.0)
    cols_x = [0.042, 0.185, 0.285, 0.372, 0.505, 0.640, 0.750, 0.865]
    headers = ["Dataset", "Size / FS", "Version", "Best Python MP (orjson)", "rschunk (20w)", "Speedup", "PSS Delta", "Parity"]
    for x, h in zip(cols_x, headers):
        fig.text(x, 0.119, h, fontsize=7.4, fontweight="bold", color=INK, va="center")
    hline(fig, 0.110, 0.042, 0.958, color=SPINE, lw=0.75)

    trows = [
        ("Small (120k unique)", "34.0 MB · ext4", "v0.1.0", "0.855 s (438.7 MB)", "0.321 s (91.1 MB)", "2.66×", "−79.2%", "SHA-256"),
        ("Small (120k unique)", "34.0 MB · ext4", "v0.1.1", "0.575 s (437.0 MB)", "0.247 s (126.6 MB)", "2.32×", "−71.0%", "SHA-256"),
        ("Medium (1.2M repl.)", "340.4 MB · ext4", "v0.1.0", "8.940 s (556.0 MB)", "3.893 s (100.3 MB)", "2.30×", "−82.0%", "SHA-256"),
        ("Medium (1.2M repl.)", "340.4 MB · ext4", "v0.1.1", "8.206 s (555.7 MB)", "3.119 s (144.6 MB)", "2.63×", "−74.0%", "SHA-256"),
        ("Large (3.6M repl.)", "1.02 GB · 9p NTFS", "v0.1.0 only", "41.52 s (406.6 MB)", "48.44 s (104.1 MB)", "0.86× (I/O)", "−74.4%", "SHA-256"),
        ("Stress (17.6M repl.)", "5.00 GB · 9p NTFS", "v0.1.0 only", "— (Rust stability)", "228.3 s (100.8 MB)", "77.3k d/s", "10.5 GB out", "Counts 147×"),
    ]
    for ri, row in enumerate(trows):
        yy = 0.098 - ri * 0.0110
        for ci, (x, val) in enumerate(zip(cols_x, row)):
            c = RUST if (ci == 2 and val == "v0.1.1") else (INK if ci in (0, 4) and row[2] == "v0.1.1" else BODY)
            fw = "bold" if (ci in (2, 4) and row[2] == "v0.1.1") else "normal"
            fig.text(x, yy, val, fontsize=7.0, color=c, fontweight=fw, va="center")
    hline(fig, 0.036, 0.042, 0.958, color=INK, lw=0.8)

    fig.text(
        0.042, 0.023,
        "*Notes: Medium/Large/Stress are deterministic replications of the 120k AG News corpus (not unique docs). "
        "Phone FN = 1 documented out-of-scope unformatted 10-digit domestic number. "
        "Pattern-based detection ≠ GDPR/HIPAA compliance. v0.1.1 +35 MB 20w PSS reflects per-thread lazy-DFA caches.",
        fontsize=6.7, color=MUTED, va="center",
    )
    fig.text(
        0.042, 0.011,
        f"Sources: benchmarks/results.json · benchmarks/results_v0_1_1_gate.json · benchmarks/redaction_eval.json   |   "
        f"{verif['total_tests_passed']} tests ({verif['rust_tests_passed']} Rust + {verif['python_tests_passed']} Python) · 0 advisories   |   "
        "github.com/awanmh/rschunk",
        fontsize=6.8, color=BODY, va="center",
    )

    out_png = BENCH / "benchmark_full.png"
    out_svg = BENCH / "benchmark_full.svg"
    fig.savefig(out_png, dpi=200, facecolor=BG)
    fig.savefig(out_svg, facecolor=BG)
    plt.close(fig)
    composite_mascot_png(out_png, right_x=0.958, center_y=0.944, width_frac=0.072)
    embed_mascot_svg(out_svg, 14.0, 17.5, right_x=0.958, center_y=0.944, width_frac=0.072)
    print(f"FULL_PNG: {out_png.name} ({out_png.stat().st_size:,} bytes)")
    print(f"FULL_SVG: {out_svg.name} ({out_svg.stat().st_size:,} bytes)")


# =============================================================================
# DELIVERABLE C — GITHUB SOCIAL PREVIEW (1280x640 px)
# =============================================================================
def build_social_preview() -> None:
    # 12.8 x 6.4 in @ 100 DPI -> exact 1280 x 640 px
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor=BG)

    # Restrained editorial top hairline matching benchmark identity
    hline(fig, 0.935, 0.065, 0.935, color=INK, lw=1.6)
    hline(fig, 0.935, 0.065, 0.195, color=RUST, lw=2.8)

    fig.text(
        0.5, 0.425,
        "rschunk",
        fontsize=58, fontweight="bold", color=INK, ha="center", va="center",
    )
    fig.text(
        0.5, 0.295,
        "Fast text preprocessing, powered by Rust.",
        fontsize=20, color=BODY, ha="center", va="center",
    )
    fig.text(
        0.5, 0.165,
        "pip install rschunk",
        fontsize=15.5, fontfamily=["Consolas", "Cascadia Mono", "DejaVu Sans Mono"],
        color=RUST, ha="center", va="center",
    )

    out_png = ASSETS / "social-preview.png"
    fig.savefig(out_png, dpi=100, facecolor=BG)
    plt.close(fig)

    # Composite Ferris with Pillow LANCZOS resampling (avoids Matplotlib 100-DPI alpha aliasing)
    canvas = Image.open(out_png).convert("RGBA")
    logo = Image.open(LOGO_PATH).convert("RGBA")
    target_w = 276
    target_h = round(target_w * logo.height / logo.width)
    logo_r = logo.resize((target_w, target_h), Image.Resampling.LANCZOS)
    px = (canvas.width - target_w) // 2
    py = 104
    canvas.alpha_composite(logo_r, (px, py))
    canvas.convert("RGB").save(out_png, optimize=True)
    print(f"SOCIAL_PNG: {out_png.name} ({out_png.stat().st_size:,} bytes)")


def main() -> None:
    build_overview()
    build_full()
    build_social_preview()


if __name__ == "__main__":
    main()
