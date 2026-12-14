#!/usr/bin/env python3
"""Generate publication-grade figures (PDF, SVG, PNG) from verified_results.json."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "verified_results.json"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Muted academic palette
C_BLUE = "#1f4e79"
C_TEAL = "#2a9d8f"
C_ORANGE = "#d97706"
C_RED = "#b91c1c"
C_PURPLE = "#6d28d9"
C_GRAY = "#64748b"
C_LIGHT_BLUE = "#e8f1f8"
C_LIGHT_TEAL = "#e6f5f2"
C_LIGHT_ORANGE = "#fef3c7"
C_LIGHT_GRAY = "#f1f5f9"


def save_fig(fig: plt.Figure, stem: str, provenance: dict) -> None:
    paths = {}
    for ext in ("pdf", "svg", "png"):
        out = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05)
        h = hashlib.sha256(out.read_bytes()).hexdigest()
        paths[ext] = {"path": str(out.relative_to(ROOT)), "sha256": h}
    provenance[stem] = {
        "source_data": "data/verified_results.json",
        "generator": "generate_figures.py",
        "outputs": paths,
    }
    plt.close(fig)


def make_fig1_architecture(provenance: dict) -> None:
    """Figure 1: End-to-end architecture & numbered execution flow."""
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc, ec, step=None):
        box = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.2,
        )
        ax.add_patch(box)
        if step is not None:
            circ = mpatches.Circle((x + 0.24, y + h - 0.22), 0.16, facecolor=ec, edgecolor="white", lw=0.8)
            ax.add_patch(circ)
            ax.text(x + 0.24, y + h - 0.22, str(step), color="white", ha="center", va="center",
                    fontsize=7.2, fontweight="bold")
            tx = x + 0.48
        else:
            tx = x + 0.16
        ax.text(tx, y + h - 0.22, title, ha="left", va="center", fontsize=8.0, fontweight="bold", color="#0f172a")
        ax.text(x + 0.16, y + h - 0.46, body, ha="left", va="top", fontsize=6.9, color="#334155", linespacing=1.28)

    def arrow(x1, y1, x2, y2, color="#334155"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color=color, lw=1.15),
        )

    # Top row: Python Drop-In Facade -> nanobind & Pipeline Fusion
    draw_box(
        0.15, 3.75, 4.35, 1.25,
        "Drop-In Python Facade (pysad_cpp)",
        "15 BaseModel + 3 BaseTransformer/Postprocessor classes\n"
        "BackendRegistry (cpp | python | verify) & patch_pysad()\n"
        "Zero-copy C-contiguous NumPy & Arrow C Data Interface",
        C_LIGHT_BLUE, C_BLUE, step=1,
    )
    draw_box(
        5.05, 3.75, 4.80, 1.25,
        "nanobind Boundary & Auto-Partitioned Fusion",
        "Adaptive GIL: hold <2 us, release >=2 us & all batches\n"
        "[C++ Prefix] -> [Python Subclass] -> [C++ Suffix]\n"
        "Validated SAD1 binary snapshots (CRC + O(N) DFS cycle check)",
        C_LIGHT_BLUE, C_BLUE, step=2,
    )
    arrow(4.58, 4.38, 4.97, 4.38, C_BLUE)

    # Middle: Standalone C++20 Core
    draw_box(
        0.15, 1.90, 9.70, 1.45,
        "Standalone C++20/23 Core (libsad_kernels — Zero Python Dependency, -fno-fast-math)",
        "Cache-Resident SoA Layouts: Eytzinger flat trees (HST, depth<=62) | Generational-handle RRCF & OIF pools\n"
        "Aligned RingMatrix (ExactStorm, KNNCAD, DAMP, SAND) | MurmurHash3 StreamHash (xStream) | Zigzag CMS (RSHash)\n"
        "Split Complex RFF (EXPoSE) | Fixed-Stack 10x10 Banded LDL IRLS (OneShotSTL) | Zero-Regex DrainLogParser",
        C_LIGHT_TEAL, C_TEAL, step=3,
    )
    arrow(7.45, 3.67, 7.45, 3.43, C_TEAL)

    # Bottom left: 3-Tier Allocator & Concurrency
    draw_box(
        0.15, 0.15, 4.65, 1.38,
        "Zero-Contention Memory & Concurrency",
        "T1: Generational SlabPool + lock-free MPSC remote-free\n"
        "T2: Per-stream scrubbed ScratchArena (0 hot-path malloc)\n"
        "T3: QOS_CLASS_USER_INITIATED ThreadPool + BusyGuard",
        C_LIGHT_GRAY, C_GRAY, step=4,
    )
    # Bottom right: Roofline Hardware Dispatch
    draw_box(
        5.15, 0.15, 4.70, 1.38,
        "Roofline-Gated Hardware Acceleration",
        "B=1 small ops: Scalar / ARM64 NEON / x86 AVX2 & AVX-512\n"
        "Medium/Large f64: Apple Accelerate AMX (BLAS, vDSP FFT)\n"
        "Opt-in f32 GPU: Apple Metal (Shared, scrubbed)",
        C_LIGHT_ORANGE, C_ORANGE, step=5,
    )
    arrow(2.48, 1.82, 2.48, 1.61, C_GRAY)
    arrow(7.50, 1.82, 7.50, 1.61, C_ORANGE)

    save_fig(fig, "fig1_architecture", provenance)


def make_fig2_speedups(data: dict, provenance: dict) -> None:
    """Figure 2: (a) All 18 components vs Python; (b) 4/4 Rust-kernel head-to-head + FFI amortization."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    items = list(reversed(data["speedups_18_components"]))
    names = [x["name"] for x in items]
    vals = [x["vs_py"] for x in items]
    colors = [
        C_ORANGE if x["vs_rust"] is not None else (C_TEAL if x["category"] == "Transform" else C_BLUE)
        for x in items
    ]
    y = np.arange(len(names))
    bars = ax1.barh(y, vals, color=colors, height=0.72, edgecolor="none")
    ax1.set_xscale("log")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=7.0)
    ax1.set_xlabel("Speedup over Pure-Python PySAD 0.9.0 (log scale)")
    ax1.set_title("(a) All 18 Ported C++20 Components vs. PySAD 0.9.0")
    ax1.axvline(1.0, color="#0f172a", lw=0.8, ls=":")
    ax1.set_xlim(1.0, 340.0)
    for b, v in zip(bars, vals):
        ax1.text(v * 1.08, b.get_y() + b.get_height() / 2.0, f"{v:.1f}x", va="center", ha="left", fontsize=6.5)

    legend_handles = [
        mpatches.Patch(color=C_ORANGE, label="Has upstream Rust kernel"),
        mpatches.Patch(color=C_BLUE, label="Detector (Python-only upstream)"),
        mpatches.Patch(color=C_TEAL, label="Transform / Calibrator"),
    ]
    ax1.legend(handles=legend_handles, loc="lower right", frameon=True, framealpha=0.9, fontsize=6.6)

    # Panel (b): Direct comparison on the 4 Rust-kernel models (Py vs Rust vs C++20)
    rust_models = ["LODA", "StreamKM++", "RRCF", "HalfSpaceTrees"]
    lookup = {x["name"]: x for x in data["speedups_18_components"]}
    vs_py = [lookup[m]["vs_py"] for m in rust_models]
    vs_rust = [lookup[m]["vs_rust"] for m in rust_models]
    x = np.arange(len(rust_models))
    w = 0.35
    b1 = ax2.bar(x - w / 2, vs_py, width=w, color=C_BLUE, label="C++20 vs. Pure Python")
    b2 = ax2.bar(x + w / 2, vs_rust, width=w, color=C_ORANGE, label="C++20 vs. Rust pysad-kernels")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["LODA", "StreamKM++", "RRCF", "HST"], fontsize=7.5)
    ax2.set_ylabel("Speedup (x)")
    ax2.set_title("(b) 4/4 Models with Upstream Rust Kernels")
    ax2.set_ylim(0, 54)
    ax2.axhline(1.0, color="#0f172a", lw=0.8, ls=":")
    for bar in b1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}x", ha="center", va="bottom", fontsize=6.5)
    for bar in b2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}x", ha="center", va="bottom", fontsize=6.5)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=6.8)

    fig.tight_layout()
    save_fig(fig, "fig2_speedup_landscape", provenance)


def make_fig3_hardware_and_scaling(data: dict, provenance: dict) -> None:
    """Figure 3: Live Apple M1 Pro Hardware Crossover (matmul_nt, cdist) + Multi-Stream Scaling."""
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.65))

    # (a) matmul_nt crossover
    mm = data["slice5_apple_m1_pro_hardware_crossover"]["matmul_nt_M256_D128"]
    B_mm = [r["B"] for r in mm]
    axes[0].loglog(B_mm, [r["scalar_us"] for r in mm], "o--", color=C_GRAY, lw=1.2, ms=3.5, label="Scalar f64")
    axes[0].loglog(B_mm, [r["neon_us"] for r in mm], "s-", color=C_TEAL, lw=1.3, ms=3.5, label="ARM64 NEON f64")
    axes[0].loglog(B_mm, [r["amx_us"] for r in mm], "^-", color=C_BLUE, lw=1.6, ms=4.2, label="Accelerate AMX f64")
    axes[0].loglog(B_mm, [r["metal_f32_us"] for r in mm], "D-.", color=C_RED, lw=1.3, ms=3.5, label="Metal GPU f32")
    axes[0].set_title("(a) Projection matmul_nt\n(M=256, D=128)")
    axes[0].set_xlabel("Batch Size B")
    axes[0].set_ylabel("Latency (us, log)")
    axes[0].set_xticks(B_mm)
    axes[0].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[0].tick_params(axis="x", labelsize=6.3)

    # (b) cdist_count_le crossover
    cd = data["slice5_apple_m1_pro_hardware_crossover"]["cdist_count_le_W4096_D64"]
    B_cd = [r["B"] for r in cd]
    axes[1].loglog(B_cd, [r["scalar_us"] for r in cd], "o--", color=C_GRAY, lw=1.2, ms=3.5, label="Scalar f64")
    axes[1].loglog(B_cd, [r["neon_us"] for r in cd], "s-", color=C_TEAL, lw=1.3, ms=3.5, label="ARM64 NEON f64")
    axes[1].loglog(B_cd, [r["amx_us"] for r in cd], "^-", color=C_BLUE, lw=1.6, ms=4.2, label="Accelerate AMX f64")
    axes[1].loglog(B_cd, [r["metal_f32_us"] for r in cd], "D-.", color=C_RED, lw=1.3, ms=3.5, label="Metal GPU f32")
    axes[1].set_ylim(18, 2.5e5)
    axes[1].annotate(
        "NEON beats AMX\nat B=1 (42 vs 72 us)",
        xy=(1, 42.04), xytext=(4.2, 26.0),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9),
        fontsize=6.1, color=C_TEAL, fontweight="bold", va="bottom",
    )
    axes[1].set_title("(b) ExactStorm cdist_count_le\n(W=4096, D=64)")
    axes[1].set_xlabel("Batch Size B")
    axes[1].set_xticks(B_cd)
    axes[1].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[1].tick_params(axis="x", labelsize=6.3)

    # (c) Native C++ Multi-Stream Scaling (1..8 threads)
    loda_sc = data["slice4_native_multistream_loda"]
    hst_sc = data["slice4_native_multistream_hst"]
    ts = [r["threads"] for r in loda_sc]
    axes[2].plot(ts, [r["speedup"] for r in loda_sc], "o-", color=C_BLUE, lw=1.6, ms=4.2, label="LODA (6.14M pts/s @ 8T)")
    axes[2].plot(ts, [r["speedup"] for r in hst_sc], "s-", color=C_ORANGE, lw=1.5, ms=4.0, label="HST (1.46M pts/s @ 8T)")
    axes[2].plot([1, 6], [1, 6], ":", color=C_GRAY, lw=1.0, label="Ideal (6 P-cores)")
    axes[2].axvline(6, color=C_GRAY, lw=0.8, ls="--", alpha=0.6)
    axes[2].text(6.1, 1.3, "6P+2E\nM1 Pro", fontsize=6.2, color=C_GRAY)
    axes[2].set_title("(c) Native Multi-Stream\nScaling (16x10k pts)")
    axes[2].set_xlabel("Worker Threads")
    axes[2].set_ylabel("Speedup vs. 1 Thread")
    axes[2].set_xticks(ts)
    axes[2].set_ylim(0.5, 6.2)
    axes[2].legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=6.0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.35, -0.05), frameon=False, fontsize=7.0)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save_fig(fig, "fig3_hardware_crossover_and_scaling", provenance)


def make_fig4_correctness_and_coverage(data: dict, provenance: dict) -> None:
    """Figure 4: (a) Tier-3 paired bootstrap 95% CI on Delta-AUROC; (b) LLVM line/branch coverage."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw={"width_ratios": [1.0, 1.25]})

    t3 = list(reversed(data["tier3_statistical_auroc"]))
    y1 = np.arange(len(t3))
    deltas = np.array([r["delta"] for r in t3])
    err_lo = np.array([r["delta"] - r["ci_lo"] for r in t3])
    err_hi = np.array([r["ci_hi"] - r["delta"] for r in t3])
    ax1.axvline(0.0, color="#0f172a", lw=0.9, ls="--")
    ax1.axvspan(-0.005, 0.005, color=C_LIGHT_TEAL, alpha=0.6, label="±0.005 band")
    ax1.errorbar(
        deltas, y1, xerr=[err_lo, err_hi], fmt="o", color=C_BLUE, ecolor=C_BLUE,
        elinewidth=1.3, capsize=2.8, ms=4.0, label="Mean ΔAUROC ± 95% CI",
    )
    ax1.set_yticks(y1)
    ax1.set_yticklabels([f"{r['model']} (n={r['seeds']})" for r in t3], fontsize=7.0)
    ax1.set_xlabel("Paired ΔAUROC (C++20 − PySAD 0.9.0)")
    ax1.set_title("(a) Tier-3 Statistical AUROC Equivalence")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=6.4)

    # Panel (b): LLVM source-based coverage (top 14 key files)
    cov_files = data["coverage_summary"]["top_files"][:14]
    cov_files = list(reversed(cov_files))
    y2 = np.arange(len(cov_files))
    h = 0.36
    ax2.barh(y2 + h / 2, [r["line_pct"] for r in cov_files], height=h, color=C_BLUE, label="Line %")
    ax2.barh(y2 - h / 2, [r["branch_pct"] for r in cov_files], height=h, color=C_TEAL, label="Branch %")
    ax2.axvline(90.0, color=C_BLUE, lw=0.8, ls=":", alpha=0.7)
    ax2.axvline(85.0, color=C_TEAL, lw=0.8, ls=":", alpha=0.7)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([r["file"].replace(".hpp", "").replace(".cpp", "") for r in cov_files], fontsize=6.8)
    ax2.set_xlim(50, 104)
    ax2.set_xlabel("LLVM Source-Based Coverage (%)")
    ax2.set_title("(b) LLVM Core & Model Coverage (8 Suites)")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=6.6)

    fig.tight_layout()
    save_fig(fig, "fig4_correctness_and_coverage", provenance)


def main() -> None:
    data = json.loads(DATA_PATH.read_text())
    provenance: dict = {}
    make_fig1_architecture(provenance)
    make_fig2_speedups(data, provenance)
    make_fig3_hardware_and_scaling(data, provenance)
    make_fig4_correctness_and_coverage(data, provenance)
    (FIG_DIR / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Generated {len(provenance)} figures (PDF/SVG/PNG) + provenance.json")


if __name__ == "__main__":
    main()
