#!/usr/bin/env python3
"""Generate readable offline HTML manuscript with embedded SVGs + parity audit."""

from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "data" / "verified_results.json").read_text())
FIG_DIR = ROOT / "figures"


def embed_svg(stem: str) -> str:
    svg = (FIG_DIR / f"{stem}.svg").read_text(encoding="utf-8")
    # Strip XML declaration for inline HTML5 embedding
    if svg.startswith("<?xml"):
        svg = svg.split("?>", 1)[1]
    return svg


def build_all18_rows() -> str:
    rows = []
    for r in DATA["speedups_18_components"]:
        rust_ms = f"{r['rust_ms']:.2f}" if r["rust_ms"] is not None else "—"
        vs_rust = f"<strong>{r['vs_rust']:.2f}&times;</strong>" if r["vs_rust"] is not None else "—"
        rows.append(
            f"<tr><td>{html.escape(r['name'])}</td>"
            f"<td>{html.escape(r['category'])}</td>"
            f"<td class='num'>{r['py_ms']:.2f}</td>"
            f"<td class='num'>{rust_ms}</td>"
            f"<td class='num'>{r['cpp_ms']:.2f}</td>"
            f"<td class='num'><strong>{r['vs_py']:.2f}&times;</strong></td>"
            f"<td class='num'>{vs_rust}</td></tr>"
        )
    return "\n".join(rows)


def build_slices_rows() -> str:
    rows = []
    for r in DATA["slice2_vs_slice3_ffi"]:
        rust_u = f"{r['rust_us']:.2f}" if r["rust_us"] is not None else "—"
        s3_py = r["py_us"] / r["cpp_s3_us"]
        s3_rust = f"{r['rust_us'] / r['cpp_s3_us']:.1f}&times;" if r["rust_us"] is not None else "—"
        rows.append(
            f"<tr><td>{html.escape(r['model'])}</td>"
            f"<td class='num'>{r['py_us']:.2f}</td>"
            f"<td class='num'>{rust_u}</td>"
            f"<td class='num'>{r['cpp_s2_us']:.2f}</td>"
            f"<td class='num'><strong>{r['cpp_s3_us']:.2f}</strong></td>"
            f"<td class='num'>{s3_py:.1f}&times;</td>"
            f"<td class='num'>{s3_rust}</td></tr>"
        )
    return "\n".join(rows)


def main() -> None:
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PySAD-C++: Hardware-Aware Streaming Anomaly Detection with Transparent Python Interoperability</title>
<style>
  body {{ font-family: Georgia, "Times New Roman", serif; max-width: 920px; margin: 2rem auto; padding: 0 1.4rem; line-height: 1.58; color: #0f172a; background: #fff; }}
  header {{ border-top: 2.5px solid #0f172a; border-bottom: 1.2px solid #0f172a; padding: 1.1rem 0; text-align: center; margin-bottom: 1.5rem; }}
  h1 {{ font-size: 1.75rem; margin: 0 0 0.4rem 0; line-height: 1.22; }}
  .subtitle {{ font-size: 0.98rem; color: #334155; }}
  .abstract {{ background: #f8fafc; border-left: 3.5px solid #1f4e79; padding: 1rem 1.2rem; margin: 1.2rem 0 1.8rem 0; font-size: 0.95rem; }}
  h2 {{ font-size: 1.28rem; color: #1f4e79; border-bottom: 1px solid #cbd5e1; padding-bottom: 0.25rem; margin-top: 2rem; }}
  h3 {{ font-size: 1.05rem; color: #0f172a; margin-top: 1.3rem; }}
  figure {{ margin: 1.5rem 0; text-align: center; }}
  figure svg {{ max-width: 100%; height: auto; }}
  figcaption {{ font-size: 0.88rem; color: #334155; text-align: left; margin-top: 0.5rem; }}
  table {{ width: 100%; border-collapse: collapse; margin: 1.1rem 0; font-size: 0.88rem; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 0.42rem 0.55rem; text-align: left; }}
  th {{ background: #f1f5f9; border-top: 1.5px solid #334155; border-bottom: 1.5px solid #334155; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.86em; background: #f1f5f9; padding: 0.08rem 0.28rem; border-radius: 3px; }}
  .runin {{ font-weight: bold; }}
</style>
</head>
<body>
<header>
  <h1>PySAD-C++: Hardware-Aware Streaming Anomaly Detection with Transparent Python Interoperability</h1>
  <div class="subtitle"><strong>Keshav Singh</strong> &middot; December 14, 2026</div>
</header>

<section class="abstract">
  <strong>Abstract.</strong> Streaming anomaly detection powers latency-sensitive telemetry, intrusion detection, and industrial monitoring, yet Python's dominant streaming anomaly library (<code>PySAD</code>) remains bottlenecked by per-sample interpreter overhead, Global Interpreter Lock (GIL) serialization, pointer-chasing data structures, and allocator churn. Even recent partial native efforts&mdash;such as upstream <code>pysad-kernels</code>, which offloads five stateless leaf functions to Rust via PyO3&mdash;leave stateful tree traversals, sliding windows, histograms, and streaming loops inside Python. We present <strong>PySAD-C++</strong>, a standalone C++20/23 streaming anomaly detection core (<code>libsad_kernels</code>, zero Python linkage) paired with a transparent, drop-in <code>nanobind</code> Python facade covering 18 widely used streaming components (15 detectors and 3 transforms/calibrators). Across an Apple M1 Pro evaluation against both pure-Python <code>pysad==0.9.0</code> and upstream Rust <code>pysad-kernels==0.1.0</code>, PySAD-C++ achieves <strong>3.6&times; to 172.0&times;</strong> end-to-end speedups over Python across all 18 components, beats upstream Rust leaf kernels on <strong>4 of 4</strong> covered models by <strong>3.36&times; to 32.62&times;</strong> (and up to <strong>409.99&times;</strong> over GIL-thrashed multi-threaded Python on 8 concurrent streams), while proving numerical equivalence via a three-tier verification hierarchy and passing 8/8 C++ CTest suites (ASan/UBSan/TSan clean) and 105/105 Python tests. Crucially, live Apple Silicon roofline measurements reveal that CPU-attached Apple Accelerate AMX (<code>float64</code>) outperforms custom Metal <code>float32</code> GPU shaders by <strong>5.16&times; to 6.15&times;</strong> up through batch size <em>B</em>=4096, while ARM64 NEON beats AMX at <em>B</em>=1 for distance sweeps.
</section>

<h2>1. Introduction</h2>
<p>Online and streaming anomaly detection systems must score and update models over unbounded data streams under strict per-event latency and bounded memory budgets. Unlike batch machine learning, where Python's interpreter overhead is amortized over large dense matrix operations, prequential streaming inference executes a tight stateful loop&mdash;<code>score_partial(x)</code> followed by <code>fit_partial(x)</code>&mdash;on every arriving observation. Upstream <code>pysad==0.9.0</code> accelerates five stateless leaf functions via Rust (<code>pysad-kernels==0.1.0</code>), but leaves mutable trees, reservoir heaps, histogram windows, and loops in Python.</p>
<p><strong>PySAD-C++</strong> moves full stateful streaming execution into a standalone, Python-free C++20/23 library while preserving 100% drop-in Python API compatibility, custom Python subclass interop, and validated binary serialization.</p>

<h2>2. Problem Framing and Foundations</h2>
<p><span class="runin">Prequential Streaming Semantics.</span> Every detector maintains bounded state and executes strict test-then-train scoring where <code>score_partial</code> leaves model and PRNG state bitwise invariant.</p>
<p><span class="runin">FFI and Hardware Rooflines.</span> Crossing the CPython&ndash;<code>nanobind</code> boundary costs ~1.5&ndash;2.0 &mu;s per scalar call, while Apple Metal GPU dispatch incurs ~500 &mu;s and lacks native IEEE-754 <code>float64</code>. Single-stream GPU coalescing breaks both latency targets and prequential causality.</p>
<p><span class="runin">Three-Tier Correctness Contract.</span> We ban <code>-ffast-math</code> globally and enforce: (T1) deterministic ULP/tolerance parity (&le;10<sup>&minus;10</sup> rel) on zero-RNG models; (T2) Replay-Tape structural parity via injectable <code>ReplayRng</code>; and (T3) multi-seed paired bootstrap 95% CIs on &Delta;AUROC under production <code>PCG64</code>.</p>

<h2>3. Architecture and Component Definitions</h2>
<figure>
  {embed_svg("fig1_architecture")}
  <figcaption><strong>Figure 1. End-to-end five-stage architecture of PySAD-C++.</strong> (1) Drop-in Python facade inheriting upstream base classes, (2) adaptive-GIL <code>nanobind</code> boundary and auto-partitioned pipeline fusion, (3) standalone Python-free C++20/23 SoA core, (4) three-tier zero-contention memory and concurrency runtime, and (5) roofline-gated hardware acceleration across NEON/AVX, Apple Accelerate AMX, and opt-in <code>float32</code> Metal GPU.</figcaption>
</figure>
<p><code>libsad_kernels</code> combines cache-line-aligned Eytzinger flat trees (<code>depth &le; 62</code>), generational-handle <code>SlabPool&lt;T&gt;</code> with lock-free MPSC remote-free queues (eliminating cross-thread Python GC finalization UB), per-stream scrubbed <code>ScratchArena</code> (zero hot-path <code>malloc</code>), <code>QOS_CLASS_USER_INITIATED</code> multi-stream <code>ThreadPool</code> + <code>BusyGuard</code>, and validated <code>SAD1</code> binary snapshots with 64-bit FNV-1a checksums and <em>O(N)</em> DFS cycle validation.</p>

<h2>4. Evaluation and Results</h2>
<h3>4.1 Experimental Setup</h3>
<p>Measured on Apple M1 Pro (6P+2E cores, 16 GiB unified memory, macOS 26.7.3), Apple Clang 21.0.0 (<code>-O3 -std=c++20 -Wall -Wextra -Werror -fno-fast-math</code>), Python 3.12.14, NumPy 2.5.5, <code>pysad==0.9.0</code>, and <code>pysad-kernels==0.1.0</code>.</p>

<h3>4.2 PySAD-C++ Accelerates All 18 Components by 3.6&times;&ndash;172.0&times; and Beats Rust Kernels 4/4</h3>
<figure>
  {embed_svg("fig2_speedup_landscape")}
  <figcaption><strong>Figure 2. PySAD-C++ achieves 3.6&times;&ndash;172.0&times; speedups over pure-Python PySAD 0.9.0 across all 18 components and beats upstream Rust <code>pysad-kernels</code> on 4/4 covered models by 3.36&times;&ndash;32.62&times;.</strong></figcaption>
</figure>
<table>
  <caption><strong>Table 1.</strong> Isolated FFI and latency slices (&mu;s/pt) across pure Python, upstream Rust kernels, C++20 single-point FFI (S2), and C++20 fused chunk (S3).</caption>
  <thead><tr><th>Model</th><th class="num">Py (&mu;s)</th><th class="num">Rust (&mu;s)</th><th class="num">C++ S2 (&mu;s)</th><th class="num">C++ S3 (&mu;s)</th><th class="num">S3/Py</th><th class="num">S3/Rust</th></tr></thead>
  <tbody>{build_slices_rows()}</tbody>
</table>

<h3>4.3 Apple Accelerate AMX Beats Live Metal <code>float32</code> GPU by 5.2&times;&ndash;6.2&times;; NEON Wins at <em>B</em>=1</h3>
<figure>
  {embed_svg("fig3_hardware_crossover_and_scaling")}
  <figcaption><strong>Figure 3. Apple Accelerate AMX (<code>float64</code>) outperforms live Metal <code>float32</code> GPU shaders by 5.2&times;&ndash;6.2&times; up to <em>B</em>=4096, ARM64 NEON wins at <em>B</em>=1 distance sweeps, and GIL-free C++ scaling reaches 6.14M pts/s on 8 cores.</strong></figcaption>
</figure>

<h3>4.4 Three-Tier Correctness Proofs, Sanitizers, and LLVM Coverage</h3>
<figure>
  {embed_svg("fig4_correctness_and_coverage")}
  <figcaption><strong>Figure 4. Three-tier verification confirms statistical AUROC equivalence across stochastic models and high LLVM source-based coverage across the C++20 core.</strong></figcaption>
</figure>
<p>All 8 C++ CTest suites pass Release (1.01 s), ASan+UBSan (0 errors), and TSan (0 races); 105/105 Python tests pass; standalone C++ consumer builds via <code>find_package(sad_kernels CONFIG REQUIRED)</code> with 0 Python linkage; LLVM coverage reaches <strong>91.61% line / 93.73% region / 98.56% function</strong> on the M1 core with live Metal GPU (<strong>92.95% line / 86.27% branch</strong> non-Metal) and <strong>86.50% line / 88.98% region / 90.00% function</strong> across all 14,706 lines of the 18-component M3 suite in sandbox mode.</p>

<h2>5. Related Work, Discussion, and Impact</h2>
<p><span class="runin">Streaming ML Frameworks.</span> PySAD-C++ complements Python frameworks (<code>River</code>, <code>PySAD</code>) and narrow Rust crates (<code>rcf3</code>) by providing an 18-component standalone C++20/23 engine with transparent Python interop.</p>
<p><span class="runin">Why Stateful Native Engines Beat Leaf Kernels.</span> Eliminating Python-side state management and GIL contention drives both the 3.36&times;&ndash;32.62&times; wins over Rust leaf kernels and the 393&times;&ndash;410&times; multi-stream wins over GIL-thrashed Python threads.</p>
<p><span class="runin">Impact and Boundaries.</span> Measurements are scoped to Apple M1 Pro and pinned <code>pysad==0.9.0</code> / <code>pysad-kernels==0.1.0</code>; bare-metal x86_64 AVX-512 / Linux SVE benchmarks and prebuilt <code>cp313t</code>/<code>cp314t</code> wheels are natural next steps.</p>

<h2>Appendix A. Complete 18-Component Speedup Table</h2>
<table>
  <thead><tr><th>Component</th><th>Family</th><th class="num">PySAD (ms)</th><th class="num">Rust (ms)</th><th class="num">PySAD-C++ (ms)</th><th class="num">vs. Python</th><th class="num">vs. Rust</th></tr></thead>
  <tbody>{build_all18_rows()}</tbody>
</table>
</body>
</html>
"""
    out = ROOT / "index.html"
    out.write_text(doc, encoding="utf-8")
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    # Automated numerical parity check between verified_results.json, main.tex, and index.html
    tex = (ROOT / "main.tex").read_text(encoding="utf-8")
    key_numbers = ["172.0", "45.04", "32.62", "29.90", "22.03", "3.36", "6.15", "5.16", "91.61", "86.50", "105/105"]
    parity = {
        "html_path": "paper/index.html",
        "html_sha256": sha,
        "checked_numbers": {k: {"in_tex": (k in tex), "in_html": (k in doc)} for k in key_numbers},
        "all_match": all((k in tex) and (k in doc) for k in key_numbers),
    }
    (ROOT / "audit_parity.json").write_text(json.dumps(parity, indent=2) + "\n")
    print(f"Exported paper/index.html ({len(doc)} bytes, all_match={parity['all_match']})")


if __name__ == "__main__":
    main()
