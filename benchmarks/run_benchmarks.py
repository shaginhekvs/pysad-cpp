#!/usr/bin/env python3
"""5-Slice Honest Comparative Benchmarks for pysad-cpp.

Compares 3 systems side-by-side on identical multivariate/univariate datasets:
  1. Pure-Python pysad==0.9.0 (use_rust=False on LODA; _kernels hooks disabled for HST/RRCF)
  2. Upstream Rust pysad-kernels==0.1.0 (LODA use_rust=True; _kernels hooks enabled for HST/RRCF)
  3. C++20 pysad_cpp:
       - Slice 2: Python -> C++ single-point fit_score_partial (exposes exact FFI crossing cost)
       - Slice 3: Python -> C++ fused chunk fit_score(X) (amortizes FFI + SIMD/Accelerate AMX)
       - Slice 4: Multi-stream concurrent scaling (run_multi_stream_fit_score, 8 streams x 4,000 pts)
                  vs Python sequential & Python ThreadPoolExecutor (GIL-bound)

Saves complete JSON results to benchmarks/results_sandbox.json.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pysad
import pysad._kernels as pysad_kernels_hooks
from pysad.models import (
    LODA as PyLODA,
    PEWMA as PyPEWMA,
    ExactStorm as PyExactStorm,
    HalfSpaceTrees as PyHalfSpaceTrees,
    MedianAbsoluteDeviation as PyMAD,
    RobustRandomCutForest as PyRRCF,
)

import pysad_cpp
from pysad_cpp import (
    LODA as CppLODA,
    PEWMA as CppPEWMA,
    ExactStorm as CppExactStorm,
    HalfSpaceTrees as CppHalfSpaceTrees,
    MedianAbsoluteDeviation as CppMAD,
    RobustRandomCutForest as CppRRCF,
    run_multi_stream_fit_score,
)


_SAVED_HOOKS = {
    "loda_neg_log_densities": pysad_kernels_hooks.loda_neg_log_densities,
    "half_space_trees_path": pysad_kernels_hooks.half_space_trees_path,
    "rrcf_route_to_leaf": pysad_kernels_hooks.rrcf_route_to_leaf,
    "rrcf_codisp_sum": pysad_kernels_hooks.rrcf_codisp_sum,
    "streamkm_lloyd": pysad_kernels_hooks.streamkm_lloyd,
}


@contextlib.contextmanager
def pysad_rust_kernels_enabled(enabled: bool):
    """Explicitly toggles upstream pysad._kernels PyO3 hooks with guaranteed restore."""
    try:
        if enabled:
            for k, v in _SAVED_HOOKS.items():
                setattr(pysad_kernels_hooks, k, v)
        else:
            for k in _SAVED_HOOKS:
                setattr(pysad_kernels_hooks, k, None)
        yield
    finally:
        for k, v in _SAVED_HOOKS.items():
            setattr(pysad_kernels_hooks, k, v)


def _sysctl(key: str) -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
    except Exception:
        return "unknown"


def collect_env_info() -> dict[str, Any]:
    try:
        import importlib.metadata as im

        rust_ver = im.version("pysad-kernels")
    except Exception:
        rust_ver = "unavailable"
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_brand": _sysctl("machdep.cpu.brand_string"),
        "logical_cpus": os.cpu_count(),
        "perf_cores": _sysctl("hw.perflevel0.physicalcpu"),
        "eff_cores": _sysctl("hw.perflevel1.physicalcpu"),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pysad_version": getattr(pysad, "__version__", "unknown"),
        "pysad_kernels_version": rust_ver,
        "pysad_cpp_version": getattr(pysad_cpp, "__version__", "unknown"),
        "active_simd_mode": str(pysad_cpp.active_simd_mode()),
        "metal_available": bool(pysad_cpp.metal_available()),
        "metal_device": pysad_cpp.metal_device_name(),
    }


def measure_partial_stream(
    model_factory: Callable[[], Any],
    warmup_items: list[Any],
    measure_items: list[Any],
    *,
    rust_hooks: bool | None = None,
) -> dict[str, float]:
    """Measures single-point fit_score_partial latency quantiles (us/pt) + tight-loop throughput."""
    ctx = (
        pysad_rust_kernels_enabled(rust_hooks)
        if rust_hooks is not None
        else contextlib.nullcontext()
    )
    with ctx:
        # 1. Per-point latency quantiles
        model = model_factory()
        for item in warmup_items:
            model.fit_score_partial(item)

        n = len(measure_items)
        lat_ns = np.empty(n, dtype=np.float64)
        pc_ns = time.perf_counter_ns
        fsp = model.fit_score_partial
        sink = 0.0
        for i in range(n):
            t0 = pc_ns()
            sink += float(fsp(measure_items[i]))
            t1 = pc_ns()
            lat_ns[i] = float(t1 - t0)

        # 2. Tight-loop throughput (no per-point clock overhead)
        model2 = model_factory()
        for item in warmup_items:
            model2.fit_score_partial(item)
        fsp2 = model2.fit_score_partial
        t0 = time.perf_counter()
        for item in measure_items:
            sink += float(fsp2(item))
        dt = time.perf_counter() - t0

    lat_us = lat_ns / 1e3
    return {
        "n_pts": n,
        "p50_us": float(np.percentile(lat_us, 50)),
        "p95_us": float(np.percentile(lat_us, 95)),
        "p99_us": float(np.percentile(lat_us, 99)),
        "mean_us": float((dt * 1e6) / n),
        "throughput_pts_s": float(n / dt),
        "elapsed_ms": float(dt * 1e3),
        "_sink": sink,
    }


def measure_batch_stream(
    model_factory: Callable[[], Any],
    warmup_X: np.ndarray,
    measure_X: np.ndarray,
    *,
    rust_hooks: bool | None = None,
    repeats: int = 3,
) -> dict[str, float]:
    """Measures fused batch fit_score(X) amortized latency (us/pt) and throughput (pts/sec)."""
    ctx = (
        pysad_rust_kernels_enabled(rust_hooks)
        if rust_hooks is not None
        else contextlib.nullcontext()
    )
    n = int(measure_X.shape[0])
    times: list[float] = []
    sink = 0.0
    with ctx:
        for _ in range(repeats):
            model = model_factory()
            model.fit(warmup_X)
            t0 = time.perf_counter()
            scores = model.fit_score(measure_X)
            dt = time.perf_counter() - t0
            times.append(dt)
            sink += float(scores[-1])

    med_dt = float(np.median(times))
    return {
        "n_pts": n,
        "mean_us": float((med_dt * 1e6) / n),
        "throughput_pts_s": float(n / med_dt),
        "elapsed_ms": float(med_dt * 1e3),
        "repeats": repeats,
        "_sink": sink,
    }


def run_single_stream_benchmarks() -> list[dict[str, Any]]:
    rng = np.random.RandomState(42)

    X16 = np.ascontiguousarray(rng.randn(6000, 16), dtype=np.float64)
    X8 = np.ascontiguousarray(rng.randn(2500, 8), dtype=np.float64)
    X1 = np.ascontiguousarray(rng.randn(11000), dtype=np.float64)

    mins16 = np.full(16, -4.0, dtype=np.float64)
    maxs16 = np.full(16, 4.0, dtype=np.float64)

    specs = [
        {
            "name": "LODA(d=16, cuts=100)",
            "has_rust": True,
            "univariate": False,
            "warmup_n": 512,
            "measure_n": 5000,
            "data": X16,
            "py_factory": lambda: PyLODA(num_bins=10, num_random_cuts=100, window_size=256, random_state=42, use_rust=False),
            "rust_factory": lambda: PyLODA(num_bins=10, num_random_cuts=100, window_size=256, random_state=42, use_rust=True),
            "cpp_factory": lambda: CppLODA(num_bins=10, num_random_cuts=100, window_size=256, random_state=42),
        },
        {
            "name": "HalfSpaceTrees(d=16, T=25, D=15)",
            "has_rust": True,
            "univariate": False,
            "warmup_n": 500,
            "measure_n": 2000,
            "data": X16,
            "py_factory": lambda: PyHalfSpaceTrees(mins16, maxs16, window_size=250, num_trees=25, max_depth=15, random_state=42),
            "rust_factory": lambda: PyHalfSpaceTrees(mins16, maxs16, window_size=250, num_trees=25, max_depth=15, random_state=42),
            "cpp_factory": lambda: CppHalfSpaceTrees(mins16, maxs16, window_size=250, num_trees=25, max_depth=15, random_state=42),
        },
        {
            "name": "RRCF(d=8, trees=50, size=128)",
            "has_rust": True,
            "univariate": False,
            "warmup_n": 200,
            "measure_n": 2000,
            "data": X8,
            "py_factory": lambda: PyRRCF(num_trees=50, shingle_size=1, tree_size=128, time_decay=0.0, random_state=42),
            "rust_factory": lambda: PyRRCF(num_trees=50, shingle_size=1, tree_size=128, time_decay=0.0, random_state=42),
            "cpp_factory": lambda: CppRRCF(num_trees=50, shingle_size=1, tree_size=128, time_decay=0.0, random_state=42),
        },
        {
            "name": "ExactStorm(d=16, window=1000)",
            "has_rust": False,
            "univariate": False,
            "warmup_n": 1200,
            "measure_n": 2000,
            "data": X16,
            "py_factory": lambda: PyExactStorm(window_size=1000, max_radius=None, calibration_size=256, outlier_fraction=0.05),
            "rust_factory": None,
            "cpp_factory": lambda: CppExactStorm(window_size=1000, max_radius=None, calibration_size=256, outlier_fraction=0.05),
        },
        {
            "name": "PEWMA(alpha=0.99, beta=1.0)",
            "has_rust": False,
            "univariate": True,
            "warmup_n": 500,
            "measure_n": 10000,
            "data": X1,
            "py_factory": lambda: PyPEWMA(alpha=0.99, beta=1.0, training_period=14),
            "rust_factory": None,
            "cpp_factory": lambda: CppPEWMA(alpha=0.99, beta=1.0, training_period=14),
        },
        {
            "name": "MAD(window=500)",
            "has_rust": False,
            "univariate": True,
            "warmup_n": 600,
            "measure_n": 10000,
            "data": X1,
            "py_factory": lambda: PyMAD(window_size=500, absolute=True, b=1.4826),
            "rust_factory": None,
            "cpp_factory": lambda: CppMAD(window_size=500, absolute=True, b=1.4826),
        },
    ]

    results: list[dict[str, Any]] = []
    for sp in specs:
        w = sp["warmup_n"]
        m = sp["measure_n"]
        data = sp["data"]
        warmup_X = data[:w]
        measure_X = data[w : w + m]

        if sp["univariate"]:
            warmup_items = [float(v) for v in warmup_X]
            measure_items = [float(v) for v in measure_X]
        else:
            warmup_items = [warmup_X[i] for i in range(w)]
            measure_items = [measure_X[i] for i in range(m)]

        py_part = measure_partial_stream(sp["py_factory"], warmup_items, measure_items, rust_hooks=False)
        py_batch = measure_batch_stream(sp["py_factory"], warmup_X, measure_X, rust_hooks=False, repeats=1 if "RRCF" in sp["name"] else 2)

        rust_part = None
        rust_batch = None
        if sp["has_rust"] and sp["rust_factory"] is not None:
            rust_part = measure_partial_stream(sp["rust_factory"], warmup_items, measure_items, rust_hooks=True)
            rust_batch = measure_batch_stream(sp["rust_factory"], warmup_X, measure_X, rust_hooks=True, repeats=1 if "RRCF" in sp["name"] else 2)

        cpp_s2 = measure_partial_stream(sp["cpp_factory"], warmup_items, measure_items)
        cpp_s3 = measure_batch_stream(sp["cpp_factory"], warmup_X, measure_X, repeats=3)

        # Strip internal _sink before storing
        for d in (py_part, py_batch, rust_part, rust_batch, cpp_s2, cpp_s3):
            if d is not None:
                d.pop("_sink", None)

        entry = {
            "model": sp["name"],
            "warmup_n": w,
            "measure_n": m,
            "has_rust_kernel": sp["has_rust"],
            "pure_python_partial": py_part,
            "pure_python_batch": py_batch,
            "rust_kernels_partial": rust_part,
            "rust_kernels_batch": rust_batch,
            "cpp_slice2_partial": cpp_s2,
            "cpp_slice3_batch": cpp_s3,
            "speedups": {
                "cpp_s2_vs_py_partial": cpp_s2["throughput_pts_s"] / py_part["throughput_pts_s"],
                "cpp_s3_vs_py_partial": cpp_s3["throughput_pts_s"] / py_part["throughput_pts_s"],
                "cpp_s3_vs_py_batch": cpp_s3["throughput_pts_s"] / py_batch["throughput_pts_s"],
                "cpp_s2_vs_rust_partial": (
                    cpp_s2["throughput_pts_s"] / rust_part["throughput_pts_s"]
                    if rust_part is not None
                    else None
                ),
                "cpp_s3_vs_rust_batch": (
                    cpp_s3["throughput_pts_s"] / rust_batch["throughput_pts_s"]
                    if rust_batch is not None
                    else None
                ),
                "cpp_s3_vs_cpp_s2_ffi_amort": cpp_s3["throughput_pts_s"] / cpp_s2["throughput_pts_s"],
            },
        }
        results.append(entry)

    return results


def run_multi_stream_slice4() -> list[dict[str, Any]]:
    """Slice 4: 8 independent streams x 4,000 pts = 32,000 total pts."""
    num_streams = 8
    pts_per_stream = 4000
    total_pts = num_streams * pts_per_stream
    d = 16
    rng = np.random.RandomState(2026)
    streams = [np.ascontiguousarray(rng.randn(pts_per_stream, d), dtype=np.float64) for _ in range(num_streams)]
    mins16 = np.full(d, -4.0, dtype=np.float64)
    maxs16 = np.full(d, 4.0, dtype=np.float64)

    workloads = [
        {
            "name": "LODA(d=16, cuts=100)",
            "py_factory": lambda s: PyLODA(num_bins=10, num_random_cuts=100, window_size=256, random_state=42 + s, use_rust=False),
            "rust_factory": lambda s: PyLODA(num_bins=10, num_random_cuts=100, window_size=256, random_state=42 + s, use_rust=True),
            "cpp_factory": lambda s: CppLODA(num_bins=10, num_random_cuts=100, window_size=256, random_state=42 + s),
        },
        {
            "name": "HalfSpaceTrees(d=16, T=25, D=15)",
            "py_factory": lambda s: PyHalfSpaceTrees(mins16, maxs16, window_size=250, num_trees=25, max_depth=15, random_state=42 + s),
            "rust_factory": lambda s: PyHalfSpaceTrees(mins16, maxs16, window_size=250, num_trees=25, max_depth=15, random_state=42 + s),
            "cpp_factory": lambda s: CppHalfSpaceTrees(mins16, maxs16, window_size=250, num_trees=25, max_depth=15, random_state=42 + s),
        },
    ]

    out_list: list[dict[str, Any]] = []
    for wl in workloads:
        # 1. Pure-Python sequential
        with pysad_rust_kernels_enabled(False):
            py_models = [wl["py_factory"](s) for s in range(num_streams)]
            t0 = time.perf_counter()
            py_seq_res = [py_models[s].fit_score(streams[s]) for s in range(num_streams)]
            py_seq_dt = time.perf_counter() - t0
            _ = float(py_seq_res[-1][-1])

        # 2. Pure-Python ThreadPoolExecutor (8 workers, GIL-bound)
        with pysad_rust_kernels_enabled(False):
            py_models_tp = [wl["py_factory"](s) for s in range(num_streams)]
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=num_streams) as ex:
                py_tp_res = list(ex.map(lambda idx: py_models_tp[idx].fit_score(streams[idx]), range(num_streams)))
            py_tp_dt = time.perf_counter() - t0
            _ = float(py_tp_res[-1][-1])

        # 3. Upstream Rust pysad-kernels ThreadPoolExecutor (8 workers)
        with pysad_rust_kernels_enabled(True):
            rust_models_tp = [wl["rust_factory"](s) for s in range(num_streams)]
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=num_streams) as ex:
                rust_tp_res = list(ex.map(lambda idx: rust_models_tp[idx].fit_score(streams[idx]), range(num_streams)))
            rust_tp_dt = time.perf_counter() - t0
            _ = float(rust_tp_res[-1][-1])

        # 4. C++ sequential fit_score
        cpp_seq_times: list[float] = []
        for _ in range(3):
            cpp_models_seq = [wl["cpp_factory"](s) for s in range(num_streams)]
            t0 = time.perf_counter()
            cpp_seq_res = [cpp_models_seq[s].fit_score(streams[s]) for s in range(num_streams)]
            cpp_seq_times.append(time.perf_counter() - t0)
            _ = float(cpp_seq_res[-1][-1])
        cpp_seq_dt = float(np.median(cpp_seq_times))

        # 5. C++ run_multi_stream_fit_score (GIL-free C++ ThreadPool)
        cpp_par_times: list[float] = []
        for _ in range(3):
            cpp_models_par = [wl["cpp_factory"](s) for s in range(num_streams)]
            t0 = time.perf_counter()
            cpp_par_res = run_multi_stream_fit_score(cpp_models_par, streams)
            cpp_par_times.append(time.perf_counter() - t0)
            _ = float(cpp_par_res[-1][-1])
        cpp_par_dt = float(np.median(cpp_par_times))

        out_list.append(
            {
                "workload": wl["name"],
                "num_streams": num_streams,
                "pts_per_stream": pts_per_stream,
                "total_pts": total_pts,
                "pure_python_seq": {
                    "elapsed_ms": py_seq_dt * 1e3,
                    "throughput_pts_s": total_pts / py_seq_dt,
                },
                "pure_python_threadpool_8": {
                    "elapsed_ms": py_tp_dt * 1e3,
                    "throughput_pts_s": total_pts / py_tp_dt,
                    "scaling_vs_py_seq": py_seq_dt / py_tp_dt,
                },
                "rust_kernels_threadpool_8": {
                    "elapsed_ms": rust_tp_dt * 1e3,
                    "throughput_pts_s": total_pts / rust_tp_dt,
                    "speedup_vs_py_seq": py_seq_dt / rust_tp_dt,
                },
                "cpp_seq": {
                    "elapsed_ms": cpp_seq_dt * 1e3,
                    "throughput_pts_s": total_pts / cpp_seq_dt,
                    "speedup_vs_py_seq": py_seq_dt / cpp_seq_dt,
                },
                "cpp_multi_stream_pool": {
                    "elapsed_ms": cpp_par_dt * 1e3,
                    "throughput_pts_s": total_pts / cpp_par_dt,
                    "scaling_vs_cpp_seq": cpp_seq_dt / cpp_par_dt,
                    "speedup_vs_py_seq": py_seq_dt / cpp_par_dt,
                    "speedup_vs_py_threadpool": py_tp_dt / cpp_par_dt,
                    "speedup_vs_rust_threadpool": rust_tp_dt / cpp_par_dt,
                },
            }
        )
    return out_list


def print_tables(env: dict[str, Any], s23: list[dict[str, Any]], s4: list[dict[str, Any]]) -> None:
    print("=" * 124)
    print("ENVIRONMENT")
    print("=" * 124)
    for k, v in env.items():
        print(f"  {k:24s}: {v}")

    print("\n" + "=" * 124)
    print("SLICE 2: Single-Point fit_score_partial (Pure Python vs Rust pysad-kernels vs C++20 1-pt FFI)")
    print("=" * 124)
    hdr = (
        f"{'Model':34s} {'System':16s} {'N':>6s} {'p50(us)':>9s} {'p95(us)':>9s} "
        f"{'p99(us)':>9s} {'mean(us)':>9s} {'Thru/s':>12s} {'vs Py':>8s} {'vs Rust':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in s23:
        py = r["pure_python_partial"]
        ru = r["rust_kernels_partial"]
        c2 = r["cpp_slice2_partial"]
        sp = r["speedups"]
        print(
            f"{r['model']:34s} {'Pure Python':16s} {py['n_pts']:6d} {py['p50_us']:9.2f} "
            f"{py['p95_us']:9.2f} {py['p99_us']:9.2f} {py['mean_us']:9.2f} {py['throughput_pts_s']:12,.0f} "
            f"{'1.00x':>8s} {'-':>8s}"
        )
        if ru is not None:
            ru_vs_py = ru["throughput_pts_s"] / py["throughput_pts_s"]
            print(
                f"{'':34s} {'Rust kernels':16s} {ru['n_pts']:6d} {ru['p50_us']:9.2f} "
                f"{ru['p95_us']:9.2f} {ru['p99_us']:9.2f} {ru['mean_us']:9.2f} {ru['throughput_pts_s']:12,.0f} "
                f"{ru_vs_py:7.2f}x {'1.00x':>8s}"
            )
        else:
            print(f"{'':34s} {'Rust kernels':16s} {'N/A (no upstream Rust kernel)':>70s}")
        vs_ru = f"{sp['cpp_s2_vs_rust_partial']:7.2f}x" if sp["cpp_s2_vs_rust_partial"] is not None else "N/A"
        print(
            f"{'':34s} {'C++20 (Slice 2)':16s} {c2['n_pts']:6d} {c2['p50_us']:9.2f} "
            f"{c2['p95_us']:9.2f} {c2['p99_us']:9.2f} {c2['mean_us']:9.2f} {c2['throughput_pts_s']:12,.0f} "
            f"{sp['cpp_s2_vs_py_partial']:7.2f}x {vs_ru:>8s}"
        )
        print("-" * len(hdr))

    print("\n" + "=" * 124)
    print("SLICE 3: Fused Batch fit_score(X) (Pure Python vs Rust pysad-kernels vs C++20 Fused Chunk)")
    print("=" * 124)
    hdr3 = (
        f"{'Model':34s} {'N':>6s} {'Py(us/pt)':>10s} {'Rust(us/pt)':>11s} {'C++S2(us)':>10s} "
        f"{'C++S3(us)':>10s} {'C++S3 Thru/s':>13s} {'S3 vs Py':>9s} {'S3 vs Rust':>10s} {'S3 vs S2':>9s}"
    )
    print(hdr3)
    print("-" * len(hdr3))
    for r in s23:
        pyb = r["pure_python_batch"]
        rub = r["rust_kernels_batch"]
        c2 = r["cpp_slice2_partial"]
        c3 = r["cpp_slice3_batch"]
        sp = r["speedups"]
        ru_us = f"{rub['mean_us']:11.2f}" if rub is not None else f"{'N/A':>11s}"
        vs_ru = f"{sp['cpp_s3_vs_rust_batch']:9.2f}x" if sp["cpp_s3_vs_rust_batch"] is not None else f"{'N/A':>10s}"
        print(
            f"{r['model']:34s} {c3['n_pts']:6d} {pyb['mean_us']:10.2f} {ru_us} "
            f"{c2['mean_us']:10.2f} {c3['mean_us']:10.2f} {c3['throughput_pts_s']:13,.0f} "
            f"{sp['cpp_s3_vs_py_batch']:8.2f}x {vs_ru} {sp['cpp_s3_vs_cpp_s2_ffi_amort']:8.2f}x"
        )

    print("\n" + "=" * 124)
    print("SLICE 4: Multi-Stream Concurrent Scaling (8 streams x 4,000 pts = 32,000 pts, d=16)")
    print("=" * 124)
    hdr4 = (
        f"{'Workload':34s} {'Mode':28s} {'Elapsed(ms)':>12s} {'Thru(pts/s)':>14s} "
        f"{'vs Py Seq':>10s} {'vs Rust TP':>11s}"
    )
    print(hdr4)
    print("-" * len(hdr4))
    for r in s4:
        py_s = r["pure_python_seq"]
        py_t = r["pure_python_threadpool_8"]
        ru_t = r["rust_kernels_threadpool_8"]
        c_s = r["cpp_seq"]
        c_p = r["cpp_multi_stream_pool"]
        print(f"{r['workload']:34s} {'Pure Python sequential':28s} {py_s['elapsed_ms']:12.2f} {py_s['throughput_pts_s']:14,.0f} {'1.00x':>10s} {'-':>11s}")
        print(f"{'':34s} {'Pure Python ThreadPool(8)':28s} {py_t['elapsed_ms']:12.2f} {py_t['throughput_pts_s']:14,.0f} {py_t['scaling_vs_py_seq']:9.2f}x {'-':>11s}")
        print(f"{'':34s} {'Rust kernels ThreadPool(8)':28s} {ru_t['elapsed_ms']:12.2f} {ru_t['throughput_pts_s']:14,.0f} {ru_t['speedup_vs_py_seq']:9.2f}x {'1.00x':>11s}")
        print(f"{'':34s} {'C++20 sequential fit_score':28s} {c_s['elapsed_ms']:12.2f} {c_s['throughput_pts_s']:14,.0f} {c_s['speedup_vs_py_seq']:9.2f}x {ru_t['elapsed_ms']/c_s['elapsed_ms']:10.2f}x")
        print(f"{'':34s} {'C++20 run_multi_stream (8)':28s} {c_p['elapsed_ms']:12.2f} {c_p['throughput_pts_s']:14,.0f} {c_p['speedup_vs_py_seq']:9.2f}x {c_p['speedup_vs_rust_threadpool']:10.2f}x")
        print(f"{'':34s}   -> C++ multi-stream scaling vs C++ seq: {c_p['scaling_vs_cpp_seq']:.2f}x | vs Py ThreadPool: {c_p['speedup_vs_py_threadpool']:.2f}x")
        print("-" * len(hdr4))


def main() -> int:
    env = collect_env_info()
    s23 = run_single_stream_benchmarks()
    s4 = run_multi_stream_slice4()
    print_tables(env, s23, s4)

    out_path = Path(__file__).resolve().parent / "results_sandbox.json"
    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": env,
        "slices_2_and_3": s23,
        "slice_4_multi_stream": s4,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved JSON benchmark results to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
