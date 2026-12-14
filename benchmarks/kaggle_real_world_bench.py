#!/usr/bin/env python3
"""Real-world Kaggle & PySAD benchmark: pure-Python pysad==0.9.0 vs pysad_cpp.

Measures accuracy (AUROC, AUPRC, F1), training time (fit_partial), inference time
(score_partial), per-sample latency (mean/p50/p95/p99), and fused fit_score time
across 4 real-world datasets:
  1. Kaggle Credit Card Fraud Detection (creditcard/creditcard.arff, OpenML 1597)
  2. NAB / Kaggle NYC Taxi Demand (nab/realKnownCause/nyc_taxi.csv)
  3. PySAD Official Quickstart Cardio (cardio.mat, ODDS)
  4. KDD Cup 99 HTTP Network Intrusion (kddcup99/http.csv)
"""

from __future__ import annotations

import json
import os
import pathlib
import time
from typing import Any, Callable

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

import pysad.models as py_models
from pysad.transform.preprocessing import OneShotSTL as PyOneShotSTL
from pysad.utils import Data

import pysad_cpp as cpp

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / ".data_cache"
OUT_JSON = pathlib.Path(__file__).resolve().parent / "kaggle_real_world_results.json"


def compute_accuracy(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(scores)
    y_v = y[mask]
    s_v = scores[mask]
    if len(np.unique(y_v)) < 2:
        return {"auroc": float("nan"), "auprc": float("nan"), "f1": float("nan")}
    auroc = float(roc_auc_score(y_v, s_v))
    auprc = float(average_precision_score(y_v, s_v))
    # Threshold at the true anomaly-rate quantile (standard streaming top-k F1)
    q = 1.0 - float(np.mean(y_v))
    thresh = float(np.quantile(s_v, q))
    preds = (s_v >= thresh).astype(np.int64)
    f1 = float(f1_score(y_v, preds, zero_division=0))
    return {"auroc": auroc, "auprc": auprc, "f1": f1}


def run_streaming_model(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    *,
    is_univariate_scalar: bool = False,
    is_oneshot_stl: bool = False,
) -> dict[str, Any]:
    """Run strict prequential score_partial -> fit_partial with separate timing."""
    n = len(X)
    scores = np.empty(n, dtype=np.float64)
    infer_ns = np.empty(n, dtype=np.int64)
    train_ns = np.empty(n, dtype=np.int64)
    e2e_ns = np.empty(n, dtype=np.int64)

    t_wall0 = time.perf_counter_ns()
    if is_oneshot_stl:
        for i in range(n):
            xi = X[i]
            t0 = time.perf_counter_ns()
            res = model.fit_transform_partial(xi)
            t1 = time.perf_counter_ns()
            arr = np.asarray(res, dtype=np.float64).ravel()
            scores[i] = abs(float(arr[-1]))
            dt = t1 - t0
            infer_ns[i] = dt // 2
            train_ns[i] = dt - (dt // 2)
            e2e_ns[i] = dt
    else:
        for i in range(n):
            x = X[i] if not is_univariate_scalar else X[i : i + 1, 0]
            t0 = time.perf_counter_ns()
            s = model.score_partial(x)
            t1 = time.perf_counter_ns()
            model.fit_partial(x)
            t2 = time.perf_counter_ns()
            scores[i] = float(s)
            infer_ns[i] = t1 - t0
            train_ns[i] = t2 - t1
            e2e_ns[i] = t2 - t0
    t_wall1 = time.perf_counter_ns()

    acc = compute_accuracy(y, scores)
    return {
        "n_points": n,
        "accuracy": acc,
        "wall_ms": (t_wall1 - t_wall0) / 1e6,
        "train_total_ms": float(np.sum(train_ns)) / 1e6,
        "infer_total_ms": float(np.sum(infer_ns)) / 1e6,
        "train_mean_us": float(np.mean(train_ns)) / 1e3,
        "infer_mean_us": float(np.mean(infer_ns)) / 1e3,
        "e2e_mean_us": float(np.mean(e2e_ns)) / 1e3,
        "e2e_p50_us": float(np.percentile(e2e_ns, 50)) / 1e3,
        "e2e_p95_us": float(np.percentile(e2e_ns, 95)) / 1e3,
        "e2e_p99_us": float(np.percentile(e2e_ns, 99)) / 1e3,
        "throughput_pts_s": n / ((t_wall1 - t_wall0) / 1e9),
    }


def run_cpp_fused(
    model_factory: Callable[[], Any],
    X: np.ndarray,
    y: np.ndarray,
    *,
    is_oneshot_stl: bool = False,
) -> dict[str, Any]:
    """Run C++ fused batch/chunk API (fit_score or transform_batch) for peak native throughput."""
    m = model_factory()
    n = len(X)
    t0 = time.perf_counter_ns()
    if is_oneshot_stl:
        if hasattr(m, "fit_transform_batch"):
            out = m.fit_transform_batch(X[:, 0])
        elif hasattr(m, "fit_transform"):
            out = m.fit_transform(X)
        else:
            out = np.array([np.asarray(m.fit_transform_partial(X[i])).ravel()[-1] for i in range(n)])
        arr = np.asarray(out, dtype=np.float64)
        scores = np.abs(arr[:, -1]) if arr.ndim == 2 else np.abs(arr.ravel())
    else:
        scores = np.asarray(m.fit_score(X), dtype=np.float64)
    t1 = time.perf_counter_ns()
    wall_ms = (t1 - t0) / 1e6
    return {
        "n_points": n,
        "accuracy": compute_accuracy(y, scores),
        "wall_ms": wall_ms,
        "e2e_mean_us": (t1 - t0) / 1e3 / n,
        "throughput_pts_s": n / ((t1 - t0) / 1e9),
    }


def load_datasets() -> dict[str, tuple[np.ndarray, np.ndarray, str]]:
    d = Data(str(DATA_DIR))
    datasets: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}

    # 1. Kaggle Credit Card Fraud (ULB, OpenML 1597) — first 15,000 chronological transactions
    X_cc, y_cc = d.get_data("creditcard/creditcard.arff", download=False)
    n_cc = 15000
    X_cc = np.ascontiguousarray(X_cc[:n_cc], dtype=np.float64)
    y_cc = np.asarray(y_cc[:n_cc], dtype=np.int64)
    mins, maxes = X_cc.min(axis=0), X_cc.max(axis=0)
    X_cc = (X_cc - mins) / np.where(maxes > mins, maxes - mins, 1.0)
    datasets["kaggle_creditcard_15k"] = (
        X_cc,
        y_cc,
        f"Kaggle Credit Card Fraud (first {n_cc:,} chronological txns, {X_cc.shape[1]} feats, {int(y_cc.sum())} frauds)",
    )

    # 2. NAB / Kaggle NYC Taxi Demand — full 10,320 chronological points
    X_tx, y_tx = d.get_data("nab/realKnownCause/nyc_taxi.csv", download=False)
    X_tx = np.ascontiguousarray(X_tx, dtype=np.float64)
    y_tx = np.asarray(y_tx, dtype=np.int64)
    datasets["nab_nyc_taxi_10k"] = (
        X_tx,
        y_tx,
        f"NAB / Kaggle NYC Taxi ({len(X_tx):,} half-hourly pts, 1 feat, {int(y_tx.sum())} anomaly pts)",
    )

    # 3. PySAD Quickstart Cardio (ODDS) — full 1,831 patients, standard get_stream(random_state=42, scale=True)
    X_ca, y_ca = d.get_stream("cardio.mat", random_state=42, scale=True, download=False)
    X_ca = np.ascontiguousarray(X_ca, dtype=np.float64)
    y_ca = np.asarray(y_ca, dtype=np.int64)
    datasets["pysad_cardio_full"] = (
        X_ca,
        y_ca,
        f"PySAD Quickstart Cardio ({len(X_ca):,} patients, {X_ca.shape[1]} feats, {int(y_ca.sum())} anomalies)",
    )

    # 4. KDD Cup 99 HTTP Intrusion — 15,000 stream points (shuffled + scaled via get_stream so attacks are distributed)
    X_kdd, y_kdd = d.get_stream("kddcup99/http.csv", random_state=42, max_points=15000, scale=True, download=False)
    X_kdd = np.ascontiguousarray(X_kdd, dtype=np.float64)
    y_kdd = np.asarray(y_kdd, dtype=np.int64)
    datasets["kddcup99_http_15k"] = (
        X_kdd,
        y_kdd,
        f"KDD Cup 99 HTTP Intrusion ({len(X_kdd):,} connections, {X_kdd.shape[1]} feats, {int(y_kdd.sum())} attacks)",
    )

    return datasets


def build_experiments(datasets: dict[str, tuple[np.ndarray, np.ndarray, str]]) -> list[dict[str, Any]]:
    exps: list[dict[str, Any]] = []

    # --- 1. Kaggle Credit Card Fraud (15,000 x 30) ---
    X_cc, _, _ = datasets["kaggle_creditcard_15k"]
    fmin_cc = X_cc.min(axis=0)
    fmax_cc = X_cc.max(axis=0)
    exps.extend([
        {
            "dataset": "kaggle_creditcard_15k",
            "model": "LODA",
            "py": lambda: py_models.LODA(num_bins=10, num_random_cuts=100, window_size=256, random_state=42),
            "cpp": lambda: cpp.LODA(num_bins=10, num_random_cuts=100, window_size=256, random_state=42),
        },
        {
            "dataset": "kaggle_creditcard_15k",
            "model": "HalfSpaceTrees",
            "py": lambda: py_models.HalfSpaceTrees(fmin_cc, fmax_cc, window_size=250, num_trees=25, max_depth=15, random_state=42),
            "cpp": lambda: cpp.HalfSpaceTrees(fmin_cc, fmax_cc, window_size=250, num_trees=25, max_depth=15, random_state=42),
        },
        {
            "dataset": "kaggle_creditcard_15k",
            "model": "RSHash",
            "py": lambda: py_models.RSHash(fmin_cc, fmax_cc, decay=0.015, num_components=100, num_hash_fns=1, hash_range=10000, random_state=42),
            "cpp": lambda: cpp.RSHash(fmin_cc, fmax_cc, decay=0.015, num_components=100, num_hash_fns=1, hash_range=10000, random_state=42),
        },
        {
            "dataset": "kaggle_creditcard_15k",
            "model": "xStream",
            "py": lambda: py_models.xStream(num_components=50, n_chains=50, depth=15, window_size=256, random_state=42),
            "cpp": lambda: cpp.xStream(num_components=50, n_chains=50, depth=15, window_size=256, random_state=42),
        },
    ])

    # --- 2. NAB / Kaggle NYC Taxi Demand (10,320 x 1) ---
    X_tx, _, _ = datasets["nab_nyc_taxi_10k"]
    fmin_tx = X_tx.min(axis=0)
    fmax_tx = X_tx.max(axis=0)
    exps.extend([
        {
            "dataset": "nab_nyc_taxi_10k",
            "model": "PEWMA",
            "py": lambda: py_models.PEWMA(alpha=0.99, beta=1.0, training_period=48),
            "cpp": lambda: cpp.PEWMA(alpha=0.99, beta=1.0, training_period=48),
        },
        {
            "dataset": "nab_nyc_taxi_10k",
            "model": "MedianAbsoluteDeviation",
            "py": lambda: py_models.MedianAbsoluteDeviation(absolute=True),
            "cpp": lambda: cpp.MedianAbsoluteDeviation(absolute=True),
        },
        {
            "dataset": "nab_nyc_taxi_10k",
            "model": "OneShotSTL",
            "py": lambda: PyOneShotSTL(period=48, lam=1.0, num_init_periods=4, num_iterations=8),
            "cpp": lambda: cpp.OneShotSTL(period=48, lam=1.0, num_init_periods=4, num_iterations=8),
            "is_oneshot_stl": True,
        },
        {
            "dataset": "nab_nyc_taxi_10k",
            "model": "HalfSpaceTrees",
            "py": lambda: py_models.HalfSpaceTrees(fmin_tx, fmax_tx, window_size=250, num_trees=25, max_depth=15, random_state=42),
            "cpp": lambda: cpp.HalfSpaceTrees(fmin_tx, fmax_tx, window_size=250, num_trees=25, max_depth=15, random_state=42),
        },
    ])

    # --- 3. PySAD Official Quickstart Cardio (1,831 x 21) ---
    X_ca, _, _ = datasets["pysad_cardio_full"]
    fmin_ca = X_ca.min(axis=0)
    fmax_ca = X_ca.max(axis=0)
    exps.extend([
        {
            "dataset": "pysad_cardio_full",
            "model": "LODA",
            "py": lambda: py_models.LODA(num_bins=10, num_random_cuts=100, window_size=256, random_state=42),
            "cpp": lambda: cpp.LODA(num_bins=10, num_random_cuts=100, window_size=256, random_state=42),
        },
        {
            "dataset": "pysad_cardio_full",
            "model": "HalfSpaceTrees",
            "py": lambda: py_models.HalfSpaceTrees(fmin_ca, fmax_ca, window_size=250, num_trees=25, max_depth=15, random_state=42),
            "cpp": lambda: cpp.HalfSpaceTrees(fmin_ca, fmax_ca, window_size=250, num_trees=25, max_depth=15, random_state=42),
        },
        {
            "dataset": "pysad_cardio_full",
            "model": "RobustRandomCutForest",
            "py": lambda: py_models.RobustRandomCutForest(num_trees=50, shingle_size=1, tree_size=128, random_state=42),
            "cpp": lambda: cpp.RobustRandomCutForest(num_trees=50, shingle_size=1, tree_size=128, random_state=42),
        },
        {
            "dataset": "pysad_cardio_full",
            "model": "StreamKMPlusPlus",
            "py": lambda: py_models.StreamKMPlusPlus(num_clusters=5, coreset_size=100, num_iterations=10, random_state=42),
            "cpp": lambda: cpp.StreamKMPlusPlus(num_clusters=5, coreset_size=100, num_iterations=10, random_state=42),
        },
        {
            "dataset": "pysad_cardio_full",
            "model": "ExactStorm",
            "py": lambda: py_models.ExactStorm(window_size=500, max_radius=1.5),
            "cpp": lambda: cpp.ExactStorm(window_size=500, max_radius=1.5),
        },
        {
            "dataset": "pysad_cardio_full",
            "model": "xStream",
            "py": lambda: py_models.xStream(num_components=50, n_chains=50, depth=15, window_size=256, random_state=42),
            "cpp": lambda: cpp.xStream(num_components=50, n_chains=50, depth=15, window_size=256, random_state=42),
        },
    ])

    # --- 4. KDD Cup 99 HTTP Intrusion (15,000 x 3) ---
    X_kdd, _, _ = datasets["kddcup99_http_15k"]
    fmin_kdd = X_kdd.min(axis=0)
    fmax_kdd = X_kdd.max(axis=0)
    exps.extend([
        {
            "dataset": "kddcup99_http_15k",
            "model": "LODA",
            "py": lambda: py_models.LODA(num_bins=10, num_random_cuts=100, window_size=256, random_state=42),
            "cpp": lambda: cpp.LODA(num_bins=10, num_random_cuts=100, window_size=256, random_state=42),
        },
        {
            "dataset": "kddcup99_http_15k",
            "model": "HalfSpaceTrees",
            "py": lambda: py_models.HalfSpaceTrees(fmin_kdd, fmax_kdd, window_size=250, num_trees=25, max_depth=15, random_state=42),
            "cpp": lambda: cpp.HalfSpaceTrees(fmin_kdd, fmax_kdd, window_size=250, num_trees=25, max_depth=15, random_state=42),
        },
        {
            "dataset": "kddcup99_http_15k",
            "model": "RSHash",
            "py": lambda: py_models.RSHash(fmin_kdd, fmax_kdd, decay=0.015, num_components=100, num_hash_fns=1, hash_range=10000, random_state=42),
            "cpp": lambda: cpp.RSHash(fmin_kdd, fmax_kdd, decay=0.015, num_components=100, num_hash_fns=1, hash_range=10000, random_state=42),
        },
        {
            "dataset": "kddcup99_http_15k",
            "model": "EXPoSE",
            "py": lambda: py_models.EXPoSE(num_random_features=500, gamma=1.0, decay=0.01, random_state=42),
            "cpp": lambda: cpp.EXPoSE(num_random_features=500, gamma=1.0, decay=0.01, random_state=42),
        },
    ])

    return exps


def main() -> None:
    datasets = load_datasets()
    exps = build_experiments(datasets)
    results: list[dict[str, Any]] = []

    print("=" * 118)
    print("REAL-WORLD KAGGLE & PySAD BENCHMARK: Pure-Python pysad==0.9.0 vs PySAD-C++ (Drop-in Single-Point & Fused)")
    print("=" * 118)

    current_ds = None
    for exp in exps:
        ds_key = exp["dataset"]
        X, y, desc = datasets[ds_key]
        if ds_key != current_ds:
            current_ds = ds_key
            print(f"\n>>> {desc}")
            print(
                f"{'Model':<22} | {'Py AUROC':>8} {'C++ AUROC':>9} | "
                f"{'Py Train(ms)':>12} {'C++ Tr(ms)':>10} | "
                f"{'Py Inf(ms)':>10} {'C++ Inf(ms)':>11} | "
                f"{'Py p99(us)':>10} {'C++ p99(us)':>11} | "
                f"{'1pt Spd':>7} {'Fused Spd':>9}"
            )
            print("-" * 134)

        is_stl = bool(exp.get("is_oneshot_stl", False))
        py_res = run_streaming_model(exp["py"](), X, y, is_oneshot_stl=is_stl)
        cpp_1pt = run_streaming_model(exp["cpp"](), X, y, is_oneshot_stl=is_stl)
        cpp_fused = run_cpp_fused(exp["cpp"], X, y, is_oneshot_stl=is_stl)

        spd_1pt = py_res["wall_ms"] / max(cpp_1pt["wall_ms"], 1e-9)
        spd_fused = py_res["wall_ms"] / max(cpp_fused["wall_ms"], 1e-9)

        row = {
            "dataset": ds_key,
            "dataset_desc": desc,
            "model": exp["model"],
            "python": py_res,
            "cpp_single_point": cpp_1pt,
            "cpp_fused": cpp_fused,
            "speedup_single_point": spd_1pt,
            "speedup_fused": spd_fused,
            "auroc_delta": cpp_1pt["accuracy"]["auroc"] - py_res["accuracy"]["auroc"],
        }
        results.append(row)

        print(
            f"{exp['model']:<22} | "
            f"{py_res['accuracy']['auroc']:8.4f} {cpp_1pt['accuracy']['auroc']:9.4f} | "
            f"{py_res['train_total_ms']:12.2f} {cpp_1pt['train_total_ms']:10.2f} | "
            f"{py_res['infer_total_ms']:10.2f} {cpp_1pt['infer_total_ms']:11.2f} | "
            f"{py_res['e2e_p99_us']:10.2f} {cpp_1pt['e2e_p99_us']:11.2f} | "
            f"{spd_1pt:6.2f}x {spd_fused:8.2f}x",
            flush=True,
        )

    # Bonus: Full 284,807-transaction Kaggle Credit Card Fraud stream on PySAD-C++ LODA (fused)
    d = Data(str(DATA_DIR))
    X_full, y_full = d.get_data("creditcard/creditcard.arff", download=False)
    X_full = np.ascontiguousarray(X_full, dtype=np.float64)
    y_full = np.asarray(y_full, dtype=np.int64)
    mins, maxes = X_full.min(axis=0), X_full.max(axis=0)
    X_full = (X_full - mins) / np.where(maxes > mins, maxes - mins, 1.0)
    full_cc_loda = run_cpp_fused(
        lambda: cpp.LODA(num_bins=10, num_random_cuts=100, window_size=256, random_state=42),
        X_full,
        y_full,
    )
    print(
        f"\n>>> BONUS: Full 284,807-row Kaggle Credit Card Fraud (30 feats, {int(y_full.sum())} frauds) "
        f"on PySAD-C++ LODA (fused): {full_cc_loda['wall_ms']:.2f} ms "
        f"({full_cc_loda['throughput_pts_s']:,.0f} txns/s, {full_cc_loda['e2e_mean_us']:.2f} us/txn, "
        f"AUROC={full_cc_loda['accuracy']['auroc']:.4f}, AUPRC={full_cc_loda['accuracy']['auprc']:.4f})"
    )

    OUT_JSON.write_text(
        json.dumps({"experiments": results, "bonus_full_kaggle_creditcard_284k_loda": full_cc_loda}, indent=2) + "\n"
    )
    print(f"\nSaved complete results to {OUT_JSON}")


if __name__ == "__main__":
    main()
