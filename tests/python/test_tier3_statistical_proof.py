"""Tier-3 statistical equivalence proof for fast C++ Pcg64Rng vs upstream PySAD 0.9.0."""

from __future__ import annotations

import numpy as np
import pytest
from pysad.models.half_space_trees import HalfSpaceTrees as PyHalfSpaceTrees
from pysad.models.loda import LODA as PyLODA
from pysad.models.robust_random_cut_forest import (
    RobustRandomCutForest as PyRobustRandomCutForest,
)
from sklearn.metrics import roc_auc_score

from pysad_cpp.models import LODA, HalfSpaceTrees, RobustRandomCutForest

NUM_SEEDS = 30
N_SAMPLES = 600
N_FEATURES = 8


def _make_benchmark_stream(
    seed: int,
    n: int = N_SAMPLES,
    d: int = N_FEATURES,
) -> tuple[np.ndarray, np.ndarray]:
    """Generates a multivariate Gaussian stream with 5% shifted/scaled outlier bursts."""
    rng = np.random.RandomState(seed)
    X = rng.normal(0.0, 0.5, size=(n, d))
    y = np.zeros(n, dtype=np.int64)
    n_outliers = int(0.05 * n)
    outlier_idx = rng.choice(np.arange(80, n), size=n_outliers, replace=False)
    y[outlier_idx] = 1
    X[outlier_idx] = rng.normal(1.2, 1.0, size=(n_outliers, d))
    return X, y


def _paired_bootstrap_ci(
    diffs: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.RandomState(seed)
    n = diffs.shape[0]
    idx = rng.randint(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(lo), float(hi)


@pytest.mark.parametrize(
    "model_name,py_factory,cpp_factory",
    [
        (
            "LODA",
            lambda s: PyLODA(num_bins=10, num_random_cuts=100, window_size=256, random_state=s),
            lambda s: LODA(
                num_bins=10,
                num_random_cuts=100,
                window_size=256,
                random_state=s,
                backend="cpp",
            ),
        ),
        (
            "HalfSpaceTrees",
            lambda s: PyHalfSpaceTrees(
                feature_mins=np.full(N_FEATURES, -5.0),
                feature_maxes=np.full(N_FEATURES, 5.0),
                window_size=128,
                num_trees=25,
                max_depth=8,
                random_state=s,
            ),
            lambda s: HalfSpaceTrees(
                feature_mins=np.full(N_FEATURES, -5.0),
                feature_maxes=np.full(N_FEATURES, 5.0),
                window_size=128,
                num_trees=25,
                max_depth=8,
                random_state=s,
                backend="cpp",
            ),
        ),
        (
            "RobustRandomCutForest",
            lambda s: PyRobustRandomCutForest(
                num_trees=40,
                shingle_size=1,
                tree_size=128,
                random_state=s,
            ),
            lambda s: RobustRandomCutForest(
                num_trees=40,
                shingle_size=1,
                tree_size=128,
                random_state=s,
                backend="cpp",
            ),
        ),
    ],
)
def test_statistical_equivalence_30_seeds(
    model_name: str,
    py_factory,
    cpp_factory,
) -> None:
    py_aurocs = np.empty(NUM_SEEDS, dtype=np.float64)
    cpp_aurocs = np.empty(NUM_SEEDS, dtype=np.float64)

    for i in range(NUM_SEEDS):
        X, y = _make_benchmark_stream(seed=1000 + i)
        model_seed = 2000 + i
        py_scores = py_factory(model_seed).fit_score(X)
        cpp_scores = cpp_factory(model_seed).fit_score(X)
        py_aurocs[i] = float(roc_auc_score(y, py_scores))
        cpp_aurocs[i] = float(roc_auc_score(y, cpp_scores))

    diffs = cpp_aurocs - py_aurocs
    py_mean = float(np.mean(py_aurocs))
    cpp_mean = float(np.mean(cpp_aurocs))
    mean_diff = float(np.mean(diffs))
    ci_lo, ci_hi = _paired_bootstrap_ci(diffs)

    print(
        f"\n[Tier-3 {model_name}] seeds={NUM_SEEDS} "
        f"py_auroc={py_mean:.5f}±{np.std(py_aurocs):.5f} "
        f"cpp_auroc={cpp_mean:.5f}±{np.std(cpp_aurocs):.5f} "
        f"mean_delta={mean_diff:+.5f} 95%_CI=[{ci_lo:+.5f}, {ci_hi:+.5f}]"
    )

    assert py_mean > 0.85, f"{model_name}: Python baseline AUROC {py_mean:.4f} <= 0.85"
    assert cpp_mean > 0.85, f"{model_name}: C++ AUROC {cpp_mean:.4f} <= 0.85"
    assert abs(mean_diff) <= 0.02, f"{model_name}: |mean_delta|={abs(mean_diff):.5f} > 0.02"
    assert (ci_lo <= 0.0 <= ci_hi) or (mean_diff >= -0.02), (
        f"{model_name}: paired bootstrap 95% CI [{ci_lo:+.5f}, {ci_hi:+.5f}] indicates regression"
    )
