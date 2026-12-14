"""Comprehensive M2 test suite: Tier-1/2/3 parity, transforms, interop, pickle, security, concurrency."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pysad.models as pysad_models
import pysad.transform.preprocessing as pysad_preprocessing
import pysad.transform.preprocessing.drain as pysad_drain_mod
import pysad.transform.probability_calibration as pysad_calibration
import pysad.transform.probability_calibration.conformal_prediction as pysad_conformal_mod
import pytest
from pysad.core.base_model import BaseModel
from pysad.core.base_postprocessor import BasePostprocessor
from pysad.core.base_transformer import BaseTransformer
from pysad.models.knn_cad import KNNCAD as PyKNNCAD
from pysad.models.online_isolation_forest import (
    OnlineIsolationForest as PyOnlineIsolationForest,
)
from pysad.models.rs_hash import RSHash as PyRSHash
from pysad.models.standard_absolute_deviation import (
    StandardAbsoluteDeviation as PyStandardAbsoluteDeviation,
)
from pysad.models.stream_km_plusplus import StreamKMPlusPlus as PyStreamKMPlusPlus
from pysad.models.xstream import xStream as PyXStream
from pysad.transform.preprocessing.drain import DrainLogParser as PyDrainLogParser
from pysad.transform.probability_calibration.conformal_prediction import (
    ConformalProbabilityCalibrator as PyConformalProbabilityCalibrator,
)
from sklearn.metrics import roc_auc_score

from pysad_cpp import (
    FusedStreamPipeline,
    patch_pysad,
    run_multi_stream_fit_score,
    unpatch_pysad,
    use_cpp_backend,
)
from pysad_cpp.models import (
    KNNCAD,
    LODA,
    PEWMA,
    OnlineIsolationForest,
    RSHash,
    StandardAbsoluteDeviation,
    StreamKMPlusPlus,
    xStream,
)
from pysad_cpp.transforms import ConformalProbabilityCalibrator, DrainLogParser


# =============================================================================
# Shared Helpers
# =============================================================================


def _assert_tier1_parity(cpp_scores: np.ndarray, py_scores: np.ndarray, label: str) -> None:
    cpp_arr = np.asarray(cpp_scores, dtype=np.float64)
    py_arr = np.asarray(py_scores, dtype=np.float64)
    assert cpp_arr.shape == py_arr.shape, f"{label}: shape mismatch {cpp_arr.shape} vs {py_arr.shape}"

    both_inf = np.isinf(cpp_arr) & np.isinf(py_arr) & (np.sign(cpp_arr) == np.sign(py_arr))
    both_nan = np.isnan(cpp_arr) & np.isnan(py_arr)
    finite_mask = ~(both_inf | both_nan)

    assert np.all(np.isfinite(cpp_arr[finite_mask])), f"{label}: unexpected non-finite in C++"
    assert np.all(np.isfinite(py_arr[finite_mask])), f"{label}: unexpected non-finite in Python"

    if np.any(finite_mask):
        abs_err = np.abs(cpp_arr[finite_mask] - py_arr[finite_mask])
        max_abs = float(np.max(abs_err))
        assert max_abs <= 1e-11, f"{label}: max_abs_err={max_abs:.3e} > 1e-11"

        nonzero = np.abs(py_arr[finite_mask]) > 1e-11
        if np.any(nonzero):
            rel_err = abs_err[nonzero] / np.abs(py_arr[finite_mask][nonzero])
            max_rel = float(np.max(rel_err))
            assert max_rel <= 1e-10, f"{label}: max_rel_err={max_rel:.3e} > 1e-10"


def _make_univariate_stream(seed: int, n: int = 220) -> np.ndarray:
    rng = np.random.RandomState(seed)
    x = rng.normal(2.0, 0.75, size=n)
    for idx in [5, 22, 65, 95, 140, 190]:
        if idx < n:
            x[idx] += 15.0 if idx % 2 == 0 else -15.0
    return x


def _make_multivariate_stream(seed: int, n: int = 120, d: int = 6) -> np.ndarray:
    rng = np.random.RandomState(seed)
    X = rng.normal(0.0, 0.65, size=(n, d))
    for idx in [8, 25, 52, 74, 93]:
        if idx < n:
            X[idx] += 3.5 * ((-1) ** idx)
    return X


def _make_tier3_benchmark_stream(
    seed: int,
    n: int = 400,
    d: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    X = rng.normal(0.0, 0.5, size=(n, d))
    y = np.zeros(n, dtype=np.int64)
    n_outliers = int(0.05 * n)
    outlier_idx = rng.choice(np.arange(80, n), size=n_outliers, replace=False)
    y[outlier_idx] = 1
    X[outlier_idx] = rng.normal(1.5, 0.8, size=(n_outliers, d))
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


def _make_m2_models(seed: int = 42) -> list[tuple[str, BaseModel, bool]]:
    """Returns (name, instance, is_univariate) for all 6 M2 BaseModel classes."""
    return [
        (
            "StreamKMPlusPlus",
            StreamKMPlusPlus(num_clusters=3, coreset_size=16, num_iterations=5, random_state=seed),
            False,
        ),
        ("KNNCAD", KNNCAD(probationary_period=60), True),
        (
            "StandardAbsoluteDeviation",
            StandardAbsoluteDeviation(subtracted_statistic="median", absolute=True, window_size=24),
            True,
        ),
        (
            "xStream",
            xStream(num_components=16, n_chains=10, depth=6, window_size=32, random_state=seed),
            False,
        ),
        (
            "RSHash",
            RSHash(
                feature_mins=[-5.0, -5.0, -5.0, -5.0],
                feature_maxes=[5.0, 5.0, 5.0, 5.0],
                decay=0.05,
                num_components=16,
                num_hash_fns=2,
                hash_range=500,
                random_state=seed,
            ),
            False,
        ),
        (
            "OnlineIsolationForest",
            OnlineIsolationForest(num_trees=8, max_leaf_samples=8, window_size=48, random_state=seed),
            False,
        ),
    ]


# =============================================================================
# 1. Tier-1 Deterministic ULP Parity (<= 1e-11 abs / <= 1e-10 rel)
# =============================================================================


class TestKNNCADTier1Parity:
    def test_probation_scoring_alarm_suppression_and_batch_parity(self) -> None:
        rng = np.random.RandomState(101)
        x = rng.normal(0.0, 1.0, size=180)
        # Inject strong spikes post-probation (probationary_period=60) to trigger alarm suppression.
        x[75] = 45.0
        x[145] = -50.0

        py_step = PyKNNCAD(probationary_period=60)
        cpp_step = KNNCAD(probationary_period=60, backend="cpp")

        py_scores = np.array([py_step.fit_score_partial(v) for v in x], dtype=np.float64)
        cpp_scores = np.array([cpp_step.fit_score_partial(v) for v in x], dtype=np.float64)

        # Probation warmup must output exact 0.0 for the first probationary_period - 1 records.
        assert np.all(cpp_scores[:59] == 0.0)
        assert np.all(py_scores[:59] == 0.0)
        _assert_tier1_parity(cpp_scores, py_scores, "KNNCAD step")

        # Verify alarm suppression triggered after the spike at index 75 -> next 60//5 = 12 steps return 0.5.
        assert cpp_scores[75] >= 0.9965
        assert np.all(cpp_scores[76:88] == 0.5)
        assert np.all(py_scores[76:88] == 0.5)

        # Batch fit_score parity and step equivalence.
        py_batch = PyKNNCAD(probationary_period=60)
        cpp_batch = KNNCAD(probationary_period=60, backend="cpp")
        py_b_scores = py_batch.fit_score(x)
        cpp_b_scores = cpp_batch.fit_score(x)
        _assert_tier1_parity(cpp_b_scores, py_b_scores, "KNNCAD batch fit_score")
        _assert_tier1_parity(cpp_b_scores, cpp_scores, "KNNCAD batch vs step")

        # Fit + score batch parity after training/calibration rotation (>= 2 * probationary_period).
        x_probe = rng.normal(0.0, 1.2, size=30)
        _assert_tier1_parity(cpp_batch.score(x_probe), py_batch.score(x_probe), "KNNCAD score batch")

    def test_constant_stream_singular_sigma_fallback_and_score_partial_invariance(self) -> None:
        # Constant stream produces singular X^T X during sigma refresh; verify upstream fallback parity.
        x_const = np.full(140, 2.5, dtype=np.float64)
        py_c = PyKNNCAD(probationary_period=60)
        cpp_c = KNNCAD(probationary_period=60, backend="cpp")
        _assert_tier1_parity(cpp_c.fit_score(x_const), py_c.fit_score(x_const), "KNNCAD constant")

        # Verify score_partial neither triggers alarm suppression nor mutates snapshot.
        x_stream = _make_univariate_stream(seed=71, n=90)
        m = KNNCAD(probationary_period=60, backend="cpp")
        m.fit(x_stream[:75])
        assert m._cpp is not None
        snap_before = m._cpp.save_snapshot()
        s1 = m.score_partial(100.0)
        s2 = m.score_partial(100.0)
        s_norm = m.score_partial(2.0)
        snap_after = m._cpp.save_snapshot()

        assert s1 == s2
        assert s1 >= 0.9965
        assert s_norm != 0.5  # score_partial must not activate alarm suppression
        assert snap_before == snap_after


class TestStandardAbsoluteDeviationTier1Parity:
    @pytest.mark.parametrize("subtracted_statistic", ["mean", "median"])
    @pytest.mark.parametrize("absolute", [True, False])
    @pytest.mark.parametrize("window_size", [1, 15, 64])
    def test_step_by_step_and_batch_parity(
        self,
        subtracted_statistic: str,
        absolute: bool,
        window_size: int,
    ) -> None:
        x = _make_univariate_stream(seed=303 + window_size, n=200)
        kwargs = dict(
            subtracted_statistic=subtracted_statistic,
            absolute=absolute,
            window_size=window_size,
        )

        py_step = PyStandardAbsoluteDeviation(**kwargs)
        cpp_step = StandardAbsoluteDeviation(**kwargs, backend="cpp")
        py_scores = np.array([py_step.fit_score_partial(v) for v in x], dtype=np.float64)
        cpp_scores = np.array([cpp_step.fit_score_partial(v) for v in x], dtype=np.float64)
        _assert_tier1_parity(
            cpp_scores,
            py_scores,
            f"SAD step stat={subtracted_statistic} abs={absolute} w={window_size}",
        )

        py_batch = PyStandardAbsoluteDeviation(**kwargs)
        cpp_batch = StandardAbsoluteDeviation(**kwargs, backend="cpp")
        py_b_scores = py_batch.fit_score(x)
        cpp_b_scores = cpp_batch.fit_score(x)
        _assert_tier1_parity(
            cpp_b_scores,
            py_b_scores,
            f"SAD batch stat={subtracted_statistic} abs={absolute} w={window_size}",
        )
        _assert_tier1_parity(cpp_b_scores, cpp_scores, "SAD batch vs step")

        x_probe = _make_univariate_stream(seed=404, n=25)
        _assert_tier1_parity(cpp_batch.score(x_probe), py_batch.score(x_probe), "SAD score batch")

    @pytest.mark.parametrize("subtracted_statistic", ["mean", "median"])
    @pytest.mark.parametrize("absolute", [True, False])
    def test_constant_stream_and_score_partial_invariance(
        self,
        subtracted_statistic: str,
        absolute: bool,
    ) -> None:
        x_const = np.full(40, -3.5, dtype=np.float64)
        py_m = PyStandardAbsoluteDeviation(
            subtracted_statistic=subtracted_statistic, absolute=absolute, window_size=16
        )
        cpp_m = StandardAbsoluteDeviation(
            subtracted_statistic=subtracted_statistic,
            absolute=absolute,
            window_size=16,
            backend="cpp",
        )
        _assert_tier1_parity(
            cpp_m.fit_score(x_const),
            py_m.fit_score(x_const),
            f"SAD constant stat={subtracted_statistic} abs={absolute}",
        )

        for probe in (-3.5, 10.0, -10.0):
            _assert_tier1_parity(
                np.array([cpp_m.score_partial(probe)]),
                np.array([py_m.score_partial(probe)]),
                f"SAD constant probe={probe} stat={subtracted_statistic} abs={absolute}",
            )

        assert cpp_m._cpp is not None
        snap_before = cpp_m._cpp.save_snapshot()
        s1 = cpp_m.score_partial(8.25)
        s2 = cpp_m.score_partial(8.25)
        snap_after = cpp_m._cpp.save_snapshot()
        assert s1 == s2
        assert snap_before == snap_after


class TestConformalProbabilityCalibratorTier1Parity:
    def test_partial_batch_ties_nan_inf_and_tail_shortcut(self) -> None:
        py_cal = PyConformalProbabilityCalibrator(window_size=50)
        cpp_cal = ConformalProbabilityCalibrator(window_size=50, backend="cpp")

        # Pre-fit must return 0.0.
        assert cpp_cal.transform_partial(5.0) == 0.0
        assert py_cal.transform_partial(5.0) == 0.0
        _assert_tier1_parity(
            cpp_cal.transform(np.array([1.0, 2.0])),
            py_cal.transform(np.array([1.0, 2.0])),
            "Conformal pre-fit batch transform",
        )

        # Mixed stream with ties, NaN-in-window, and +/-Inf.
        rng = np.random.RandomState(515)
        stream = np.concatenate(
            [
                np.array([1.0, 2.0, 2.0, 2.0, np.nan, -np.inf, np.inf, 3.5, 1.0]),
                rng.normal(0.0, 1.0, size=70),
                np.array([np.nan, 2.0, np.inf, -np.inf]),
            ]
        )
        py_step = np.array([py_cal.fit_transform_partial(v) for v in stream], dtype=np.float64)
        cpp_step = np.array([cpp_cal.fit_transform_partial(v) for v in stream], dtype=np.float64)
        _assert_tier1_parity(cpp_step, py_step, "Conformal fit_transform_partial")

        # Transform queries including ties, NaN, and +/-Inf without mutating window.
        queries = np.array([0.0, 2.0, -10.0, 10.0, np.nan, np.inf, -np.inf], dtype=np.float64)
        assert cpp_cal._cpp is not None
        snap_before = cpp_cal._cpp.save_snapshot()
        for q in queries:
            _assert_tier1_parity(
                np.array([cpp_cal.transform_partial(float(q))]),
                np.array([py_cal.transform_partial(float(q))]),
                f"Conformal transform_partial q={q}",
            )
        _assert_tier1_parity(cpp_cal.transform(queries), py_cal.transform(queries), "Conformal batch transform")
        assert cpp_cal._cpp.save_snapshot() == snap_before

        # Batch fit (< window_size and >= window_size tail shortcut) + fit_transform parity.
        py_short = PyConformalProbabilityCalibrator(window_size=50)
        cpp_short = ConformalProbabilityCalibrator(window_size=50, backend="cpp")
        short_scores = stream[:20]
        py_short.fit(short_scores)
        cpp_short.fit(short_scores)
        _assert_tier1_parity(cpp_short.transform(queries), py_short.transform(queries), "Conformal short fit")

        py_tail = PyConformalProbabilityCalibrator(window_size=50)
        cpp_tail = ConformalProbabilityCalibrator(window_size=50, backend="cpp")
        long_scores = np.concatenate([rng.normal(0.0, 1.0, size=120), np.array([np.nan, 2.0, np.inf])])
        py_tail.fit(long_scores)
        cpp_tail.fit(long_scores)
        _assert_tier1_parity(cpp_tail.transform(queries), py_tail.transform(queries), "Conformal tail shortcut")

        py_ft = PyConformalProbabilityCalibrator(window_size=50).fit_transform(long_scores)
        cpp_ft = ConformalProbabilityCalibrator(window_size=50, backend="cpp").fit_transform(long_scores)
        _assert_tier1_parity(cpp_ft, py_ft, "Conformal batch fit_transform")

        # Empty batch handling.
        assert cpp_tail.transform(np.empty(0, dtype=np.float64)).size == 0
        assert cpp_tail.fit_transform(np.empty(0, dtype=np.float64)).size == 0


class TestDrainLogParserTier1Parity:
    def test_parsing_wildcarding_unseen_empty_and_max_child_overflow(self) -> None:
        py_drain = PyDrainLogParser(depth=4, st=0.4, max_child=10)
        cpp_drain = DrainLogParser(depth=4, st=0.4, max_child=10, backend="cpp")

        lines = [
            "User 101 logged in from 10.0.0.1",
            "User 202 logged in from 10.0.0.2",  # digit wildcarding merges with id 1.0
            "Connection closed by peer 192.168.1.5",
            "Connection closed by peer 192.168.1.9",
            "",
            "   \t  ",  # empty / whitespace lines
            "Disk space low on /dev/sda1 92%",
            "Disk space low on /dev/sdb2 95%",
        ]
        # Trigger max_child=10 overflow at length-3 root->len3 node (12 distinct first tokens, no digits).
        distinct_prefixes = [
            "alpha", "beta", "gamma", "delta", "epsilon", "zeta",
            "eta", "theta", "iota", "kappa", "lambda", "mu",
        ]
        for pref in distinct_prefixes:
            lines.append(f"{pref} service started")
        lines.append("lambda service restarted")
        lines.append("mu service stopped")

        py_ids = np.array([float(py_drain.fit_transform_partial(line)[0]) for line in lines], dtype=np.float64)
        cpp_ids = np.array([float(cpp_drain.fit_transform_partial(line)[0]) for line in lines], dtype=np.float64)
        _assert_tier1_parity(cpp_ids, py_ids, "DrainLogParser fit_transform_partial")
        assert cpp_ids[0] == 1.0 and cpp_ids[1] == 1.0
        assert cpp_ids[4] == cpp_ids[5]  # empty and whitespace lines match same cluster

        # Unseen queries return -1.0 without mutating parser state.
        assert cpp_drain._cpp is not None
        snap_before = cpp_drain._cpp.save_snapshot()
        queries = [
            "User 999 logged in from 1.2.3.4",
            "Completely unseen failure with many extra tokens here",
            "mu service stopped",
            "",
        ]
        for q in queries:
            _assert_tier1_parity(
                cpp_drain.transform_partial(q),
                py_drain.transform_partial(q),
                f"DrainLogParser transform_partial {q!r}",
            )
        assert cpp_drain.transform_partial("Completely unseen failure with many extra tokens here")[0] == -1.0
        assert cpp_drain._cpp.save_snapshot() == snap_before

        # Batch fit_transform / fit / transform parity.
        py_batch = PyDrainLogParser(depth=4, st=0.4, max_child=10)
        cpp_batch = DrainLogParser(depth=4, st=0.4, max_child=10, backend="cpp")
        py_b_ids = py_batch.fit_transform(np.array(lines, dtype=object))
        cpp_b_ids = cpp_batch.fit_transform(lines)
        _assert_tier1_parity(cpp_b_ids, py_b_ids, "DrainLogParser batch fit_transform")
        _assert_tier1_parity(
            cpp_batch.transform(queries),
            py_batch.transform(np.array(queries, dtype=object)),
            "DrainLogParser batch transform",
        )
        assert cpp_batch.cluster_count == py_batch._next_id - 1

        # Verify template_for_event returns generalized wildcard template.
        tmpl = cpp_batch.template_for_event(1)
        assert tmpl == ["User", "*", "logged", "in", "from", "*"]

    def test_dos_max_clusters_and_token_caps(self) -> None:
        # Adversarial stream of distinct non-matching lines (letters only so no digit wildcarding).
        parser = DrainLogParser(
            depth=4,
            st=0.9,
            max_child=50,
            max_clusters=8,
            max_tokens=16,
            max_token_len=12,
            backend="cpp",
        )
        assert parser._cpp is not None
        alphabet = "abcdefghijklmnopqrstuvwxyz"
        for i in range(40):
            c1, c2 = alphabet[i % 26], alphabet[(i // 26) % 26]
            line = f"first{c1}{c2} second{c2}{c1} third{c1}"
            ev = parser.fit_transform_partial(line)
            assert ev.shape == (1,)
            assert parser.cluster_count <= 8
            assert parser._cpp.node_count <= 1 + (parser.depth - 1) * parser.max_clusters

        assert parser.cluster_count == 8

        # Oversized token count and oversized token length are safely bounded without crashing.
        huge_line = " ".join(["longtokenvalue_" + "x" * 40] * 50)
        ev_huge = parser.fit_transform_partial(huge_line)
        assert ev_huge.shape == (1,) and np.isfinite(ev_huge[0])
        assert parser.cluster_count <= 8


# =============================================================================
# 2. Tier-2 backend="verify" Structural Equivalence
# =============================================================================


class TestM2Tier2VerifyStructuralEquivalence:
    def test_stream_km_plusplus_verify_across_coreset_merges(self) -> None:
        X = _make_multivariate_stream(seed=7, n=90, d=5)
        m = StreamKMPlusPlus(
            num_clusters=3,
            coreset_size=16,
            num_iterations=5,
            random_state=7,
            backend="verify",
        )
        # 70 points crosses 4 coreset flushes (16 * 4 = 64) + multi-level bucket merges.
        for i in range(70):
            s = m.fit_score_partial(X[i])
            assert np.isfinite(s)
        batch_scores = m.score(X[70:])
        assert batch_scores.shape == (20,)
        assert np.all(np.isfinite(batch_scores))

        # Batch fit_score and fit+score in verify mode.
        m2 = StreamKMPlusPlus(
            num_clusters=3, coreset_size=16, num_iterations=5, random_state=7, backend="verify"
        )
        assert m2.fit_score(X[:70]).shape == (70,)
        m3 = StreamKMPlusPlus(
            num_clusters=3, coreset_size=16, num_iterations=5, random_state=7, backend="verify"
        )
        m3.fit(X[:50])
        assert m3.score(X[50:]).shape == (40,)

        # Native C++ score_partial invariance.
        m_cpp = StreamKMPlusPlus(
            num_clusters=3, coreset_size=16, num_iterations=5, random_state=7, backend="cpp"
        )
        m_cpp.fit(X[:50])
        assert m_cpp._cpp is not None
        snap_before = m_cpp._cpp.save_snapshot()
        assert m_cpp.score_partial(X[50]) == m_cpp.score_partial(X[50])
        assert m_cpp._cpp.save_snapshot() == snap_before

    def test_xstream_verify_across_deltamax_rebinning_and_explain(self) -> None:
        X = _make_multivariate_stream(seed=11, n=120, d=6)
        m = xStream(
            num_components=16,
            n_chains=10,
            depth=6,
            window_size=40,
            random_state=11,
            backend="verify",
        )
        # 100 points crosses first-window deltamax computation at i=40 and second window swap at i=80.
        for i in range(100):
            s = m.fit_score_partial(X[i])
            assert np.isfinite(s)
            if i in (0, 39, 40, 79, 80, 99):
                s_exp, exp = m.score_explain_partial(X[i])
                assert exp.shape == (16,)
                assert np.all(np.isfinite(exp))
                assert np.isclose(s_exp, m.score_partial(X[i]), rtol=1e-12, atol=1e-12)

        batch_scores = m.score(X[100:])
        assert batch_scores.shape == (20,)
        assert np.all(np.isfinite(batch_scores))

        m2 = xStream(
            num_components=16, n_chains=10, depth=6, window_size=40, random_state=11, backend="verify"
        )
        assert m2.fit_score(X[:90]).shape == (90,)

        # Native C++ score_partial & score_explain_partial snapshot invariance.
        m_cpp = xStream(
            num_components=16, n_chains=10, depth=6, window_size=40, random_state=11, backend="cpp"
        )
        m_cpp.fit(X[:60])
        assert m_cpp._cpp is not None
        snap_before = m_cpp._cpp.save_snapshot()
        s1 = m_cpp.score_partial(X[60])
        s1_repeat = m_cpp.score_partial(X[60])
        s2, exp = m_cpp.score_explain_partial(X[60])
        assert s1 == s1_repeat and exp.shape == (16,)
        assert np.isclose(s1, s2, rtol=1e-12, atol=1e-12)
        assert m_cpp._cpp.save_snapshot() == snap_before

    def test_rshash_verify_equivalence(self) -> None:
        X = _make_multivariate_stream(seed=13, n=100, d=5)
        mins = np.full(5, -5.0, dtype=np.float64)
        maxes = np.full(5, 5.0, dtype=np.float64)

        m = RSHash(
            feature_mins=mins,
            feature_maxes=maxes,
            decay=0.05,
            num_components=20,
            num_hash_fns=2,
            hash_range=500,
            random_state=13,
            backend="verify",
        )
        for i in range(80):
            s = m.fit_score_partial(X[i])
            assert np.isfinite(s)
        batch_scores = m.score(X[80:])
        assert batch_scores.shape == (20,)
        assert np.all(np.isfinite(batch_scores))

        m2 = RSHash(
            feature_mins=mins,
            feature_maxes=maxes,
            decay=0.05,
            num_components=20,
            num_hash_fns=2,
            hash_range=500,
            random_state=13,
            backend="verify",
        )
        assert m2.fit_score(X[:80]).shape == (80,)

        # Native C++ score_partial invariance.
        m_cpp = RSHash(
            feature_mins=mins,
            feature_maxes=maxes,
            decay=0.05,
            num_components=20,
            num_hash_fns=2,
            hash_range=500,
            random_state=13,
            backend="cpp",
        )
        m_cpp.fit(X[:50])
        assert m_cpp._cpp is not None
        snap_before = m_cpp._cpp.save_snapshot()
        assert m_cpp.score_partial(X[50]) == m_cpp.score_partial(X[50])
        assert m_cpp._cpp.save_snapshot() == snap_before

    def test_online_isolation_forest_verify_across_eviction_and_explain(self) -> None:
        X = _make_multivariate_stream(seed=17, n=120, d=5)
        m = OnlineIsolationForest(
            num_trees=10,
            max_leaf_samples=8,
            window_size=64,
            random_state=17,
            backend="verify",
        )
        # 100 points crosses sliding-window eviction starting at index 64.
        for i in range(100):
            s = m.fit_score_partial(X[i])
            assert np.isfinite(s)
            if i in (0, 15, 63, 64, 99):
                exp = m.explain_partial(X[i])
                assert exp.shape == (5,)
                assert np.all(np.isfinite(exp))

        batch_scores = m.score(X[100:])
        assert batch_scores.shape == (20,)
        assert np.all(np.isfinite(batch_scores))

        # Also test fixed growth_criterion + subsampling in verify mode.
        m_fixed = OnlineIsolationForest(
            num_trees=8,
            max_leaf_samples=8,
            window_size=48,
            growth_criterion="fixed",
            subsample=0.75,
            random_state=19,
            backend="verify",
        )
        assert m_fixed.fit_score(X[:80]).shape == (80,)

        # Native C++ score_partial & explain_partial snapshot invariance.
        m_cpp = OnlineIsolationForest(
            num_trees=10,
            max_leaf_samples=8,
            window_size=64,
            random_state=17,
            backend="cpp",
        )
        m_cpp.fit(X[:75])
        assert m_cpp._cpp is not None
        snap_before = m_cpp._cpp.save_snapshot()
        s1 = m_cpp.score_partial(X[75])
        s2 = m_cpp.score_partial(X[75])
        exp = m_cpp.explain_partial(X[75])
        assert s1 == s2 and exp.shape == (5,)
        assert m_cpp._cpp.save_snapshot() == snap_before


# =============================================================================
# 3. Tier-3 Statistical AUROC Proof (15 seeds each, n=400, d=6)
# =============================================================================


TIER3_SEEDS = 15
TIER3_N = 400
TIER3_D = 6


@pytest.mark.parametrize(
    "model_name,py_factory,cpp_factory",
    [
        (
            "StreamKMPlusPlus",
            lambda s: PyStreamKMPlusPlus(
                num_clusters=3, coreset_size=32, num_iterations=5, random_state=s
            ),
            lambda s: StreamKMPlusPlus(
                num_clusters=3, coreset_size=32, num_iterations=5, random_state=s, backend="cpp"
            ),
        ),
        (
            "xStream",
            lambda s: PyXStream(
                num_components=32, n_chains=20, depth=8, window_size=80, random_state=s
            ),
            lambda s: xStream(
                num_components=32,
                n_chains=20,
                depth=8,
                window_size=80,
                random_state=s,
                backend="cpp",
            ),
        ),
        (
            "RSHash",
            lambda s: PyRSHash(
                feature_mins=np.full(TIER3_D, -5.0),
                feature_maxes=np.full(TIER3_D, 5.0),
                decay=0.02,
                num_components=40,
                num_hash_fns=2,
                hash_range=1000,
                random_state=s,
            ),
            lambda s: RSHash(
                feature_mins=np.full(TIER3_D, -5.0),
                feature_maxes=np.full(TIER3_D, 5.0),
                decay=0.02,
                num_components=40,
                num_hash_fns=2,
                hash_range=1000,
                random_state=s,
                backend="cpp",
            ),
        ),
        (
            "OnlineIsolationForest",
            lambda s: PyOnlineIsolationForest(
                num_trees=25, max_leaf_samples=16, window_size=128, random_state=s
            ),
            lambda s: OnlineIsolationForest(
                num_trees=25,
                max_leaf_samples=16,
                window_size=128,
                random_state=s,
                backend="cpp",
            ),
        ),
    ],
)
def test_tier3_statistical_auroc_parity_15_seeds(
    model_name: str,
    py_factory,
    cpp_factory,
) -> None:
    py_aurocs = np.empty(TIER3_SEEDS, dtype=np.float64)
    cpp_aurocs = np.empty(TIER3_SEEDS, dtype=np.float64)

    for i in range(TIER3_SEEDS):
        X, y = _make_tier3_benchmark_stream(seed=1000 + i, n=TIER3_N, d=TIER3_D)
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
        f"\n[Tier-3 M2 {model_name}] seeds={TIER3_SEEDS} "
        f"py_auroc={py_mean:.5f}±{np.std(py_aurocs):.5f} "
        f"cpp_auroc={cpp_mean:.5f}±{np.std(cpp_aurocs):.5f} "
        f"mean_delta={mean_diff:+.5f} 95%_CI=[{ci_lo:+.5f}, {ci_hi:+.5f}]"
    )

    assert py_mean > 0.85, f"{model_name}: Python baseline AUROC {py_mean:.4f} <= 0.85"
    assert cpp_mean > 0.85, f"{model_name}: C++ AUROC {cpp_mean:.4f} <= 0.85"
    assert abs(mean_diff) <= 0.025, f"{model_name}: |mean_delta|={abs(mean_diff):.5f} > 0.025"
    assert (ci_lo <= 0.0 <= ci_hi) or (mean_diff >= -0.02), (
        f"{model_name}: paired bootstrap 95% CI [{ci_lo:+.5f}, {ci_hi:+.5f}] indicates regression"
    )


# =============================================================================
# 4. Drop-In Interop, Pipelines, Pickle, Security & Concurrency
# =============================================================================


class TestM2DropInInteropAndPatching:
    def test_base_class_inheritance_all_m2_classes(self) -> None:
        for name, model, _ in _make_m2_models():
            assert isinstance(model, BaseModel), f"{name} must inherit BaseModel"
            assert getattr(model, "_is_cpp_accelerated", False) is True

        cal = ConformalProbabilityCalibrator(window_size=50)
        assert isinstance(cal, BasePostprocessor)
        assert getattr(cal, "_is_cpp_accelerated", False) is True

        drain = DrainLogParser(depth=4, st=0.4, max_child=10)
        assert isinstance(drain, BaseTransformer)
        assert getattr(drain, "_is_cpp_accelerated", False) is True

    def test_use_cpp_backend_patches_models_and_transforms_and_restores(self) -> None:
        unpatch_pysad()
        assert pysad_models.StreamKMPlusPlus is PyStreamKMPlusPlus
        assert pysad_models.KNNCAD is PyKNNCAD
        assert pysad_models.StandardAbsoluteDeviation is PyStandardAbsoluteDeviation
        assert pysad_models.xStream is PyXStream
        assert pysad_models.RSHash is PyRSHash
        assert pysad_models.OnlineIsolationForest is PyOnlineIsolationForest
        assert pysad_calibration.ConformalProbabilityCalibrator is PyConformalProbabilityCalibrator
        assert pysad_conformal_mod.ConformalProbabilityCalibrator is PyConformalProbabilityCalibrator
        assert pysad_preprocessing.DrainLogParser is PyDrainLogParser
        assert pysad_drain_mod.DrainLogParser is PyDrainLogParser

        with use_cpp_backend("cpp"):
            assert pysad_models.StreamKMPlusPlus is StreamKMPlusPlus
            assert pysad_models.KNNCAD is KNNCAD
            assert pysad_models.StandardAbsoluteDeviation is StandardAbsoluteDeviation
            assert pysad_models.xStream is xStream
            assert pysad_models.RSHash is RSHash
            assert pysad_models.OnlineIsolationForest is OnlineIsolationForest
            assert pysad_calibration.ConformalProbabilityCalibrator is ConformalProbabilityCalibrator
            assert pysad_conformal_mod.ConformalProbabilityCalibrator is ConformalProbabilityCalibrator
            assert pysad_preprocessing.DrainLogParser is DrainLogParser
            assert pysad_drain_mod.DrainLogParser is DrainLogParser

            cal = pysad_calibration.ConformalProbabilityCalibrator(window_size=30)
            drain = pysad_preprocessing.DrainLogParser(depth=4, st=0.4, max_child=20)
            sad = pysad_models.StandardAbsoluteDeviation()
            assert isinstance(cal, ConformalProbabilityCalibrator)
            assert isinstance(drain, DrainLogParser)
            assert isinstance(sad, StandardAbsoluteDeviation)
            assert cal.backend == "cpp" and drain.backend == "cpp" and sad.backend == "cpp"

            with use_cpp_backend("verify"):
                cal_v = pysad_calibration.ConformalProbabilityCalibrator(window_size=20)
                drain_v = pysad_preprocessing.DrainLogParser(depth=4, st=0.4, max_child=20)
                assert cal_v.backend == "verify" and drain_v.backend == "verify"

            # Restored to outer "cpp"
            assert pysad_calibration.ConformalProbabilityCalibrator().backend == "cpp"

        assert pysad_models.StreamKMPlusPlus is PyStreamKMPlusPlus
        assert pysad_models.KNNCAD is PyKNNCAD
        assert pysad_models.StandardAbsoluteDeviation is PyStandardAbsoluteDeviation
        assert pysad_models.xStream is PyXStream
        assert pysad_models.RSHash is PyRSHash
        assert pysad_models.OnlineIsolationForest is PyOnlineIsolationForest
        assert pysad_calibration.ConformalProbabilityCalibrator is PyConformalProbabilityCalibrator
        assert pysad_conformal_mod.ConformalProbabilityCalibrator is PyConformalProbabilityCalibrator
        assert pysad_preprocessing.DrainLogParser is PyDrainLogParser
        assert pysad_drain_mod.DrainLogParser is PyDrainLogParser

        # Exception safety on nested patch_pysad / use_cpp_backend
        try:
            with pytest.raises(RuntimeError, match="abort"):
                with use_cpp_backend("cpp"):
                    assert pysad_preprocessing.DrainLogParser is DrainLogParser
                    raise RuntimeError("abort")
        finally:
            unpatch_pysad()
        assert pysad_preprocessing.DrainLogParser is PyDrainLogParser
        assert pysad_calibration.ConformalProbabilityCalibrator is PyConformalProbabilityCalibrator


class TestM2FusedStreamPipelines:
    def test_drain_pewma_conformal_fused_pipeline(self) -> None:
        logs = [
            "User 101 logged in from 10.0.0.1",
            "User 102 logged in from 10.0.0.2",
            "Healthcheck passed in 12 ms",
            "User 103 logged in from 10.0.0.3",
        ] * 12
        logs.append("CRITICAL kernel panic at address 0xdeadbeef")

        pipe_batch = (
            DrainLogParser(depth=4, st=0.4, max_child=50)
            | PEWMA(alpha=0.9, beta=1.0, training_period=8)
            | ConformalProbabilityCalibrator(window_size=30)
        )
        assert isinstance(pipe_batch, FusedStreamPipeline)
        assert pipe_batch.partition_summary() == [
            ("cpp", ["DrainLogParser", "PEWMA", "ConformalProbabilityCalibrator"])
        ]

        pipe_step = (
            DrainLogParser(depth=4, st=0.4, max_child=50)
            | PEWMA(alpha=0.9, beta=1.0, training_period=8)
            | ConformalProbabilityCalibrator(window_size=30)
        )

        batch_probs = pipe_batch.fit_score(logs)
        step_probs = np.array([pipe_step.fit_score_partial(line) for line in logs], dtype=np.float64)
        assert batch_probs.shape == (len(logs),)
        assert np.all((batch_probs >= 0.0) & (batch_probs <= 1.0))
        np.testing.assert_allclose(batch_probs, step_probs, rtol=1e-12, atol=1e-12)

        probe_lines = ["User 999 logged in from 10.0.0.9", "Unseen failure event 42"]
        np.testing.assert_allclose(
            pipe_batch.score(probe_lines),
            np.array([pipe_step.score_partial(line) for line in probe_lines], dtype=np.float64),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_loda_conformal_fused_pipeline(self) -> None:
        X = _make_multivariate_stream(seed=88, n=100, d=5)
        pipe_batch = LODA(num_bins=8, num_random_cuts=30, window_size=32, random_state=5) | ConformalProbabilityCalibrator(window_size=40)
        pipe_step = LODA(num_bins=8, num_random_cuts=30, window_size=32, random_state=5) | ConformalProbabilityCalibrator(window_size=40)

        assert isinstance(pipe_batch, FusedStreamPipeline)
        assert pipe_batch.partition_summary() == [
            ("cpp", ["LODA", "ConformalProbabilityCalibrator"])
        ]

        batch_probs = pipe_batch.fit_score(X)
        step_probs = np.array([pipe_step.fit_score_partial(row) for row in X], dtype=np.float64)
        assert batch_probs.shape == (100,)
        assert np.all((batch_probs >= 0.0) & (batch_probs <= 1.0))
        np.testing.assert_allclose(batch_probs, step_probs, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(pipe_batch.score(X[-10:]), pipe_step.score(X[-10:]), rtol=1e-12, atol=1e-12)

    def test_custom_python_model_with_cpp_transforms_mixed_pipeline(self) -> None:
        class _MeanDistModel(BaseModel):
            def __init__(self) -> None:
                self.n = 0
                self.mean = 0.0

            def fit_partial(self, X: Any, y: int | None = None) -> _MeanDistModel:
                val = float(np.asarray(X, dtype=np.float64).ravel()[0])
                self.n += 1
                self.mean += (val - self.mean) / self.n
                return self

            def score_partial(self, X: Any) -> float:
                val = float(np.asarray(X, dtype=np.float64).ravel()[0])
                return abs(val - self.mean)

        logs = ["Job 1 ok", "Job 2 ok", "Job 3 ok", "Error 500 timeout", "Job 4 ok"] * 5
        pipe = FusedStreamPipeline(
            _MeanDistModel(),
            preprocessors=[DrainLogParser(depth=4, st=0.4, max_child=20)],
            postprocessors=[ConformalProbabilityCalibrator(window_size=15)],
        )
        assert pipe.partition_summary() == [
            ("cpp", ["DrainLogParser"]),
            ("python", ["_MeanDistModel"]),
            ("cpp", ["ConformalProbabilityCalibrator"]),
        ]
        probs = pipe.fit_score(logs)
        assert probs.shape == (len(logs),)
        assert np.all((probs >= 0.0) & (probs <= 1.0))


class TestM2PickleAndSnapshotSecurity:
    def test_pickle_roundtrip_continuation_parity_all_8_classes(self) -> None:
        rng = np.random.RandomState(202)
        X_multi = rng.randn(100, 4)
        X_uni = rng.randn(100)

        for name, model, is_uni in _make_m2_models(seed=203):
            X = X_uni if is_uni else X_multi
            model.fit(X[:65])

            restored = pickle.loads(pickle.dumps(model))
            for i in range(65, 90):
                s_orig = model.fit_score_partial(X[i])
                s_rest = restored.fit_score_partial(X[i])
                assert s_orig == pytest.approx(s_rest, rel=1e-12, abs=1e-12), f"{name} step {i}"

            np.testing.assert_allclose(
                model.score(X[90:]),
                restored.score(X[90:]),
                rtol=1e-12,
                atol=1e-12,
                err_msg=name,
            )

        # ConformalProbabilityCalibrator pickle roundtrip
        cal = ConformalProbabilityCalibrator(window_size=30)
        cal.fit(X_uni[:65])
        cal_rest = pickle.loads(pickle.dumps(cal))
        for i in range(65, 90):
            assert cal.fit_transform_partial(float(X_uni[i])) == pytest.approx(
                cal_rest.fit_transform_partial(float(X_uni[i])), rel=1e-12, abs=1e-12
            )
        np.testing.assert_allclose(cal.transform(X_uni[90:]), cal_rest.transform(X_uni[90:]), rtol=1e-12, atol=1e-12)

        # DrainLogParser pickle roundtrip
        drain = DrainLogParser(depth=4, st=0.4, max_child=20)
        train_logs = [f"Worker {i} processed batch {i % 3}" for i in range(25)]
        cont_logs = [f"Worker {i} processed batch {i % 3}" for i in range(25, 35)] + [
            "New alert type alpha",
            "New alert type beta",
        ]
        drain.fit(train_logs)
        drain_rest = pickle.loads(pickle.dumps(drain))
        for line in cont_logs:
            np.testing.assert_array_equal(
                drain.fit_transform_partial(line),
                drain_rest.fit_transform_partial(line),
            )
        np.testing.assert_array_equal(
            drain.transform(["Worker 99 processed batch 1", "Unseen log line xyz"]),
            drain_rest.transform(["Worker 99 processed batch 1", "Unseen log line xyz"]),
        )

    def test_hostile_corrupted_truncated_bitflipped_snapshots_raise_value_error(self) -> None:
        rng = np.random.RandomState(19)
        X_multi = rng.randn(25, 4)
        X_uni = rng.randn(70)
        logs = [f"Host {i} status {i % 4}" for i in range(15)]

        targets: list[tuple[str, Any, Any]] = []
        for name, model, is_uni in _make_m2_models(seed=19):
            model.fit(X_uni if is_uni else X_multi)
            if name == "KNNCAD":
                factory = lambda: KNNCAD(probationary_period=48)
            elif name == "RSHash":
                factory = lambda: RSHash([0.0], [1.0])
            else:
                factory = lambda cls=type(model): cls()
            targets.append((name, model, factory))

        cal = ConformalProbabilityCalibrator(window_size=25)
        cal.fit(X_uni[:30])
        targets.append(("ConformalProbabilityCalibrator", cal, ConformalProbabilityCalibrator))

        drain = DrainLogParser(depth=4, st=0.4, max_child=15)
        drain.fit(logs)
        targets.append(("DrainLogParser", drain, DrainLogParser))

        for name, obj, factory in targets:
            state = obj.__getstate__()
            good_blob = state["snapshot"]
            assert isinstance(good_blob, bytes) and len(good_blob) > 16, f"{name} bad snapshot"

            # 1. Invalid metadata / non-dict / wrong format / wrong model / non-bytes snapshot
            for bad_state in [
                "not-a-dict",
                {**state, "format": "pysad_cpp_v999"},
                {**state, "model": "WrongModelName"},
                {**state, "snapshot": 12345},
                {**state, "backend": "invalid_backend"},
            ]:
                fresh = factory()
                with pytest.raises(ValueError):
                    fresh.__setstate__(bad_state)

            # 2. Truncated blobs
            for cut in [0, 1, 4, 8, 16, len(good_blob) // 2, len(good_blob) - 1]:
                fresh = factory()
                with pytest.raises(ValueError):
                    fresh.__setstate__({**state, "snapshot": good_blob[:cut]})

            # 3. Bit-flipped header & payload bytes
            for pos in [0, 3, 4, 8, 12, len(good_blob) // 2, len(good_blob) - 2]:
                mutated = bytearray(good_blob)
                mutated[pos] ^= 0xFF
                fresh = factory()
                with pytest.raises(ValueError):
                    fresh.__setstate__({**state, "snapshot": bytes(mutated)})


class TestM2ConcurrentMultiStream:
    def test_multi_stream_4_streams_bit_exact_all_6_models(self) -> None:
        n_streams = 4
        rng = np.random.RandomState(808)
        arrays = [rng.randn(100, 6) for _ in range(n_streams)]
        uni_arrays = [a[:, 0].copy() for a in arrays]

        configs: list[tuple[str, Any, list[np.ndarray]]] = [
            (
                "StreamKMPlusPlus",
                lambda s: StreamKMPlusPlus(
                    num_clusters=3, coreset_size=16, num_iterations=5, random_state=s
                ),
                arrays,
            ),
            (
                "KNNCAD",
                lambda s: KNNCAD(probationary_period=52),
                uni_arrays,
            ),
            (
                "StandardAbsoluteDeviation",
                lambda s: StandardAbsoluteDeviation(
                    subtracted_statistic="median", absolute=True, window_size=24
                ),
                uni_arrays,
            ),
            (
                "xStream",
                lambda s: xStream(
                    num_components=16, n_chains=10, depth=6, window_size=32, random_state=s
                ),
                arrays,
            ),
            (
                "RSHash",
                lambda s: RSHash(
                    feature_mins=np.full(6, -5.0),
                    feature_maxes=np.full(6, 5.0),
                    decay=0.04,
                    num_components=20,
                    num_hash_fns=2,
                    hash_range=500,
                    random_state=s,
                ),
                arrays,
            ),
            (
                "OnlineIsolationForest",
                lambda s: OnlineIsolationForest(
                    num_trees=10, max_leaf_samples=8, window_size=48, random_state=s
                ),
                arrays,
            ),
        ]

        for name, factory, stream_list in configs:
            par_models = [factory(100 + i) for i in range(n_streams)]
            seq_models = [factory(100 + i) for i in range(n_streams)]

            par_results = run_multi_stream_fit_score(par_models, stream_list)
            seq_results = [seq_models[i].fit_score(stream_list[i]) for i in range(n_streams)]

            assert len(par_results) == n_streams
            for i in range(n_streams):
                np.testing.assert_array_equal(
                    par_results[i],
                    seq_results[i],
                    err_msg=f"{name} stream {i} differed between parallel and sequential",
                )
