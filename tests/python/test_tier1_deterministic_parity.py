"""Tier-1 100% deterministic differential parity tests against upstream PySAD."""

from __future__ import annotations

import numpy as np
import pytest
from pysad.models.exact_storm import ExactStorm as PyExactStorm
from pysad.models.median_absolute_deviation import (
    MedianAbsoluteDeviation as PyMedianAbsoluteDeviation,
)
from pysad.models.pewma import PEWMA as PyPEWMA

import pysad_cpp
from pysad_cpp import SimdMode, is_simd_mode_supported, set_simd_mode
from pysad_cpp.models import ExactStorm, MedianAbsoluteDeviation, PEWMA


def _assert_tier1_parity(cpp_scores: np.ndarray, py_scores: np.ndarray, label: str) -> None:
    cpp_arr = np.asarray(cpp_scores, dtype=np.float64)
    py_arr = np.asarray(py_scores, dtype=np.float64)
    assert cpp_arr.shape == py_arr.shape, f"{label}: shape mismatch {cpp_arr.shape} vs {py_arr.shape}"

    both_inf = np.isinf(cpp_arr) & np.isinf(py_arr) & (np.sign(cpp_arr) == np.sign(py_arr))
    finite_mask = ~both_inf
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


def _make_multivariate_stream(seed: int, n: int = 240, d: int = 8) -> np.ndarray:
    rng = np.random.RandomState(seed)
    X = rng.normal(0.0, 1.0, size=(n, d))
    # Inject deterministic outlier spikes across warmup and post-eviction regions.
    outlier_indices = [5, 25, 60, 120, 180, 220]
    for idx in outlier_indices:
        if idx < n:
            X[idx] += 8.0 * ((-1) ** idx)
    return X


def _make_univariate_stream(seed: int, n: int = 240) -> np.ndarray:
    rng = np.random.RandomState(seed)
    x = rng.normal(2.5, 0.8, size=n)
    for idx in [0, 3, 14, 15, 50, 120, 210]:
        if idx < n:
            x[idx] += 12.0 if idx % 2 == 0 else -12.0
    return x


class TestExactStormTier1Parity:
    @pytest.mark.parametrize("max_radius", [2.5, None])
    @pytest.mark.parametrize("d", [1, 4, 16])
    def test_step_by_step_and_batch_parity(self, max_radius: float | None, d: int) -> None:
        X = _make_multivariate_stream(seed=101 + d, n=180, d=d)
        kwargs = dict(
            window_size=40,
            max_radius=max_radius,
            calibration_size=30,
            outlier_fraction=0.05,
        )

        # Step-by-step fit_score_partial parity
        py_step = PyExactStorm(**kwargs)
        cpp_step = ExactStorm(**kwargs, backend="cpp")
        py_scores = np.array([py_step.fit_score_partial(row) for row in X], dtype=np.float64)
        cpp_scores = np.array([cpp_step.fit_score_partial(row) for row in X], dtype=np.float64)
        _assert_tier1_parity(cpp_scores, py_scores, f"ExactStorm step r={max_radius} d={d}")

        if max_radius is None:
            assert cpp_step.radius_ is not None and py_step.radius_ is not None
            assert abs(cpp_step.radius_ - py_step.radius_) <= 1e-11

        # Batch fit_score parity
        py_batch = PyExactStorm(**kwargs)
        cpp_batch = ExactStorm(**kwargs, backend="cpp")
        py_b_scores = py_batch.fit_score(X)
        cpp_b_scores = cpp_batch.fit_score(X)
        _assert_tier1_parity(cpp_b_scores, py_b_scores, f"ExactStorm batch r={max_radius} d={d}")
        _assert_tier1_parity(cpp_b_scores, cpp_scores, f"ExactStorm batch vs step r={max_radius} d={d}")

        # Verify fit + score batch parity after warmup/eviction
        X_test = _make_multivariate_stream(seed=999 + d, n=25, d=d)
        _assert_tier1_parity(
            cpp_batch.score(X_test),
            py_batch.score(X_test),
            f"ExactStorm score batch r={max_radius} d={d}",
        )

    def test_constant_zero_variance_stream(self) -> None:
        X = np.ones((120, 6), dtype=np.float64) * 3.25
        for max_radius in (None, 0.5):
            py_m = PyExactStorm(window_size=32, max_radius=max_radius, calibration_size=24)
            cpp_m = ExactStorm(window_size=32, max_radius=max_radius, calibration_size=24, backend="cpp")
            py_s = py_m.fit_score(X)
            cpp_s = cpp_m.fit_score(X)
            _assert_tier1_parity(cpp_s, py_s, f"ExactStorm constant r={max_radius}")

    def test_score_partial_does_not_mutate_state(self) -> None:
        X = _make_multivariate_stream(seed=77, n=80, d=5)
        m = ExactStorm(window_size=30, max_radius=None, calibration_size=20, backend="cpp")
        m.fit(X[:50])

        assert m._cpp is not None
        snap_before = m._cpp.save_snapshot()
        probe = np.array([1.0, -2.0, 3.0, 0.5, -0.5], dtype=np.float64)
        s1 = m.score_partial(probe)
        s2 = m.score_partial(probe)
        snap_after = m._cpp.save_snapshot()

        assert s1 == s2
        assert snap_before == snap_after


class TestPEWMATier1Parity:
    @pytest.mark.parametrize("alpha,beta,training_period", [(0.99, 1.0, 14), (0.85, 0.5, 1), (0.95, 1.0, 25)])
    def test_step_by_step_and_batch_parity(self, alpha: float, beta: float, training_period: int) -> None:
        x = _make_univariate_stream(seed=202, n=200)
        kwargs = dict(alpha=alpha, beta=beta, training_period=training_period)

        # Warmup before training_period, transition, and post-training steps
        py_step = PyPEWMA(**kwargs)
        cpp_step = PEWMA(**kwargs, backend="cpp")
        py_scores = np.array([py_step.fit_score_partial(v) for v in x], dtype=np.float64)
        cpp_scores = np.array([cpp_step.fit_score_partial(v) for v in x], dtype=np.float64)
        _assert_tier1_parity(cpp_scores, py_scores, f"PEWMA step tp={training_period}")

        assert cpp_step.count_ == py_step.count_
        assert abs(cpp_step.s1_ - py_step.s1_) <= 1e-11
        assert abs(cpp_step.s2_ - py_step.s2_) <= 1e-11

        # Batch fit_score + score parity
        py_batch = PyPEWMA(**kwargs)
        cpp_batch = PEWMA(**kwargs, backend="cpp")
        py_b_scores = py_batch.fit_score(x)
        cpp_b_scores = cpp_batch.fit_score(x)
        _assert_tier1_parity(cpp_b_scores, py_b_scores, f"PEWMA batch tp={training_period}")
        _assert_tier1_parity(cpp_b_scores, cpp_scores, f"PEWMA batch vs step tp={training_period}")

        x_probe = _make_univariate_stream(seed=303, n=30)
        _assert_tier1_parity(cpp_batch.score(x_probe), py_batch.score(x_probe), "PEWMA score batch")

    def test_constant_zero_variance_stream(self) -> None:
        x = np.full(80, 7.0, dtype=np.float64)
        py_m = PyPEWMA(alpha=0.9, beta=1.0, training_period=10)
        cpp_m = PEWMA(alpha=0.9, beta=1.0, training_period=10, backend="cpp")
        _assert_tier1_parity(cpp_m.fit_score(x), py_m.fit_score(x), "PEWMA constant")
        # Also score a shifted outlier after zero-variance stream
        _assert_tier1_parity(
            np.array([cpp_m.score_partial(15.0)]),
            np.array([py_m.score_partial(15.0)]),
            "PEWMA constant -> outlier",
        )

    def test_score_partial_does_not_mutate_state(self) -> None:
        x = _make_univariate_stream(seed=44, n=60)
        m = PEWMA(alpha=0.92, beta=0.8, training_period=10, backend="cpp")
        m.fit(x[:40])

        assert m._cpp is not None
        snap_before = m._cpp.save_snapshot()
        s1 = m.score_partial(9.5)
        s2 = m.score_partial(9.5)
        snap_after = m._cpp.save_snapshot()

        assert s1 == s2
        assert snap_before == snap_after


class TestMADTier1Parity:
    @pytest.mark.parametrize("absolute", [True, False])
    @pytest.mark.parametrize("window_size", [1, 15, 64])
    def test_step_by_step_and_batch_parity(self, absolute: bool, window_size: int) -> None:
        x = _make_univariate_stream(seed=505 + window_size, n=200)
        kwargs = dict(window_size=window_size, absolute=absolute, b=1.4826)

        py_step = PyMedianAbsoluteDeviation(**kwargs)
        cpp_step = MedianAbsoluteDeviation(**kwargs, backend="cpp")
        py_scores = np.array([py_step.fit_score_partial(v) for v in x], dtype=np.float64)
        cpp_scores = np.array([cpp_step.fit_score_partial(v) for v in x], dtype=np.float64)
        _assert_tier1_parity(cpp_scores, py_scores, f"MAD step w={window_size} abs={absolute}")

        py_batch = PyMedianAbsoluteDeviation(**kwargs)
        cpp_batch = MedianAbsoluteDeviation(**kwargs, backend="cpp")
        py_b_scores = py_batch.fit_score(x)
        cpp_b_scores = cpp_batch.fit_score(x)
        _assert_tier1_parity(cpp_b_scores, py_b_scores, f"MAD batch w={window_size} abs={absolute}")
        _assert_tier1_parity(cpp_b_scores, cpp_scores, f"MAD batch vs step w={window_size} abs={absolute}")

        x_probe = _make_univariate_stream(seed=606, n=25)
        _assert_tier1_parity(cpp_batch.score(x_probe), py_batch.score(x_probe), "MAD score batch")

    @pytest.mark.parametrize("absolute", [True, False])
    def test_constant_zero_variance_stream(self, absolute: bool) -> None:
        x = np.full(50, -4.5, dtype=np.float64)
        py_m = PyMedianAbsoluteDeviation(window_size=20, absolute=absolute)
        cpp_m = MedianAbsoluteDeviation(window_size=20, absolute=absolute, backend="cpp")
        _assert_tier1_parity(cpp_m.fit_score(x), py_m.fit_score(x), f"MAD constant abs={absolute}")

        # Score both exact median (0/0 -> 0) and shifted outlier (non-zero / 0 -> +inf or -inf)
        for probe in (-4.5, 10.0, -10.0):
            _assert_tier1_parity(
                np.array([cpp_m.score_partial(probe)]),
                np.array([py_m.score_partial(probe)]),
                f"MAD constant probe={probe} abs={absolute}",
            )

    def test_score_partial_does_not_mutate_state(self) -> None:
        x = _make_univariate_stream(seed=88, n=70)
        m = MedianAbsoluteDeviation(window_size=25, absolute=True, backend="cpp")
        m.fit(x[:45])

        assert m._cpp is not None
        snap_before = m._cpp.save_snapshot()
        s1 = m.score_partial(12.34)
        s2 = m.score_partial(12.34)
        snap_after = m._cpp.save_snapshot()

        assert s1 == s2
        assert snap_before == snap_after


class TestSimdModeTier1Consistency:
    def test_forced_simd_modes_produce_identical_tier1_results(self) -> None:
        X = _make_multivariate_stream(seed=777, n=180, d=17)
        X_probe = _make_multivariate_stream(seed=778, n=40, d=17)
        x_uni = _make_univariate_stream(seed=779, n=180)

        modes = [
            mode
            for mode in (SimdMode.Scalar, SimdMode.Neon, SimdMode.Accelerate)
            if is_simd_mode_supported(mode)
        ]
        assert SimdMode.Scalar in modes

        prev_mode = pysad_cpp.active_simd_mode()
        storm_results: list[tuple[np.ndarray, np.ndarray]] = []
        pewma_results: list[np.ndarray] = []
        mad_results: list[np.ndarray] = []

        try:
            for mode in modes:
                set_simd_mode(mode)
                assert pysad_cpp.active_simd_mode() == mode

                storm = ExactStorm(window_size=50, max_radius=None, calibration_size=30, backend="cpp")
                s_fit = storm.fit_score(X)
                s_score = storm.score(X_probe)
                storm_results.append((s_fit, s_score))

                pewma = PEWMA(alpha=0.95, beta=0.9, training_period=12, backend="cpp")
                pewma_results.append(pewma.fit_score(x_uni))

                mad = MedianAbsoluteDeviation(window_size=32, absolute=False, backend="cpp")
                mad_results.append(mad.fit_score(x_uni))
        finally:
            set_simd_mode(prev_mode)

        ref_fit, ref_score = storm_results[0]
        for idx in range(1, len(modes)):
            _assert_tier1_parity(storm_results[idx][0], ref_fit, f"ExactStorm fit_score {modes[idx]}")
            _assert_tier1_parity(storm_results[idx][1], ref_score, f"ExactStorm score {modes[idx]}")
            _assert_tier1_parity(pewma_results[idx], pewma_results[0], f"PEWMA {modes[idx]}")
            _assert_tier1_parity(mad_results[idx], mad_results[0], f"MAD {modes[idx]}")
