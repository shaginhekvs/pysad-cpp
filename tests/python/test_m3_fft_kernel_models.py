"""Comprehensive M3 test suite: DAMP, OneShotSTL, SAND, EXPoSE parity, interop, pickle, concurrency."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pysad.models as pysad_models
import pysad.models.damp as pysad_damp_mod
import pysad.models.expose as pysad_expose_mod
import pysad.models.sand as pysad_sand_mod
import pysad.transform.preprocessing as pysad_preprocessing
import pysad.transform.preprocessing.one_shot_stl as pysad_onestl_mod
import pytest
from pysad.core.base_model import BaseModel
from pysad.core.base_transformer import BaseTransformer
from pysad.models.damp import DAMP as PyDAMP
from pysad.models.expose import EXPoSE as PyEXPoSE
from pysad.models.sand import SAND as PySAND
from pysad.transform.preprocessing.one_shot_stl import OneShotSTL as PyOneShotSTL
from sklearn.metrics import roc_auc_score

from pysad_cpp import (
    DAMP,
    PEWMA,
    SAND,
    EXPoSE,
    FusedStreamPipeline,
    OneShotSTL,
    run_multi_stream_fit_score,
    unpatch_pysad,
    use_cpp_backend,
)
from pysad_cpp.transforms import ConformalProbabilityCalibrator


# =============================================================================
# Shared Helpers
# =============================================================================


def _assert_parity(
    cpp_arr: np.ndarray,
    py_arr: np.ndarray,
    label: str,
    *,
    atol: float = 1e-9,
    rtol: float = 1e-9,
) -> None:
    cpp_f = np.asarray(cpp_arr, dtype=np.float64)
    py_f = np.asarray(py_arr, dtype=np.float64)
    assert cpp_f.shape == py_f.shape, f"{label}: shape mismatch {cpp_f.shape} vs {py_f.shape}"

    both_inf = np.isinf(cpp_f) & np.isinf(py_f) & (np.sign(cpp_f) == np.sign(py_f))
    both_nan = np.isnan(cpp_f) & np.isnan(py_f)
    finite_mask = ~(both_inf | both_nan)

    assert np.all(np.isfinite(cpp_f[finite_mask])), f"{label}: unexpected non-finite in C++"
    assert np.all(np.isfinite(py_f[finite_mask])), f"{label}: unexpected non-finite in Python"

    if np.any(finite_mask):
        abs_err = np.abs(cpp_f[finite_mask] - py_f[finite_mask])
        max_abs = float(np.max(abs_err))
        assert max_abs <= atol, f"{label}: max_abs_err={max_abs:.3e} > {atol:.3e}"

        nonzero = np.abs(py_f[finite_mask]) > atol
        if np.any(nonzero):
            rel_err = abs_err[nonzero] / np.abs(py_f[finite_mask][nonzero])
            max_rel = float(np.max(rel_err))
            assert max_rel <= rtol, f"{label}: max_rel_err={max_rel:.3e} > {rtol:.3e}"


def _make_periodic_trend_spike_signal(
    seed: int,
    n: int = 160,
    period: int = 12,
    *,
    phase_shift_at: int | None = None,
) -> np.ndarray:
    rng = np.random.RandomState(seed)
    t = np.arange(n, dtype=np.float64)
    sig = 2.0 * np.sin(2.0 * np.pi * t / float(period)) + 0.05 * t + rng.normal(0.0, 0.08, size=n)
    if phase_shift_at is not None and phase_shift_at < n:
        t_tail = t[phase_shift_at:]
        sig[phase_shift_at:] = (
            2.0 * np.sin(2.0 * np.pi * (t_tail + 5.0) / float(period))
            + 0.05 * t_tail
            + rng.normal(0.0, 0.08, size=n - phase_shift_at)
        )
    for idx in (70, 125):
        if idx < n:
            sig[idx] += 8.0 if idx % 2 == 0 else -8.0
    return sig


def _make_multivariate_stream(seed: int, n: int = 120, d: int = 6) -> np.ndarray:
    rng = np.random.RandomState(seed)
    X = rng.normal(0.0, 0.65, size=(n, d))
    for idx in (12, 37, 68, 95, 112):
        if idx < n:
            X[idx] += 3.5 * ((-1) ** idx)
    return X


def _make_tier3_expose_stream(seed: int, n: int = 400, d: int = 6) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    X = rng.normal(0.0, 0.5, size=(n, d))
    y = np.zeros(n, dtype=np.int64)
    n_outliers = int(0.05 * n)
    outlier_idx = rng.choice(np.arange(80, n), size=n_outliers, replace=False)
    y[outlier_idx] = 1
    X[outlier_idx] = rng.normal(1.5, 0.8, size=(n_outliers, d))
    return X, y


def _make_tier3_sand_stream(seed: int, n: int = 300) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    t = np.arange(n, dtype=np.float64)
    x = np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0.0, 0.05, size=n)
    y = np.zeros(n, dtype=np.int64)
    shapelet = np.array([2.5, -3.5, 4.0, -4.0, 3.5, -2.5, 3.0, -2.0], dtype=np.float64)
    for idx in (110, 175, 240):
        x[idx : idx + 8] += shapelet
        y[idx : idx + 8] = 1
    return x, y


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


# =============================================================================
# 1. Tier-1 Deterministic Parity vs pysad==0.9.0 (DAMP & OneShotSTL)
# =============================================================================


class TestDAMPTier1Parity:
    def test_warmup_post_warmup_batch_and_verify_parity(self) -> None:
        sig = _make_periodic_trend_spike_signal(seed=101, n=180, period=16)

        py_step = PyDAMP(window_length=16, history_size=200, probationary_period=48)
        cpp_step = DAMP(window_length=16, history_size=200, probationary_period=48, backend="cpp")

        py_scores = np.array([py_step.fit_score_partial(v) for v in sig], dtype=np.float64)
        cpp_scores = np.array([cpp_step.fit_score_partial(v) for v in sig], dtype=np.float64)

        # Warmup during probationary_period must return exact 0.0.
        assert np.all(cpp_scores[:48] == 0.0)
        assert np.all(py_scores[:48] == 0.0)
        _assert_parity(cpp_scores, py_scores, "DAMP fit_score_partial", atol=1e-9, rtol=1e-9)

        # Batch fit_score and score parity.
        py_batch = PyDAMP(window_length=16, history_size=200, probationary_period=48)
        cpp_batch = DAMP(window_length=16, history_size=200, probationary_period=48, backend="cpp")
        py_b_scores = np.asarray(py_batch.fit_score(sig), dtype=np.float64)
        cpp_b_scores = cpp_batch.fit_score(sig)
        _assert_parity(cpp_b_scores, py_b_scores, "DAMP batch fit_score", atol=1e-9, rtol=1e-9)
        _assert_parity(cpp_b_scores, cpp_scores, "DAMP batch vs step", atol=1e-12, rtol=1e-12)

        probe = _make_periodic_trend_spike_signal(seed=202, n=40, period=16)
        _assert_parity(
            cpp_batch.score(probe),
            np.asarray(py_batch.score(probe), dtype=np.float64),
            "DAMP batch score",
            atol=1e-9,
            rtol=1e-9,
        )

        # Verify backend end-to-end.
        ver = DAMP(window_length=16, history_size=200, probationary_period=48, backend="verify")
        ver_scores = ver.fit_score(sig)
        _assert_parity(ver_scores, py_scores, "DAMP verify fit_score", atol=1e-9, rtol=1e-9)
        _assert_parity(
            ver.score(probe),
            np.asarray(py_batch.score(probe), dtype=np.float64),
            "DAMP verify score",
            atol=1e-9,
            rtol=1e-9,
        )

    def test_constant_subsequences_and_score_partial_snapshot_invariance(self) -> None:
        # Constant stream + mixed constant plateaus exercises zero-variance subsequences.
        x_const = np.full(110, 3.25, dtype=np.float64)
        py_c = PyDAMP(window_length=16, history_size=200, probationary_period=48)
        cpp_c = DAMP(window_length=16, history_size=200, probationary_period=48, backend="cpp")
        _assert_parity(
            cpp_c.fit_score(x_const),
            np.asarray(py_c.fit_score(x_const), dtype=np.float64),
            "DAMP constant stream",
            atol=1e-9,
            rtol=1e-9,
        )

        rng = np.random.RandomState(33)
        x_plateaus = np.concatenate(
            [
                rng.normal(0.0, 0.5, size=55),
                np.full(25, 2.0, dtype=np.float64),
                rng.normal(0.0, 0.5, size=30),
                np.full(25, -4.0, dtype=np.float64),
            ]
        )
        py_p = PyDAMP(window_length=16, history_size=200, probationary_period=48)
        cpp_p = DAMP(window_length=16, history_size=200, probationary_period=48, backend="cpp")
        _assert_parity(
            cpp_p.fit_score(x_plateaus),
            np.asarray(py_p.fit_score(x_plateaus), dtype=np.float64),
            "DAMP constant plateaus",
            atol=1e-9,
            rtol=1e-9,
        )

        # Bitwise snapshot invariance for score_partial.
        sig = _make_periodic_trend_spike_signal(seed=77, n=90, period=16)
        m = DAMP(window_length=16, history_size=200, probationary_period=48, backend="cpp")
        m.fit(sig[:75])
        snap_before = m.save_snapshot()
        s1 = m.score_partial(25.0)
        s2 = m.score_partial(25.0)
        s_norm = m.score_partial(float(sig[75]))
        snap_after = m.save_snapshot()

        assert s1 == s2
        assert np.isfinite(s1) and np.isfinite(s_norm)
        assert snap_before == snap_after


class TestOneShotSTLTier1Parity:
    @pytest.mark.parametrize("shift_window", [0, 3])
    def test_warmup_post_warmup_batch_and_verify_parity(self, shift_window: int) -> None:
        sig = _make_periodic_trend_spike_signal(
            seed=42, n=160, period=12, phase_shift_at=100
        )
        kwargs = dict(
            period=12,
            lam=1.0,
            num_init_periods=4,
            num_iterations=8,
            shift_window=shift_window,
        )

        py_step = PyOneShotSTL(**kwargs)
        cpp_step = OneShotSTL(**kwargs, backend="cpp")
        py_out = np.array([py_step.fit_transform_partial(v) for v in sig], dtype=np.float64)
        cpp_out = np.array([cpp_step.fit_transform_partial(v) for v in sig], dtype=np.float64)

        # Warmup over num_init_periods * period = 48 points must return [0.0].
        assert np.all(cpp_out[:48] == 0.0)
        assert np.all(py_out[:48] == 0.0)
        _assert_parity(
            cpp_out,
            py_out,
            f"OneShotSTL fit_transform_partial shift_window={shift_window}",
            atol=1e-7,
            rtol=1e-7,
        )

        # Batch fit_transform and verify mode.
        py_batch = PyOneShotSTL(**kwargs)
        cpp_batch = OneShotSTL(**kwargs, backend="cpp")
        py_b_out = np.asarray(py_batch.fit_transform(sig), dtype=np.float64)
        cpp_b_out = cpp_batch.fit_transform(sig)
        _assert_parity(
            cpp_b_out,
            py_b_out,
            f"OneShotSTL batch fit_transform shift_window={shift_window}",
            atol=1e-7,
            rtol=1e-7,
        )
        _assert_parity(cpp_b_out, cpp_out, "OneShotSTL batch vs step", atol=1e-12, rtol=1e-12)

        probe = _make_periodic_trend_spike_signal(seed=99, n=36, period=12)
        _assert_parity(
            cpp_batch.transform(probe),
            np.asarray(py_batch.transform(probe), dtype=np.float64),
            f"OneShotSTL batch transform shift_window={shift_window}",
            atol=1e-7,
            rtol=1e-7,
        )

        ver = OneShotSTL(**kwargs, backend="verify")
        ver_out = ver.fit_transform(sig)
        _assert_parity(ver_out, py_b_out, f"OneShotSTL verify sw={shift_window}", atol=1e-7, rtol=1e-7)

    def test_transform_partial_bitwise_snapshot_invariance(self) -> None:
        sig = _make_periodic_trend_spike_signal(seed=55, n=100, period=12)
        stl = OneShotSTL(
            period=12,
            lam=1.0,
            num_init_periods=4,
            num_iterations=8,
            shift_window=3,
            backend="cpp",
        )
        stl.fit(sig[:72])
        snap_before = stl.save_snapshot()
        r1 = stl.transform_partial(12.5)
        r2 = stl.transform_partial(12.5)
        r3 = stl.transform_partial(float(sig[72]))
        snap_after = stl.save_snapshot()

        assert r1.shape == (1,) and r3.shape == (1,)
        np.testing.assert_array_equal(r1, r2)
        assert snap_before == snap_after


# =============================================================================
# 2. Tier-2 backend="verify" Structural Equivalence (SAND & EXPoSE)
# =============================================================================


class TestM3Tier2VerifyStructuralEquivalence:
    def test_sand_verify_across_batch_updates_and_pruning(self) -> None:
        # Construct 150-point stream with an early distinct burst so batch updates + pruning are exercised.
        rng = np.random.RandomState(7)
        t = np.arange(150, dtype=np.float64)
        sig = np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0.0, 0.08, size=150)
        sig[10:18] += np.array([3.0, -3.0, 3.0, -3.0, 3.0, -3.0, 3.0, -3.0])
        sig[135] += 5.0

        m = SAND(
            subsequence_length=8,
            centroid_length=24,
            num_clusters=3,
            batch_size=64,
            alpha=0.5,
            min_weight=0.05,
            random_state=7,
            backend="verify",
        )
        # 135 points crosses 2 batch updates (at 64 and 128) + weight decay / pruning.
        for i in range(135):
            s = m.fit_score_partial(sig[i])
            assert np.isfinite(s)
        tail_scores = m.score(sig[135:])
        assert tail_scores.shape == (15,)
        assert np.all(np.isfinite(tail_scores))

        # Batch fit_score & fit+score in verify mode.
        m2 = SAND(
            subsequence_length=8,
            centroid_length=24,
            num_clusters=3,
            batch_size=64,
            alpha=0.5,
            min_weight=0.05,
            random_state=7,
            backend="verify",
        )
        assert m2.fit_score(sig).shape == (150,)

        m3 = SAND(
            subsequence_length=8,
            centroid_length=24,
            num_clusters=3,
            batch_size=64,
            alpha=0.5,
            min_weight=0.05,
            random_state=7,
            backend="verify",
        )
        m3.fit(sig[:130])
        assert m3.score(sig[130:]).shape == (20,)

        # Native C++ score_partial bitwise snapshot invariance.
        m_cpp = SAND(
            subsequence_length=8,
            centroid_length=24,
            num_clusters=3,
            batch_size=64,
            alpha=0.5,
            min_weight=0.05,
            random_state=7,
            backend="cpp",
        )
        m_cpp.fit(sig[:135])
        snap_before = m_cpp.save_snapshot()
        assert m_cpp.score_partial(9.5) == m_cpp.score_partial(9.5)
        assert m_cpp.save_snapshot() == snap_before

    @pytest.mark.parametrize("decay", [None, 0.05])
    def test_expose_verify_equivalence(self, decay: float | None) -> None:
        X = _make_multivariate_stream(seed=11, n=120, d=6)

        m = EXPoSE(
            num_random_features=200,
            gamma=0.5,
            decay=decay,
            random_state=11,
            backend="verify",
        )
        for i in range(100):
            s = m.fit_score_partial(X[i])
            assert np.isfinite(s)
        tail_scores = m.score(X[100:])
        assert tail_scores.shape == (20,)
        assert np.all(np.isfinite(tail_scores))

        m2 = EXPoSE(
            num_random_features=200,
            gamma=0.5,
            decay=decay,
            random_state=11,
            backend="verify",
        )
        assert m2.fit_score(X).shape == (120,)

        m3 = EXPoSE(
            num_random_features=200,
            gamma=0.5,
            decay=decay,
            random_state=11,
            backend="verify",
        )
        m3.fit(X[:90])
        assert m3.score(X[90:]).shape == (30,)

        # Native C++ score_partial bitwise snapshot invariance.
        m_cpp = EXPoSE(
            num_random_features=200,
            gamma=0.5,
            decay=decay,
            random_state=11,
            backend="cpp",
        )
        m_cpp.fit(X[:80])
        snap_before = m_cpp.save_snapshot()
        assert m_cpp.score_partial(X[80]) == m_cpp.score_partial(X[80])
        assert m_cpp.save_snapshot() == snap_before


# =============================================================================
# 3. Tier-3 Statistical AUROC Proof (10 seeds each)
# =============================================================================


TIER3_SEEDS = 10


@pytest.mark.parametrize(
    "model_name,data_factory,py_factory,cpp_factory,min_auroc",
    [
        (
            "EXPoSE",
            lambda s: _make_tier3_expose_stream(seed=1000 + s, n=400, d=6),
            lambda s: PyEXPoSE(num_random_features=200, gamma=0.5, random_state=s),
            lambda s: EXPoSE(num_random_features=200, gamma=0.5, random_state=s, backend="cpp"),
            0.90,
        ),
        (
            "SAND",
            lambda s: _make_tier3_sand_stream(seed=3000 + s, n=300),
            lambda s: PySAND(
                subsequence_length=8,
                centroid_length=24,
                num_clusters=3,
                batch_size=64,
                alpha=0.5,
                min_weight=0.05,
                random_state=s,
            ),
            lambda s: SAND(
                subsequence_length=8,
                centroid_length=24,
                num_clusters=3,
                batch_size=64,
                alpha=0.5,
                min_weight=0.05,
                random_state=s,
                backend="cpp",
            ),
            0.85,
        ),
    ],
)
def test_tier3_statistical_auroc_parity_10_seeds(
    model_name: str,
    data_factory: Any,
    py_factory: Any,
    cpp_factory: Any,
    min_auroc: float,
) -> None:
    py_aurocs = np.empty(TIER3_SEEDS, dtype=np.float64)
    cpp_aurocs = np.empty(TIER3_SEEDS, dtype=np.float64)

    for i in range(TIER3_SEEDS):
        X, y = data_factory(i)
        model_seed = 2000 + i
        py_scores = np.asarray(py_factory(model_seed).fit_score(X), dtype=np.float64)
        cpp_scores = cpp_factory(model_seed).fit_score(X)
        py_aurocs[i] = float(roc_auc_score(y, py_scores))
        cpp_aurocs[i] = float(roc_auc_score(y, cpp_scores))

    diffs = cpp_aurocs - py_aurocs
    py_mean = float(np.mean(py_aurocs))
    cpp_mean = float(np.mean(cpp_aurocs))
    mean_delta = float(np.mean(diffs))
    ci_lo, ci_hi = _paired_bootstrap_ci(diffs)

    print(
        f"\n[Tier-3 M3 {model_name}] seeds={TIER3_SEEDS} "
        f"py_auroc={py_mean:.5f} cpp_auroc={cpp_mean:.5f} "
        f"mean_delta={mean_delta:+.5f} 95%_CI=[{ci_lo:+.5f}, {ci_hi:+.5f}]"
    )

    assert py_mean > min_auroc, f"{model_name}: py_auroc={py_mean:.4f} <= {min_auroc}"
    assert cpp_mean > min_auroc, f"{model_name}: cpp_auroc={cpp_mean:.4f} <= {min_auroc}"
    assert abs(mean_delta) <= 0.025, f"{model_name}: |mean_delta|={abs(mean_delta):.5f} > 0.025"
    assert (ci_lo <= 0.0 <= ci_hi) or (mean_delta >= -0.02), (
        f"{model_name}: paired bootstrap 95% CI [{ci_lo:+.5f}, {ci_hi:+.5f}] indicates regression"
    )


# =============================================================================
# 4. Drop-In Interop, Pipelines, Pickle, Security & Concurrency
# =============================================================================


class TestM3DropInInteropAndPatching:
    def test_base_class_inheritance_all_m3_classes(self) -> None:
        damp = DAMP(window_length=16, history_size=200, probationary_period=48)
        sand = SAND(
            subsequence_length=8,
            centroid_length=24,
            num_clusters=3,
            batch_size=64,
            random_state=7,
        )
        expose = EXPoSE(num_random_features=200, gamma=0.5, random_state=11)
        stl = OneShotSTL(period=12)

        for name, m in (("DAMP", damp), ("SAND", sand), ("EXPoSE", expose)):
            assert isinstance(m, BaseModel), f"{name} must inherit BaseModel"
            assert getattr(m, "_is_cpp_accelerated", False) is True

        assert isinstance(stl, BaseTransformer)
        assert getattr(stl, "_is_cpp_accelerated", False) is True

    def test_use_cpp_backend_patches_m3_classes_and_restores(self) -> None:
        unpatch_pysad()
        assert pysad_models.DAMP is PyDAMP
        assert pysad_damp_mod.DAMP is PyDAMP
        assert pysad_models.SAND is PySAND
        assert pysad_sand_mod.SAND is PySAND
        assert pysad_models.EXPoSE is PyEXPoSE
        assert pysad_expose_mod.EXPoSE is PyEXPoSE
        assert pysad_preprocessing.OneShotSTL is PyOneShotSTL
        assert pysad_onestl_mod.OneShotSTL is PyOneShotSTL

        with use_cpp_backend("cpp"):
            assert pysad_models.DAMP is DAMP
            assert pysad_damp_mod.DAMP is DAMP
            assert pysad_models.SAND is SAND
            assert pysad_sand_mod.SAND is SAND
            assert pysad_models.EXPoSE is EXPoSE
            assert pysad_expose_mod.EXPoSE is EXPoSE
            assert pysad_preprocessing.OneShotSTL is OneShotSTL
            assert pysad_onestl_mod.OneShotSTL is OneShotSTL

            d = pysad_models.DAMP(window_length=8)
            s = pysad_models.SAND(subsequence_length=8, centroid_length=24, num_clusters=3, batch_size=32)
            e = pysad_models.EXPoSE(num_random_features=50)
            o = pysad_preprocessing.OneShotSTL(period=12)
            assert isinstance(d, DAMP) and d.backend == "cpp"
            assert isinstance(s, SAND) and s.backend == "cpp"
            assert isinstance(e, EXPoSE) and e.backend == "cpp"
            assert isinstance(o, OneShotSTL) and o.backend == "cpp"

            with use_cpp_backend("verify"):
                assert pysad_models.DAMP(window_length=8).backend == "verify"
                assert pysad_preprocessing.OneShotSTL(period=12).backend == "verify"

            assert pysad_models.DAMP(window_length=8).backend == "cpp"
            assert pysad_preprocessing.OneShotSTL(period=12).backend == "cpp"

        assert pysad_models.DAMP is PyDAMP
        assert pysad_damp_mod.DAMP is PyDAMP
        assert pysad_models.SAND is PySAND
        assert pysad_sand_mod.SAND is PySAND
        assert pysad_models.EXPoSE is PyEXPoSE
        assert pysad_expose_mod.EXPoSE is PyEXPoSE
        assert pysad_preprocessing.OneShotSTL is PyOneShotSTL
        assert pysad_onestl_mod.OneShotSTL is PyOneShotSTL

        # Exception safety.
        try:
            with pytest.raises(RuntimeError, match="abort"):
                with use_cpp_backend("cpp"):
                    assert pysad_preprocessing.OneShotSTL is OneShotSTL
                    raise RuntimeError("abort")
        finally:
            unpatch_pysad()
        assert pysad_preprocessing.OneShotSTL is PyOneShotSTL
        assert pysad_models.DAMP is PyDAMP


class TestM3FusedStreamPipeline:
    def test_onestl_pewma_conformal_fused_pipeline(self) -> None:
        sig = _make_periodic_trend_spike_signal(seed=707, n=140, period=12)

        pipe_batch = (
            OneShotSTL(12)
            | PEWMA(alpha=0.9, beta=1.0, training_period=12)
            | ConformalProbabilityCalibrator(50)
        )
        pipe_step = (
            OneShotSTL(12)
            | PEWMA(alpha=0.9, beta=1.0, training_period=12)
            | ConformalProbabilityCalibrator(50)
        )

        assert isinstance(pipe_batch, FusedStreamPipeline)
        assert pipe_batch.partition_summary() == [
            ("cpp", ["OneShotSTL", "PEWMA", "ConformalProbabilityCalibrator"])
        ]

        batch_probs = pipe_batch.fit_score(sig)
        step_probs = np.array([pipe_step.fit_score_partial(v) for v in sig], dtype=np.float64)
        assert batch_probs.shape == (len(sig),)
        assert np.all((batch_probs >= 0.0) & (batch_probs <= 1.0))
        np.testing.assert_allclose(batch_probs, step_probs, rtol=1e-12, atol=1e-12)

        probe = _make_periodic_trend_spike_signal(seed=708, n=20, period=12)
        np.testing.assert_allclose(
            pipe_batch.score(probe),
            np.array([pipe_step.score_partial(v) for v in probe], dtype=np.float64),
            rtol=1e-12,
            atol=1e-12,
        )


class TestM3PickleAndSnapshotSecurity:
    def test_pickle_roundtrip_continuation_parity_all_4_classes(self) -> None:
        sig = _make_periodic_trend_spike_signal(seed=501, n=160, period=12)
        X_multi = _make_multivariate_stream(seed=502, n=120, d=6)

        # 1. DAMP
        damp = DAMP(window_length=16, history_size=200, probationary_period=48, backend="cpp")
        damp.fit(sig[:100])
        damp_rest = pickle.loads(pickle.dumps(damp))
        for i in range(100, 140):
            assert damp.fit_score_partial(sig[i]) == pytest.approx(
                damp_rest.fit_score_partial(sig[i]), rel=1e-12, abs=1e-12
            )
        np.testing.assert_allclose(damp.score(sig[140:]), damp_rest.score(sig[140:]), rtol=1e-12, atol=1e-12)

        # 2. SAND
        sand = SAND(
            subsequence_length=8,
            centroid_length=24,
            num_clusters=3,
            batch_size=64,
            alpha=0.5,
            min_weight=0.05,
            random_state=7,
            backend="cpp",
        )
        sand.fit(sig[:100])
        sand_rest = pickle.loads(pickle.dumps(sand))
        for i in range(100, 140):
            assert sand.fit_score_partial(sig[i]) == pytest.approx(
                sand_rest.fit_score_partial(sig[i]), rel=1e-12, abs=1e-12
            )
        np.testing.assert_allclose(sand.score(sig[140:]), sand_rest.score(sig[140:]), rtol=1e-12, atol=1e-12)

        # 3. EXPoSE
        expose = EXPoSE(num_random_features=200, gamma=0.5, decay=0.05, random_state=11, backend="cpp")
        expose.fit(X_multi[:80])
        expose_rest = pickle.loads(pickle.dumps(expose))
        for i in range(80, 105):
            assert expose.fit_score_partial(X_multi[i]) == pytest.approx(
                expose_rest.fit_score_partial(X_multi[i]), rel=1e-12, abs=1e-12
            )
        np.testing.assert_allclose(
            expose.score(X_multi[105:]), expose_rest.score(X_multi[105:]), rtol=1e-12, atol=1e-12
        )

        # 4. OneShotSTL
        stl = OneShotSTL(
            period=12, lam=1.0, num_init_periods=4, num_iterations=8, shift_window=3, backend="cpp"
        )
        stl.fit(sig[:100])
        stl_rest = pickle.loads(pickle.dumps(stl))
        for i in range(100, 140):
            np.testing.assert_allclose(
                stl.fit_transform_partial(sig[i]),
                stl_rest.fit_transform_partial(sig[i]),
                rtol=1e-12,
                atol=1e-12,
            )
        np.testing.assert_allclose(
            stl.transform(sig[140:]), stl_rest.transform(sig[140:]), rtol=1e-12, atol=1e-12
        )

    def test_hostile_corrupted_truncated_bitflipped_snapshots_raise_value_error(self) -> None:
        sig = _make_periodic_trend_spike_signal(seed=601, n=120, period=12)
        X_multi = _make_multivariate_stream(seed=602, n=80, d=6)

        damp = DAMP(window_length=16, history_size=200, probationary_period=48, backend="cpp")
        damp.fit(sig[:80])

        sand = SAND(
            subsequence_length=8,
            centroid_length=24,
            num_clusters=3,
            batch_size=64,
            alpha=0.5,
            min_weight=0.05,
            random_state=7,
            backend="cpp",
        )
        sand.fit(sig[:80])

        expose = EXPoSE(num_random_features=200, gamma=0.5, decay=0.05, random_state=11, backend="cpp")
        expose.fit(X_multi[:60])

        stl = OneShotSTL(
            period=12, lam=1.0, num_init_periods=4, num_iterations=8, shift_window=3, backend="cpp"
        )
        stl.fit(sig[:80])

        targets: list[tuple[str, Any, Any, list[Any]]] = [
            (
                "DAMP",
                damp,
                lambda: DAMP(16, 200, 48),
                [
                    "not-a-dict",
                    {**damp.__getstate__(), "model_type": "WrongModelName"},
                    {**damp.__getstate__(), "snapshot": 12345},
                ],
            ),
            (
                "SAND",
                sand,
                lambda: SAND(8, 24, 3, 64),
                [
                    "not-a-dict",
                    {**sand.__getstate__(), "model_type": "WrongModelName"},
                    {**sand.__getstate__(), "snapshot": 12345},
                ],
            ),
            (
                "EXPoSE",
                expose,
                lambda: EXPoSE(200, 0.5),
                [
                    "not-a-dict",
                    {**expose.__getstate__(), "model_type": "WrongModelName"},
                    {**expose.__getstate__(), "snapshot": 12345},
                ],
            ),
            (
                "OneShotSTL",
                stl,
                lambda: OneShotSTL(12),
                [
                    "not-a-dict",
                    {**stl.__getstate__(), "transform": "WrongTransformName"},
                    {**stl.__getstate__(), "format": "pysad_cpp_v999"},
                    {**stl.__getstate__(), "snapshot": 12345},
                ],
            ),
        ]

        for name, obj, factory, bad_states in targets:
            state = obj.__getstate__()
            good_blob = state["snapshot"]
            assert isinstance(good_blob, bytes) and len(good_blob) > 16, f"{name} invalid snapshot"

            for bad_state in bad_states:
                fresh = factory()
                with pytest.raises(ValueError):
                    fresh.__setstate__(bad_state)

            for cut in [0, 1, 4, 8, 16, len(good_blob) // 2, len(good_blob) - 1]:
                fresh = factory()
                with pytest.raises(ValueError):
                    fresh.__setstate__({**state, "snapshot": good_blob[:cut]})

            for pos in [0, 3, 4, 8, 12, len(good_blob) // 2, len(good_blob) - 2]:
                mutated = bytearray(good_blob)
                mutated[pos] ^= 0xFF
                fresh = factory()
                with pytest.raises(ValueError):
                    fresh.__setstate__({**state, "snapshot": bytes(mutated)})


class TestM3ConcurrentMultiStream:
    def test_multi_stream_4_streams_bit_exact_damp_sand_expose(self) -> None:
        n_streams = 4
        uni_arrays = [
            _make_periodic_trend_spike_signal(seed=900 + i, n=150, period=12)
            for i in range(n_streams)
        ]
        multi_arrays = [
            _make_multivariate_stream(seed=950 + i, n=120, d=6)
            for i in range(n_streams)
        ]

        configs: list[tuple[str, Any, list[np.ndarray]]] = [
            (
                "DAMP",
                lambda _s: DAMP(window_length=16, history_size=200, probationary_period=48),
                uni_arrays,
            ),
            (
                "SAND",
                lambda s: SAND(
                    subsequence_length=8,
                    centroid_length=24,
                    num_clusters=3,
                    batch_size=64,
                    alpha=0.5,
                    min_weight=0.05,
                    random_state=s,
                ),
                uni_arrays,
            ),
            (
                "EXPoSE",
                lambda s: EXPoSE(
                    num_random_features=200,
                    gamma=0.5,
                    decay=0.05,
                    random_state=s,
                ),
                multi_arrays,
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
