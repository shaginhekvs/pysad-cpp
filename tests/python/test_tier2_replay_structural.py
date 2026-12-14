"""Tier-2 RNG-locked structural equivalence tests against upstream PySAD 0.9.0."""

from __future__ import annotations

import numpy as np
import pytest

from pysad_cpp.models import LODA, HalfSpaceTrees, RobustRandomCutForest


def _make_stream(seed: int, n: int = 340, d: int = 6) -> np.ndarray:
    rng = np.random.RandomState(seed)
    X = rng.normal(0.0, 0.75, size=(n, d))
    # Inject outliers across initial, mid-window, and post-eviction phases.
    for idx in [10, 70, 145, 215, 290, 325]:
        if idx < n:
            X[idx] += 3.5 * ((-1) ** idx)
    return X


class TestLODATier2VerifyParity:
    def test_verify_stream_across_window_swaps_and_explain(self) -> None:
        X = _make_stream(seed=11, n=340, d=6)
        m = LODA(
            num_bins=10,
            num_random_cuts=50,
            window_size=64,
            random_state=123,
            backend="verify",
        )
        # Step through 320 points -> crosses 5 window swaps (64 * 5 = 320).
        for i in range(320):
            s = m.fit_score_partial(X[i])
            assert np.isfinite(s)
            if i in (0, 63, 64, 191, 319):
                exp = m.explain_partial(X[i])
                s_exp, exp2 = m.score_explain_partial(X[i])
                assert exp.shape == (6,)
                assert exp2.shape == (6,)
                assert np.isclose(s_exp, m.score_partial(X[i]), rtol=1e-12, atol=1e-12)

        # Batch score on remaining points in verify mode.
        batch_scores = m.score(X[320:])
        assert batch_scores.shape == (20,)
        assert np.all(np.isfinite(batch_scores))

    def test_verify_batch_fit_and_fit_score(self) -> None:
        X = _make_stream(seed=12, n=320, d=5)
        m = LODA(num_bins=8, num_random_cuts=40, window_size=64, random_state=99, backend="verify")
        scores = m.fit_score(X)
        assert scores.shape == (320,)
        assert np.all(np.isfinite(scores))

        m2 = LODA(num_bins=8, num_random_cuts=40, window_size=64, random_state=99, backend="verify")
        m2.fit(X[:200])
        s2 = m2.score(X[200:])
        assert s2.shape == (120,)
        assert np.all(np.isfinite(s2))

    def test_score_partial_zero_leakage_bitwise_snapshot(self) -> None:
        X = _make_stream(seed=13, n=120, d=5)
        m = LODA(num_bins=10, num_random_cuts=30, window_size=40, random_state=7, backend="cpp")
        m.fit(X[:90])

        assert m._cpp is not None
        snap_before = m._cpp.save_snapshot()
        s1 = m.score_partial(X[90])
        s2 = m.score_partial(X[90])
        _, exp = m.score_explain_partial(X[90])
        snap_after = m._cpp.save_snapshot()

        assert s1 == s2
        assert exp.shape == (5,)
        assert snap_before == snap_after


class TestHalfSpaceTreesTier2VerifyParity:
    @pytest.mark.parametrize("random_work_space", [True, False])
    def test_verify_stream_across_window_swaps_and_explain(self, random_work_space: bool) -> None:
        X = _make_stream(seed=21, n=340, d=6)
        mins = np.full(6, -6.0, dtype=np.float64)
        maxes = np.full(6, 6.0, dtype=np.float64)

        m = HalfSpaceTrees(
            feature_mins=mins,
            feature_maxes=maxes,
            window_size=64,
            num_trees=15,
            max_depth=6,
            initial_window_X=X[:32],
            random_work_space=random_work_space,
            random_state=42,
            backend="verify",
        )

        # Crosses 5+ window swaps across 308 additional points.
        for i in range(32, 320):
            s = m.fit_score_partial(X[i])
            assert np.isfinite(s)
            if i in (63, 64, 128, 255, 319):
                exp = m.explain_partial(X[i])
                s_exp, exp2 = m.score_explain_partial(X[i])
                assert exp.shape == (6,)
                assert exp2.shape == (6,)
                assert np.isclose(s_exp, m.score_partial(X[i]), rtol=1e-12, atol=1e-12)

        batch_scores = m.score(X[320:])
        assert batch_scores.shape == (20,)
        assert np.all(np.isfinite(batch_scores))

    def test_verify_batch_fit_score(self) -> None:
        X = _make_stream(seed=22, n=310, d=4)
        m = HalfSpaceTrees(
            feature_mins=np.full(4, -5.0),
            feature_maxes=np.full(4, 5.0),
            window_size=50,
            num_trees=12,
            max_depth=5,
            random_state=17,
            backend="verify",
        )
        scores = m.fit_score(X)
        assert scores.shape == (310,)
        assert np.all(np.isfinite(scores))

    def test_score_partial_zero_leakage_bitwise_snapshot(self) -> None:
        X = _make_stream(seed=23, n=150, d=4)
        m = HalfSpaceTrees(
            feature_mins=np.full(4, -5.0),
            feature_maxes=np.full(4, 5.0),
            window_size=40,
            num_trees=10,
            max_depth=5,
            random_state=19,
            backend="cpp",
        )
        m.fit(X[:100])

        assert m._cpp is not None
        snap_before = m._cpp.save_snapshot()
        s1 = m.score_partial(X[100])
        s2 = m.score_partial(X[100])
        _ = m.explain_partial(X[100])
        _, _ = m.score_explain_partial(X[100])
        snap_after = m._cpp.save_snapshot()

        assert s1 == s2
        assert snap_before == snap_after


class TestRobustRandomCutForestTier2VerifyParity:
    @pytest.mark.parametrize("shingle_size", [1, 3])
    def test_verify_stream_across_tree_evictions(self, shingle_size: int) -> None:
        X = _make_stream(seed=31 + shingle_size, n=330, d=4)
        m = RobustRandomCutForest(
            num_trees=12,
            shingle_size=shingle_size,
            tree_size=32,
            time_decay=0.0,
            random_state=2025,
            backend="verify",
        )
        # 310 points with tree_size=32 crosses ~9x tree capacity evictions.
        for i in range(310):
            s = m.fit_score_partial(X[i])
            assert np.isfinite(s)

        batch_scores = m.score(X[310:])
        assert batch_scores.shape == (20,)
        assert np.all(np.isfinite(batch_scores))

    def test_verify_time_decay_and_batch_fit_score(self) -> None:
        X = _make_stream(seed=35, n=140, d=3)
        m = RobustRandomCutForest(
            num_trees=10,
            shingle_size=2,
            tree_size=24,
            time_decay=0.05,
            random_state=55,
            backend="verify",
        )
        scores = m.fit_score(X)
        assert scores.shape == (140,)
        assert np.all(np.isfinite(scores))

    @pytest.mark.parametrize("shingle_size", [1, 3])
    def test_score_partial_zero_leakage_bitwise_snapshot(self, shingle_size: int) -> None:
        X = _make_stream(seed=36 + shingle_size, n=80, d=4)
        m = RobustRandomCutForest(
            num_trees=8,
            shingle_size=shingle_size,
            tree_size=24,
            time_decay=0.01,
            random_state=77,
            backend="cpp",
        )
        m.fit(X[:50])

        assert m._cpp is not None
        snap_before = m._cpp.save_snapshot()
        s1 = m.score_partial(X[50])
        s2 = m.score_partial(X[50])
        snap_after = m._cpp.save_snapshot()

        assert s1 == s2
        assert snap_before == snap_after
