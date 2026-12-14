"""Drop-in interoperability, pipeline fusion, serialization, security, Arrow, and multi-stream tests."""

from __future__ import annotations

import ctypes
import pickle
from typing import Any

import numpy as np
import pysad.models as pysad_models
import pytest
from pysad.core.base_model import BaseModel
from pysad.core.base_postprocessor import BasePostprocessor
from pysad.core.base_transformer import BaseTransformer
from pysad.models.exact_storm import ExactStorm as OrigExactStorm
from pysad.models.half_space_trees import HalfSpaceTrees as OrigHalfSpaceTrees
from pysad.models.loda import LODA as OrigLODA
from pysad.models.median_absolute_deviation import (
    MedianAbsoluteDeviation as OrigMedianAbsoluteDeviation,
)
from pysad.models.pewma import PEWMA as OrigPEWMA
from pysad.models.robust_random_cut_forest import (
    RobustRandomCutForest as OrigRobustRandomCutForest,
)
from pysad.transform.postprocessing import ZScorePostprocessor
from pysad.transform.preprocessing import IdentityScaler

import pysad_cpp
from pysad_cpp import (
    FusedStreamPipeline,
    patch_pysad,
    run_multi_stream_fit_score,
    unpatch_pysad,
    use_cpp_backend,
)
from pysad_cpp._arrow import _ArrowArray, _ArrowSchema
from pysad_cpp.models import (
    LODA,
    PEWMA,
    ExactStorm,
    HalfSpaceTrees,
    MedianAbsoluteDeviation,
    RobustRandomCutForest,
)

_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.restype = ctypes.py_object
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]


# =============================================================================
# Helpers
# =============================================================================


def _make_all_models(seed: int = 42) -> list[tuple[str, BaseModel, bool]]:
    """Returns (name, model, is_univariate) for all 6 C++ models."""
    return [
        ("LODA", LODA(num_bins=8, num_random_cuts=25, window_size=32, random_state=seed), False),
        (
            "HalfSpaceTrees",
            HalfSpaceTrees(
                feature_mins=[-5.0, -5.0, -5.0, -5.0],
                feature_maxes=[5.0, 5.0, 5.0, 5.0],
                window_size=32,
                num_trees=10,
                max_depth=5,
                random_state=seed,
            ),
            False,
        ),
        (
            "RobustRandomCutForest",
            RobustRandomCutForest(num_trees=8, shingle_size=1, tree_size=24, random_state=seed),
            False,
        ),
        (
            "ExactStorm",
            ExactStorm(window_size=32, max_radius=None, calibration_size=16),
            False,
        ),
        ("PEWMA", PEWMA(alpha=0.92, beta=1.0, training_period=8), True),
        ("MedianAbsoluteDeviation", MedianAbsoluteDeviation(window_size=24, absolute=True), True),
    ]


class _CustomPythonModel(BaseModel):
    """Minimal custom Python BaseModel subclass verifying mixed pipeline interop."""

    def __init__(self, weights: np.ndarray) -> None:
        self.weights = np.asarray(weights, dtype=np.float64)
        self.seen: int = 0
        self.running_mean = np.zeros_like(self.weights)

    def fit_partial(self, X: Any, y: int | None = None) -> _CustomPythonModel:
        arr = np.asarray(X, dtype=np.float64)
        self.seen += 1
        self.running_mean += (arr - self.running_mean) / self.seen
        return self

    def score_partial(self, X: Any) -> float:
        arr = np.asarray(X, dtype=np.float64)
        return float(np.dot(np.abs(arr - self.running_mean), self.weights))


class _CppTaggedTransformer(BaseTransformer):
    """Test transformer tagged as a native C++ stage for 3-segment FusedStreamPipeline testing."""

    _is_cpp_accelerated = True
    backend = "cpp"

    def __init__(self, scale: float = 2.0) -> None:
        super().__init__(output_dims=-1)
        self.scale = scale

    def fit_partial(self, X: Any, y: int | None = None) -> _CppTaggedTransformer:
        return self

    def transform_partial(self, X: Any) -> np.ndarray:
        return np.asarray(X, dtype=np.float64) * self.scale

    def transform(self, X: Any) -> np.ndarray:
        return np.asarray(X, dtype=np.float64) * self.scale


class _CppTaggedPostprocessor(BasePostprocessor):
    """Test postprocessor tagged as a native C++ stage for 3-segment FusedStreamPipeline testing."""

    _is_cpp_accelerated = True
    backend = "cpp"

    def __init__(self, offset: float = 1.5) -> None:
        super().__init__()
        self.offset = offset

    def fit_partial(self, S: float) -> _CppTaggedPostprocessor:
        return self

    def transform_partial(self, S: float) -> float:
        return float(S) + self.offset

    def transform(self, S: Any) -> np.ndarray:
        return np.asarray(S, dtype=np.float64) + self.offset


class _MockArrowFixedSizeList:
    """Zero-copy FixedSizeList (+w:<D>) float64 Arrow C Data Interface exporter."""

    def __init__(self, arr: np.ndarray, *, null_count: int = 0) -> None:
        arr = np.ascontiguousarray(arr, dtype=np.float64)
        assert arr.ndim == 2
        n_rows, n_cols = arr.shape
        self._arr = arr
        self._child_schema = _ArrowSchema(
            format=b"g",
            name=None,
            metadata=None,
            flags=0,
            n_children=0,
            children=None,
            dictionary=None,
            release=None,
            private_data=None,
        )
        self._child_schema_ptr = ctypes.pointer(self._child_schema)
        self._parent_schema = _ArrowSchema(
            format=f"+w:{n_cols}".encode("ascii"),
            name=None,
            metadata=None,
            flags=0,
            n_children=1,
            children=ctypes.pointer(self._child_schema_ptr),
            dictionary=None,
            release=None,
            private_data=None,
        )
        self._child_bufs = (ctypes.c_void_p * 2)(0, arr.ctypes.data)
        self._child_array = _ArrowArray(
            length=n_rows * n_cols,
            null_count=0,
            offset=0,
            n_buffers=2,
            n_children=0,
            buffers=self._child_bufs,
            children=None,
            dictionary=None,
            release=None,
            private_data=None,
        )
        self._child_array_ptr = ctypes.pointer(self._child_array)
        self._parent_bufs = (ctypes.c_void_p * 1)(0)
        self._parent_array = _ArrowArray(
            length=n_rows,
            null_count=null_count,
            offset=0,
            n_buffers=1,
            n_children=1,
            buffers=self._parent_bufs,
            children=ctypes.pointer(self._child_array_ptr),
            dictionary=None,
            release=None,
            private_data=None,
        )

    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]:
        return (
            _PyCapsule_New(ctypes.addressof(self._parent_schema), b"arrow_schema", None),
            _PyCapsule_New(ctypes.addressof(self._parent_array), b"arrow_array", None),
        )


class _MockArrowStructBatch:
    """Struct (+s) columnar Arrow C Data Interface exporter."""

    def __init__(self, arr: np.ndarray) -> None:
        arr = np.asarray(arr, dtype=np.float64)
        n_rows, n_cols = arr.shape
        self._cols = [np.ascontiguousarray(arr[:, j]) for j in range(n_cols)]
        self._child_schemas = (ctypes.POINTER(_ArrowSchema) * n_cols)()
        self._child_arrays = (ctypes.POINTER(_ArrowArray) * n_cols)()
        self._keep: list[Any] = []
        for j, col in enumerate(self._cols):
            cs = _ArrowSchema(
                format=b"g",
                name=None,
                metadata=None,
                flags=0,
                n_children=0,
                children=None,
                dictionary=None,
                release=None,
                private_data=None,
            )
            bufs = (ctypes.c_void_p * 2)(0, col.ctypes.data)
            ca = _ArrowArray(
                length=n_rows,
                null_count=0,
                offset=0,
                n_buffers=2,
                n_children=0,
                buffers=bufs,
                children=None,
                dictionary=None,
                release=None,
                private_data=None,
            )
            self._child_schemas[j] = ctypes.pointer(cs)
            self._child_arrays[j] = ctypes.pointer(ca)
            self._keep.extend([cs, bufs, ca])

        self._parent_schema = _ArrowSchema(
            format=b"+s",
            name=None,
            metadata=None,
            flags=0,
            n_children=n_cols,
            children=self._child_schemas,
            dictionary=None,
            release=None,
            private_data=None,
        )
        self._parent_bufs = (ctypes.c_void_p * 1)(0)
        self._parent_array = _ArrowArray(
            length=n_rows,
            null_count=0,
            offset=0,
            n_buffers=1,
            n_children=n_cols,
            buffers=self._parent_bufs,
            children=self._child_arrays,
            dictionary=None,
            release=None,
            private_data=None,
        )

    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]:
        return (
            _PyCapsule_New(ctypes.addressof(self._parent_schema), b"arrow_schema", None),
            _PyCapsule_New(ctypes.addressof(self._parent_array), b"arrow_array", None),
        )


class _MockArrow1D:
    """Primitive 1D float64 Arrow C Data Interface exporter."""

    def __init__(self, vec: np.ndarray) -> None:
        self._vec = np.ascontiguousarray(vec, dtype=np.float64)
        self._schema = _ArrowSchema(
            format=b"g",
            name=None,
            metadata=None,
            flags=0,
            n_children=0,
            children=None,
            dictionary=None,
            release=None,
            private_data=None,
        )
        self._bufs = (ctypes.c_void_p * 2)(0, self._vec.ctypes.data)
        self._array = _ArrowArray(
            length=self._vec.size,
            null_count=0,
            offset=0,
            n_buffers=2,
            n_children=0,
            buffers=self._bufs,
            children=None,
            dictionary=None,
            release=None,
            private_data=None,
        )

    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]:
        return (
            _PyCapsule_New(ctypes.addressof(self._schema), b"arrow_schema", None),
            _PyCapsule_New(ctypes.addressof(self._array), b"arrow_array", None),
        )


# =============================================================================
# 1. Drop-in Interop & Registry Patching
# =============================================================================


class TestDropInInteropAndPatching:
    def test_all_models_inherit_pysad_base_model(self) -> None:
        for name, model, _ in _make_all_models():
            assert isinstance(model, BaseModel), f"{name} must inherit pysad.core.BaseModel"
            assert getattr(model, "_is_cpp_accelerated", False) is True

    def test_patch_and_unpatch_pysad(self) -> None:
        unpatch_pysad()
        assert pysad_models.LODA is OrigLODA
        assert pysad_models.ExactStorm is OrigExactStorm

        try:
            patch_pysad(backend="cpp")
            m = pysad_models.LODA(num_bins=6, num_random_cuts=20, window_size=32, random_state=0)
            assert isinstance(m, LODA)
            assert isinstance(m, BaseModel)
            assert m.backend == "cpp"
            assert pysad_models.HalfSpaceTrees is HalfSpaceTrees
            assert pysad_models.RobustRandomCutForest is RobustRandomCutForest
            assert pysad_models.ExactStorm is ExactStorm
            assert pysad_models.PEWMA is PEWMA
            assert pysad_models.MedianAbsoluteDeviation is MedianAbsoluteDeviation
        finally:
            unpatch_pysad()

        assert pysad_models.LODA is OrigLODA
        assert pysad_models.HalfSpaceTrees is OrigHalfSpaceTrees
        assert pysad_models.RobustRandomCutForest is OrigRobustRandomCutForest
        assert pysad_models.ExactStorm is OrigExactStorm
        assert pysad_models.PEWMA is OrigPEWMA
        assert pysad_models.MedianAbsoluteDeviation is OrigMedianAbsoluteDeviation

    def test_use_cpp_backend_context_manager_and_nesting(self) -> None:
        unpatch_pysad()
        with use_cpp_backend("cpp"):
            m_cpp = pysad_models.LODA(num_bins=6, num_random_cuts=15, window_size=32, random_state=1)
            assert isinstance(m_cpp, LODA)
            assert m_cpp.backend == "cpp"

            with use_cpp_backend("verify"):
                m_ver = pysad_models.ExactStorm(window_size=20, max_radius=1.0)
                assert isinstance(m_ver, ExactStorm)
                assert m_ver.backend == "verify"

            # Restored back to outer "cpp" backend
            m_outer = pysad_models.ExactStorm(window_size=20, max_radius=1.0)
            assert m_outer.backend == "cpp"

        assert pysad_models.LODA is OrigLODA
        assert pysad_models.ExactStorm is OrigExactStorm

        # Exception safety: must restore cleanly if body raises.
        with pytest.raises(RuntimeError, match="boom"):
            with use_cpp_backend("cpp"):
                assert pysad_models.PEWMA is PEWMA
                raise RuntimeError("boom")
        assert pysad_models.PEWMA is OrigPEWMA


# =============================================================================
# 2. Custom BaseModel + FusedStreamPipeline
# =============================================================================


class TestFusedStreamPipelineInterop:
    def test_three_segment_cpp_python_cpp_partition_and_execution(self) -> None:
        rng = np.random.RandomState(55)
        X = rng.randn(50, 4)

        pre = _CppTaggedTransformer(scale=2.0)
        custom_py = _CustomPythonModel(weights=np.array([1.0, 0.5, 0.25, 2.0]))
        post = _CppTaggedPostprocessor(offset=1.5)

        pipe_step = pre | FusedStreamPipeline(custom_py) | post
        assert isinstance(pipe_step, FusedStreamPipeline)
        assert pipe_step.partition_summary() == [
            ("cpp", ["_CppTaggedTransformer"]),
            ("python", ["_CustomPythonModel"]),
            ("cpp", ["_CppTaggedPostprocessor"]),
        ]

        # Run step-by-step and compare against manual reference.
        ref_model = _CustomPythonModel(weights=np.array([1.0, 0.5, 0.25, 2.0]))
        step_scores = np.array([pipe_step.fit_score_partial(row) for row in X], dtype=np.float64)
        ref_scores = np.array(
            [ref_model.fit_score_partial(row * 2.0) + 1.5 for row in X],
            dtype=np.float64,
        )
        np.testing.assert_allclose(step_scores, ref_scores, rtol=1e-12, atol=1e-12)

        # Run batch fit_score and score on a fresh pipeline.
        pipe_batch = FusedStreamPipeline(
            _CustomPythonModel(weights=np.array([1.0, 0.5, 0.25, 2.0])),
            preprocessors=[_CppTaggedTransformer(scale=2.0)],
            postprocessors=[_CppTaggedPostprocessor(offset=1.5)],
        )
        batch_scores = pipe_batch.fit_score(X)
        np.testing.assert_allclose(batch_scores, ref_scores, rtol=1e-12, atol=1e-12)

        X_test = rng.randn(15, 4)
        np.testing.assert_allclose(pipe_batch.score(X_test), pipe_step.score(X_test), rtol=1e-12, atol=1e-12)

    def test_or_chaining_under_use_cpp_backend(self) -> None:
        X = np.random.RandomState(12).randn(60, 4)
        with use_cpp_backend("cpp"):
            pipe = (
                IdentityScaler()
                | pysad_models.LODA(num_bins=6, num_random_cuts=20, window_size=32, random_state=7)
                | ZScorePostprocessor()
            )
            assert isinstance(pipe, FusedStreamPipeline)
            assert pipe.partition_summary() == [
                ("python", ["IdentityScaler"]),
                ("cpp", ["LODA"]),
                ("python", ["ZScorePostprocessor"]),
            ]
            scores = pipe.fit_score(X)
            assert scores.shape == (60,)
            assert np.all(np.isfinite(scores))


# =============================================================================
# 3. Pickle Round-Trip & Hostile Snapshot Security
# =============================================================================


class TestSerializationAndSnapshotSecurity:
    def test_pickle_roundtrip_continuation_parity_all_models(self) -> None:
        rng = np.random.RandomState(90)
        X_multi = rng.randn(100, 4)
        X_uni = rng.randn(100)

        for name, model, is_uni in _make_all_models(seed=91):
            X = X_uni if is_uni else X_multi
            model.fit(X[:60])

            blob = pickle.dumps(model)
            restored = pickle.loads(blob)

            # Exact continuation parity step-by-step and batch
            for i in range(60, 90):
                s_orig = model.fit_score_partial(X[i])
                s_rest = restored.fit_score_partial(X[i])
                assert s_orig == pytest.approx(s_rest, rel=1e-12, abs=1e-12), f"{name} step {i}"

            batch_orig = model.score(X[90:])
            batch_rest = restored.score(X[90:])
            np.testing.assert_allclose(batch_orig, batch_rest, rtol=1e-12, atol=1e-12, err_msg=name)

    def test_hostile_corrupted_truncated_bitflipped_snapshots_raise_value_error(self) -> None:
        X_multi = np.random.RandomState(10).randn(20, 4)
        X_uni = np.random.RandomState(10).randn(20)

        for name, model, is_uni in _make_all_models(seed=10):
            model.fit(X_uni if is_uni else X_multi)
            state = model.__getstate__()
            good_blob = state["snapshot"]
            assert isinstance(good_blob, bytes) and len(good_blob) > 16

            # 1. Non-dict / wrong format / wrong model / non-bytes snapshot
            for bad_state in [
                "not-a-dict",
                {**state, "format": "pysad_cpp_v999"},
                {**state, "model": "WrongModelName"},
                {**state, "snapshot": 12345},
                {**state, "backend": "invalid_backend"},
            ]:
                fresh = type(model)(*(() if name != "HalfSpaceTrees" else ([0.0], [1.0])))
                with pytest.raises(ValueError):
                    fresh.__setstate__(bad_state)  # type: ignore[arg-type]

            # 2. Truncated snapshots at multiple boundaries
            for cut in [0, 1, 4, 8, 16, len(good_blob) // 2, len(good_blob) - 1]:
                fresh = type(model)(*(() if name != "HalfSpaceTrees" else ([0.0], [1.0])))
                with pytest.raises(ValueError):
                    fresh.__setstate__({**state, "snapshot": good_blob[:cut]})

            # 3. Bit-flipped header & payload bytes (magic, version, checksum/fields)
            for pos in [0, 3, 4, 8, 12, len(good_blob) // 2, len(good_blob) - 2]:
                mutated = bytearray(good_blob)
                mutated[pos] ^= 0xFF
                fresh = type(model)(*(() if name != "HalfSpaceTrees" else ([0.0], [1.0])))
                with pytest.raises(ValueError):
                    fresh.__setstate__({**state, "snapshot": bytes(mutated)})


# =============================================================================
# 4. Hostile Inputs & Edge Cases
# =============================================================================


class TestHostileInputsAndEdgeCases:
    def test_nan_rejected_without_mutating_state(self) -> None:
        X_multi = np.random.RandomState(3).randn(20, 4)
        X_uni = np.random.RandomState(3).randn(20)

        for name, model, is_uni in _make_all_models(seed=3):
            model.fit(X_uni if is_uni else X_multi)
            assert model._cpp is not None
            snap_before = model._cpp.save_snapshot()

            bad_single = np.nan if is_uni else np.array([1.0, np.nan, 0.0, 2.0])
            with pytest.raises(ValueError):
                model.fit_partial(bad_single)
            with pytest.raises(ValueError):
                model.score_partial(bad_single)
            with pytest.raises(ValueError):
                model.fit_score_partial(bad_single)

            bad_batch = np.array([1.0, np.nan, 2.0]) if is_uni else np.array([[1.0, 2.0, 3.0, 4.0], [1.0, np.nan, 0.0, 0.0]])
            with pytest.raises(ValueError):
                model.fit_score(bad_batch)

            assert model._cpp.save_snapshot() == snap_before, f"{name} mutated state on NaN!"

    def test_inf_handling_matches_upstream(self) -> None:
        # Multivariate models
        for cls, kwargs in [
            (ExactStorm, dict(window_size=10, max_radius=1.0)),
            (LODA, dict(num_bins=5, num_random_cuts=10, window_size=10, random_state=0)),
            (
                HalfSpaceTrees,
                dict(
                    feature_mins=[-5.0, -5.0],
                    feature_maxes=[5.0, 5.0],
                    window_size=10,
                    num_trees=5,
                    max_depth=4,
                    random_state=0,
                ),
            ),
        ]:
            m = cls(**kwargs, backend="cpp")
            for _ in range(6):
                m.fit_score_partial(np.array([0.0, 0.0]))
            s_pos = m.fit_score_partial(np.array([np.inf, 0.0]))
            s_neg = m.score_partial(np.array([-np.inf, 0.0]))
            assert isinstance(s_pos, float)
            assert isinstance(s_neg, float)

        # RRCF rejects non-finite Inf matching upstream ShingleTransformer
        rrcf = RobustRandomCutForest(num_trees=5, tree_size=10, random_state=0, backend="cpp")
        rrcf.fit_score_partial(np.array([0.0, 0.0]))
        with pytest.raises(ValueError):
            rrcf.fit_score_partial(np.array([np.inf, 0.0]))

        # Univariate models
        pewma = PEWMA(training_period=5, backend="cpp")
        for _ in range(6):
            pewma.fit_score_partial(1.0)
        assert isinstance(pewma.fit_score_partial(np.inf), float)

        mad = MedianAbsoluteDeviation(window_size=10, backend="cpp")
        for _ in range(6):
            mad.fit_score_partial(1.0)
        assert mad.score_partial(np.inf) == np.inf

    def test_extreme_floats_and_empty_inputs(self) -> None:
        # Extreme finite floats (1e150) should not crash
        X_ext = np.array([[1e150, -1e150, 0.0, 1e149], [-1e150, 1e150, 1.0, -1e149]], dtype=np.float64)
        for name, model, is_uni in _make_all_models(seed=5):
            if is_uni:
                model.fit_score(np.array([1e150, -1e150, 0.0]))
                empty_arr = np.empty(0, dtype=np.float64)
                assert model.score(empty_arr).size == 0
                assert model.fit_score(empty_arr).size == 0
                assert model.fit(empty_arr) is model
            else:
                model.fit_score(X_ext)
                with pytest.raises(ValueError):
                    model.fit_partial(np.empty(0, dtype=np.float64))
                with pytest.raises(ValueError):
                    model.score(np.empty((3, 0), dtype=np.float64))
                assert model.score(np.empty((0, 4), dtype=np.float64)).size == 0
                assert model.fit_score(np.empty((0, 4), dtype=np.float64)).size == 0
                assert model.fit(np.empty((0, 4), dtype=np.float64)) is model

    def test_non_contiguous_negative_stride_integer_and_list_inputs(self) -> None:
        base = np.arange(80, dtype=np.float64).reshape(20, 4)
        X_even = base[::2]  # non-contiguous row stride
        X_rev = base[::-1]  # negative stride
        X_f = np.asfortranarray(base)  # Fortran column-major order
        X_int = base.astype(np.int32)
        X_list = base.tolist()

        for variant in (X_even, X_rev, X_f, X_int, X_list):
            m_var = ExactStorm(window_size=16, max_radius=10.0)
            m_ref = ExactStorm(window_size=16, max_radius=10.0)
            s_var = m_var.fit_score(variant)
            s_ref = m_ref.fit_score(np.ascontiguousarray(variant, dtype=np.float64))
            np.testing.assert_array_equal(s_var, s_ref)

        # Univariate non-contiguous / negative stride / int / list
        uni_base = np.arange(40, dtype=np.float64)
        for variant in (uni_base[::2], uni_base[::-1], uni_base.astype(np.int64), uni_base.tolist()):
            m_var = MedianAbsoluteDeviation(window_size=10)
            m_ref = MedianAbsoluteDeviation(window_size=10)
            s_var = m_var.fit_score(variant)
            s_ref = m_ref.fit_score(np.ascontiguousarray(variant, dtype=np.float64))
            np.testing.assert_array_equal(s_var, s_ref)


# =============================================================================
# 5. Arrow C Data Interface (__arrow_c_array__)
# =============================================================================


class TestArrowCDataInterface:
    def test_arrow_fixed_size_list_and_struct_zero_copy_ingestion(self) -> None:
        X = np.random.RandomState(123).randn(40, 4)
        arrow_fsl = _MockArrowFixedSizeList(X)
        arrow_struct = _MockArrowStructBatch(X)

        ref = ExactStorm(window_size=25, max_radius=None, calibration_size=15)
        m_fsl = ExactStorm(window_size=25, max_radius=None, calibration_size=15)
        m_struct = ExactStorm(window_size=25, max_radius=None, calibration_size=15)

        ref_scores = ref.fit_score(X)
        fsl_scores = m_fsl.fit_score(arrow_fsl)
        struct_scores = m_struct.fit_score(arrow_struct)

        np.testing.assert_array_equal(fsl_scores, ref_scores)
        np.testing.assert_array_equal(struct_scores, ref_scores)

        # Univariate 1D Arrow array
        x_uni = X[:, 0].copy()
        arrow_1d = _MockArrow1D(x_uni)
        pewma_ref = PEWMA(training_period=8).fit_score(x_uni)
        pewma_arrow = PEWMA(training_period=8).fit_score(arrow_1d)
        np.testing.assert_array_equal(pewma_arrow, pewma_ref)

        # Pipeline ingestion with Arrow C Data Interface
        pipe_ref = FusedStreamPipeline(ExactStorm(window_size=25, max_radius=2.0))
        pipe_arr = FusedStreamPipeline(ExactStorm(window_size=25, max_radius=2.0))
        np.testing.assert_array_equal(pipe_arr.fit_score(arrow_fsl), pipe_ref.fit_score(X))

    def test_arrow_null_count_nonzero_raises_value_error(self) -> None:
        X = np.random.RandomState(4).randn(10, 3)
        bad_arrow = _MockArrowFixedSizeList(X, null_count=1)
        m = LODA(num_bins=5, num_random_cuts=10, window_size=10, random_state=0)
        with pytest.raises(ValueError, match="null/NaN"):
            m.fit_score(bad_arrow)


# =============================================================================
# 6. Concurrent Multi-Stream Execution
# =============================================================================


class TestConcurrentMultiStream:
    def test_multi_stream_8_streams_matches_sequential_bit_for_bit(self) -> None:
        n_streams = 8
        rng = np.random.RandomState(707)
        arrays = [rng.randn(120, 6) for _ in range(n_streams)]
        uni_arrays = [a[:, 0].copy() for a in arrays]

        # Test LODA, ExactStorm, HalfSpaceTrees, RobustRandomCutForest, PEWMA, MAD
        configs: list[tuple[str, Any, list[np.ndarray]]] = [
            (
                "LODA",
                lambda s: LODA(num_bins=8, num_random_cuts=30, window_size=40, random_state=s),
                arrays,
            ),
            (
                "ExactStorm",
                lambda s: ExactStorm(window_size=40, max_radius=None, calibration_size=20),
                arrays,
            ),
            (
                "HalfSpaceTrees",
                lambda s: HalfSpaceTrees(
                    feature_mins=np.full(6, -5.0),
                    feature_maxes=np.full(6, 5.0),
                    window_size=32,
                    num_trees=10,
                    max_depth=5,
                    random_state=s,
                ),
                arrays,
            ),
            (
                "RobustRandomCutForest",
                lambda s: RobustRandomCutForest(num_trees=10, shingle_size=1, tree_size=32, random_state=s),
                arrays,
            ),
            ("PEWMA", lambda s: PEWMA(alpha=0.95, beta=1.0, training_period=10), uni_arrays),
            ("MAD", lambda s: MedianAbsoluteDeviation(window_size=25, absolute=True), uni_arrays),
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
