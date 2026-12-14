"""Transparent drop-in C++-accelerated PySAD streaming anomaly detectors.

Every model inherits directly from ``pysad.core.BaseModel`` and matches the
exact ``pysad==0.9.0`` constructor signature, defaults, method contracts,
NaN validation, and pickle protocol.
"""

from __future__ import annotations

import math
import numbers
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray
from pysad.core.base_model import BaseModel
from pysad.core.base_postprocessor import BasePostprocessor, _PostprocessorChain
from pysad.core.base_transformer import BaseTransformer, _TransformerChain
from pysad.models.damp import DAMP as _PyDAMP
from pysad.models.exact_storm import ExactStorm as _PyExactStorm
from pysad.models.expose import EXPoSE as _PyEXPoSE
from pysad.models.half_space_trees import HalfSpaceTrees as _PyHalfSpaceTrees
from pysad.models.knn_cad import KNNCAD as _PyKNNCAD
from pysad.models.loda import LODA as _PyLODA
from pysad.models.median_absolute_deviation import (
    MedianAbsoluteDeviation as _PyMedianAbsoluteDeviation,
)
from pysad.models.online_isolation_forest import (
    OnlineIsolationForest as _PyOnlineIsolationForest,
)
from pysad.models.pewma import PEWMA as _PyPEWMA
from pysad.models.robust_random_cut_forest import (
    RobustRandomCutForest as _PyRobustRandomCutForest,
)
from pysad.models.rs_hash import RSHash as _PyRSHash
from pysad.models.sand import SAND as _PySAND
from pysad.models.standard_absolute_deviation import (
    StandardAbsoluteDeviation as _PyStandardAbsoluteDeviation,
)
from pysad.models.stream_km_plusplus import (
    StreamKMPlusPlus as _PyStreamKMPlusPlus,
)
from pysad.models.xstream import xStream as _PyXStream

from . import _pysad_cpp
from ._arrow import (
    as_1d_f64,
    as_2d_f64,
    as_univariate_batch_f64,
    as_univariate_scalar,
)
from .pipeline import FusedStreamPipeline

_VALID_BACKENDS = ("cpp", "python", "verify")
_SNAPSHOT_FORMAT = "pysad_cpp_v1"


def _validate_backend(backend: str) -> str:
    if backend not in _VALID_BACKENDS:
        raise ValueError(
            f"backend must be one of {_VALID_BACKENDS}, got {backend!r}."
        )
    return backend


def _require_pos_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return int(value)


def _require_nonneg_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")
    return int(value)


def _seed_from_random_state(random_state: int | np.random.RandomState | None) -> int:
    if random_state is None or random_state is np.random:
        return int(np.random.randint(0, 2**31 - 1))
    if isinstance(random_state, bool):
        raise ValueError(f"Invalid random_state {random_state!r}.")
    if isinstance(random_state, numbers.Integral):
        iv = int(random_state)
        if iv < 0 or iv > 2**32 - 1:
            # Match numpy.random.RandomState seed bounds
            raise ValueError("Seed must be between 0 and 2**32 - 1.")
        return iv
    if isinstance(random_state, np.random.RandomState):
        return int(random_state.randint(0, 2**31 - 1))
    raise ValueError(
        f"{random_state!r} cannot be used to seed a random number generator."
    )


def _assert_close_scalar(
    model_name: str,
    cpp_val: float,
    py_val: float,
    *,
    rtol: float = 1e-9,
    atol: float = 1e-11,
) -> None:
    if math.isnan(cpp_val) and math.isnan(py_val):
        return
    if not math.isclose(cpp_val, py_val, rel_tol=rtol, abs_tol=atol):
        raise AssertionError(
            f"{model_name} verify mismatch: cpp={cpp_val!r} vs python={py_val!r} "
            f"(abs_diff={abs(cpp_val - py_val):.3e}, rtol={rtol}, atol={atol})"
        )


def _assert_close_array(
    model_name: str,
    cpp_arr: NDArray[np.float64],
    py_arr: NDArray[np.float64],
    *,
    rtol: float = 1e-9,
    atol: float = 1e-11,
    equal_nan: bool = False,
) -> None:
    if not np.allclose(cpp_arr, py_arr, rtol=rtol, atol=atol, equal_nan=equal_nan):
        diff = np.nanmax(np.abs(cpp_arr - py_arr)) if cpp_arr.size > 0 else 0.0
        raise AssertionError(
            f"{model_name} verify array mismatch: max_abs_diff={diff:.3e} "
            f"(rtol={rtol}, atol={atol})"
        )


def _validate_snapshot_state(state: Any, expected_model: str) -> bytes:
    if not isinstance(state, dict):
        raise ValueError(f"{expected_model}: invalid pickle state (expected dict).")
    if state.get("format") != _SNAPSHOT_FORMAT:
        raise ValueError(
            f"{expected_model}: unsupported snapshot format {state.get('format')!r}."
        )
    if state.get("model") != expected_model:
        raise ValueError(
            f"{expected_model}: snapshot model mismatch (got {state.get('model')!r})."
        )
    blob = state.get("snapshot")
    if not isinstance(blob, (bytes, bytearray)):
        raise ValueError(f"{expected_model}: snapshot payload must be bytes.")
    return bytes(blob)


# =============================================================================
# 1. LODA
# =============================================================================


class LODA(BaseModel):
    """C++-accelerated Lightweight On-line Detector of Anomalies (drop-in BaseModel)."""

    _is_cpp_accelerated: ClassVar[bool] = True

    def __init__(
        self,
        num_bins: int = 10,
        num_random_cuts: int = 100,
        window_size: int = 256,
        random_state: int | np.random.RandomState | None = None,
        use_rust: bool = False,
        *,
        backend: str = "cpp",
        use_metal_f32: bool = False,
    ) -> None:
        self.backend = _validate_backend(backend)
        self.n_bins = _require_pos_int("num_bins", num_bins)
        self.n_random_cuts = _require_pos_int("num_random_cuts", num_random_cuts)
        self.window_size = _require_pos_int("window_size", window_size)
        self.random_state = random_state
        self.use_rust = bool(use_rust)
        self.use_metal_f32 = bool(use_metal_f32)

        self._cpp: _pysad_cpp.CppLODA | None = None
        self._py: _PyLODA | None = None
        self._verify_synced = False

        if self.backend in ("cpp", "verify"):
            seed = _seed_from_random_state(random_state)
            self._cpp = _pysad_cpp.CppLODA(
                num_bins=self.n_bins,
                num_random_cuts=self.n_random_cuts,
                window_size=self.window_size,
                seed=seed,
                use_metal_f32=self.use_metal_f32,
            )

        if self.backend == "python":
            self._py = _PyLODA(
                num_bins=self.n_bins,
                num_random_cuts=self.n_random_cuts,
                window_size=self.window_size,
                random_state=random_state,
                use_rust=self.use_rust,
            )
        elif self.backend == "verify":
            self._py = _PyLODA(
                num_bins=self.n_bins,
                num_random_cuts=self.n_random_cuts,
                window_size=self.window_size,
                random_state=random_state,
                use_rust=False,
            )

    def _sync_verify_projections(self, num_features: int) -> None:
        if self._verify_synced:
            return
        assert self._py is not None and self._cpp is not None
        if self._py.to_init:
            self._py._init_model(num_features)
        proj = np.ascontiguousarray(self._py.projections_, dtype=np.float64)
        self._cpp.set_projections_for_replay(proj)
        self._verify_synced = True

    def fit_partial(self, X: Any, y: int | None = None) -> LODA:
        if self.backend == "python":
            assert self._py is not None
            self._py.fit_partial(as_1d_f64(X, "LODA"), y)
            return self

        x = as_1d_f64(X, "LODA")
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._sync_verify_projections(x.shape[0])
            self._py.fit_partial(x, y)
            self._cpp.fit_partial(x)
            return self

        self._cpp.fit_partial(x)
        return self

    def score_partial(self, X: Any) -> float:
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.score_partial(as_1d_f64(X, "LODA")))

        x = as_1d_f64(X, "LODA")
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._sync_verify_projections(x.shape[0])
            py_s = float(self._py.score_partial(x))
            cpp_s = float(self._cpp.score_partial(x))
            _assert_close_scalar("LODA", cpp_s, py_s)
            return cpp_s

        return float(self._cpp.score_partial(x))

    def fit_score_partial(self, X: Any, y: int | None = None) -> float:
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.fit_score_partial(as_1d_f64(X, "LODA"), y))

        x = as_1d_f64(X, "LODA")
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._sync_verify_projections(x.shape[0])
            py_s = float(self._py.fit_score_partial(x, y))
            cpp_s = float(self._cpp.fit_score_partial(x))
            _assert_close_scalar("LODA", cpp_s, py_s)
            return cpp_s

        return float(self._cpp.fit_score_partial(x))

    def explain_partial(self, X: Any) -> NDArray[np.float64]:
        x = as_1d_f64(X, "LODA")
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.explain_partial(x), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._sync_verify_projections(x.shape[0])
            py_exp = np.asarray(self._py.explain_partial(x), dtype=np.float64)
            cpp_exp = np.asarray(self._cpp.explain_partial(x), dtype=np.float64)
            _assert_close_array("LODA.explain", cpp_exp, py_exp, rtol=1e-7, atol=1e-9, equal_nan=True)
            return cpp_exp
        return np.asarray(self._cpp.explain_partial(x), dtype=np.float64)

    def score_explain_partial(self, X: Any) -> tuple[float, NDArray[np.float64]]:
        x = as_1d_f64(X, "LODA")
        if self.backend == "python":
            assert self._py is not None
            s, exp = self._py.score_explain_partial(x)
            return float(s), np.asarray(exp, dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._sync_verify_projections(x.shape[0])
            py_s, py_exp = self._py.score_explain_partial(x)
            cpp_s, cpp_exp = self._cpp.score_explain_partial(x)
            _assert_close_scalar("LODA", float(cpp_s), float(py_s))
            _assert_close_array(
                "LODA.score_explain",
                np.asarray(cpp_exp, dtype=np.float64),
                np.asarray(py_exp, dtype=np.float64),
                rtol=1e-7,
                atol=1e-9,
                equal_nan=True,
            )
            return float(cpp_s), np.asarray(cpp_exp, dtype=np.float64)
        s, exp = self._cpp.score_explain_partial(x)
        return float(s), np.asarray(exp, dtype=np.float64)

    def fit(self, X: Any, y: NDArray[Any] | None = None) -> LODA:
        X_arr = as_2d_f64(X, "LODA")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return self
        if self.backend == "python":
            assert self._py is not None
            self._py.fit(X_arr, y)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._sync_verify_projections(X_arr.shape[1])
            self._py.fit(X_arr, y)
            self._cpp.fit_batch(X_arr)
            return self
        self._cpp.fit_batch(X_arr)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        X_arr = as_2d_f64(X, "LODA")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.score(X_arr), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._sync_verify_projections(X_arr.shape[1])
            py_scores = np.asarray(self._py.score(X_arr), dtype=np.float64)
            cpp_scores = np.asarray(
                self._cpp.score_batch(X_arr, opt_in_metal_f32=self.use_metal_f32),
                dtype=np.float64,
            )
            tol = (1e-4, 1e-4) if self.use_metal_f32 else (1e-9, 1e-11)
            _assert_close_array("LODA.score", cpp_scores, py_scores, rtol=tol[0], atol=tol[1])
            return cpp_scores
        return np.asarray(
            self._cpp.score_batch(X_arr, opt_in_metal_f32=self.use_metal_f32),
            dtype=np.float64,
        )

    def fit_score(self, X: Any, y: NDArray[Any] | None = None) -> NDArray[np.float64]:
        X_arr = as_2d_f64(X, "LODA")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.fit_score(X_arr, y), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._sync_verify_projections(X_arr.shape[1])
            py_scores = np.asarray(self._py.fit_score(X_arr, y), dtype=np.float64)
            cpp_scores = np.asarray(self._cpp.fit_score_batch(X_arr), dtype=np.float64)
            _assert_close_array("LODA.fit_score", cpp_scores, py_scores)
            return cpp_scores
        return np.asarray(self._cpp.fit_score_batch(X_arr), dtype=np.float64)

    def __getstate__(self) -> dict[str, Any]:
        if self.backend == "python":
            return {
                "format": _SNAPSHOT_FORMAT,
                "model": "LODA",
                "backend": "python",
                "py_model": self._py,
                "params": {
                    "n_bins": self.n_bins,
                    "n_random_cuts": self.n_random_cuts,
                    "window_size": self.window_size,
                    "random_state": self.random_state,
                    "use_rust": self.use_rust,
                    "use_metal_f32": self.use_metal_f32,
                },
            }
        assert self._cpp is not None
        return {
            "format": _SNAPSHOT_FORMAT,
            "model": "LODA",
            "backend": self.backend,
            "params": {
                "n_bins": self.n_bins,
                "n_random_cuts": self.n_random_cuts,
                "window_size": self.window_size,
                "random_state": self.random_state,
                "use_rust": self.use_rust,
                "use_metal_f32": self.use_metal_f32,
            },
            "snapshot": self._cpp.save_snapshot(),
            "py_model": self._py if self.backend == "verify" else None,
            "verify_synced": self._verify_synced,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or state.get("format") != _SNAPSHOT_FORMAT or state.get("model") != "LODA":
            raise ValueError("LODA: invalid or corrupt pickle state.")
        backend = _validate_backend(state.get("backend", "cpp"))
        params = state.get("params", {})
        self.backend = backend
        self.n_bins = int(params.get("n_bins", 10))
        self.n_random_cuts = int(params.get("n_random_cuts", 100))
        self.window_size = int(params.get("window_size", 256))
        self.random_state = params.get("random_state", None)
        self.use_rust = bool(params.get("use_rust", False))
        self.use_metal_f32 = bool(params.get("use_metal_f32", False))

        if backend == "python":
            self._cpp = None
            self._py = state["py_model"]
            self._verify_synced = False
            return

        blob = _validate_snapshot_state(state, "LODA")
        cpp = _pysad_cpp.CppLODA()
        cpp.load_snapshot(blob)
        self._cpp = cpp
        self.n_bins = cpp.num_bins
        self.n_random_cuts = cpp.num_random_cuts
        self.window_size = cpp.window_size
        self._py = state.get("py_model", None)
        self._verify_synced = bool(state.get("verify_synced", False))


# =============================================================================
# 2. HalfSpaceTrees
# =============================================================================


class HalfSpaceTrees(BaseModel):
    """C++-accelerated Eytzinger SoA Half-Space Trees (drop-in BaseModel)."""

    _is_cpp_accelerated: ClassVar[bool] = True

    def __init__(
        self,
        feature_mins: NDArray[np.float64] | list[float] | tuple[float, ...],
        feature_maxes: NDArray[np.float64] | list[float] | tuple[float, ...],
        window_size: int = 250,
        num_trees: int = 25,
        max_depth: int = 15,
        initial_window_X: NDArray[np.float64] | None = None,
        random_work_space: bool = True,
        random_state: int | np.random.RandomState | None = None,
        *,
        backend: str = "cpp",
    ) -> None:
        self.backend = _validate_backend(backend)
        self.window_size = _require_pos_int("window_size", window_size)
        self.num_trees = _require_pos_int("num_trees", num_trees)
        self.max_depth = _require_pos_int("max_depth", max_depth)
        if not isinstance(random_work_space, (bool, np.bool_)):
            raise ValueError(f"random_work_space must be a bool, got {random_work_space!r}.")
        self.random_work_space = bool(random_work_space)
        self.random_state = random_state

        self.feature_mins = as_1d_f64(feature_mins, "HalfSpaceTrees")
        self.feature_maxes = as_1d_f64(feature_maxes, "HalfSpaceTrees")
        if self.feature_mins.shape != self.feature_maxes.shape:
            raise ValueError("feature_mins and feature_maxes must have the same length.")
        self.num_dimensions = int(self.feature_mins.shape[0])

        self._cpp: _pysad_cpp.CppHalfSpaceTrees | None = None
        self._py: _PyHalfSpaceTrees | None = None

        if self.backend in ("cpp", "verify"):
            seed = _seed_from_random_state(random_state)
            self._cpp = _pysad_cpp.CppHalfSpaceTrees(
                self.feature_mins,
                self.feature_maxes,
                window_size=self.window_size,
                num_trees=self.num_trees,
                max_depth=self.max_depth,
                random_work_space=self.random_work_space,
                seed=seed,
            )

        if self.backend in ("python", "verify"):
            self._py = _PyHalfSpaceTrees(
                self.feature_mins,
                self.feature_maxes,
                window_size=self.window_size,
                num_trees=self.num_trees,
                max_depth=self.max_depth,
                initial_window_X=None,
                random_work_space=self.random_work_space,
                random_state=random_state,
            )

        if self.backend == "verify":
            assert self._cpp is not None and self._py is not None
            self._cpp.set_tree_params_for_replay(
                np.ascontiguousarray(self._py.split_atts, dtype=np.uint32),
                np.ascontiguousarray(self._py.split_values, dtype=np.float64),
            )

        if initial_window_X is not None:
            self.fit(initial_window_X)

    def fit_partial(self, X: Any, y: int | None = None) -> HalfSpaceTrees:
        x = as_1d_f64(X, "HalfSpaceTrees")
        if self.backend == "python":
            assert self._py is not None
            self._py.fit_partial(x, y)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._py.fit_partial(x, y)
            self._cpp.fit_partial(x)
            return self
        self._cpp.fit_partial(x)
        return self

    def score_partial(self, X: Any) -> float:
        x = as_1d_f64(X, "HalfSpaceTrees")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.score_partial(x))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_s = float(self._py.score_partial(x))
            cpp_s = float(self._cpp.score_partial(x))
            _assert_close_scalar("HalfSpaceTrees", cpp_s, py_s)
            return cpp_s
        return float(self._cpp.score_partial(x))

    def fit_score_partial(self, X: Any, y: int | None = None) -> float:
        x = as_1d_f64(X, "HalfSpaceTrees")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.fit_score_partial(x, y))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_s = float(self._py.fit_score_partial(x, y))
            cpp_s = float(self._cpp.fit_score_partial(x))
            _assert_close_scalar("HalfSpaceTrees", cpp_s, py_s)
            return cpp_s
        return float(self._cpp.fit_score_partial(x))

    def explain_partial(self, X: Any) -> NDArray[np.float64]:
        x = as_1d_f64(X, "HalfSpaceTrees")
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.explain_partial(x), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_exp = np.asarray(self._py.explain_partial(x), dtype=np.float64)
            cpp_exp = np.asarray(self._cpp.explain_partial(x), dtype=np.float64)
            _assert_close_array("HalfSpaceTrees.explain", cpp_exp, py_exp)
            return cpp_exp
        return np.asarray(self._cpp.explain_partial(x), dtype=np.float64)

    def score_explain_partial(self, X: Any) -> tuple[float, NDArray[np.float64]]:
        x = as_1d_f64(X, "HalfSpaceTrees")
        if self.backend == "python":
            assert self._py is not None
            s, exp = self._py.score_explain_partial(x)
            return float(s), np.asarray(exp, dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_s, py_exp = self._py.score_explain_partial(x)
            cpp_s, cpp_exp = self._cpp.score_explain_partial(x)
            _assert_close_scalar("HalfSpaceTrees", float(cpp_s), float(py_s))
            _assert_close_array(
                "HalfSpaceTrees.score_explain",
                np.asarray(cpp_exp, dtype=np.float64),
                np.asarray(py_exp, dtype=np.float64),
                rtol=1e-8,
                atol=1e-9,
            )
            return float(cpp_s), np.asarray(cpp_exp, dtype=np.float64)
        s, exp = self._cpp.score_explain_partial(x)
        return float(s), np.asarray(exp, dtype=np.float64)

    def fit(self, X: Any, y: NDArray[Any] | None = None) -> HalfSpaceTrees:
        X_arr = as_2d_f64(X, "HalfSpaceTrees")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return self
        if self.backend == "python":
            assert self._py is not None
            self._py.fit(X_arr, y)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._py.fit(X_arr, y)
            self._cpp.fit_batch(X_arr)
            return self
        self._cpp.fit_batch(X_arr)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        X_arr = as_2d_f64(X, "HalfSpaceTrees")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.score(X_arr), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_scores = np.asarray(self._py.score(X_arr), dtype=np.float64)
            cpp_scores = np.asarray(self._cpp.score_batch(X_arr), dtype=np.float64)
            _assert_close_array("HalfSpaceTrees.score", cpp_scores, py_scores)
            return cpp_scores
        return np.asarray(self._cpp.score_batch(X_arr), dtype=np.float64)

    def fit_score(self, X: Any, y: NDArray[Any] | None = None) -> NDArray[np.float64]:
        X_arr = as_2d_f64(X, "HalfSpaceTrees")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.fit_score(X_arr, y), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_scores = np.asarray(self._py.fit_score(X_arr, y), dtype=np.float64)
            cpp_scores = np.asarray(self._cpp.fit_score_batch(X_arr), dtype=np.float64)
            _assert_close_array("HalfSpaceTrees.fit_score", cpp_scores, py_scores)
            return cpp_scores
        return np.asarray(self._cpp.fit_score_batch(X_arr), dtype=np.float64)

    def __getstate__(self) -> dict[str, Any]:
        if self.backend == "python":
            return {
                "format": _SNAPSHOT_FORMAT,
                "model": "HalfSpaceTrees",
                "backend": "python",
                "py_model": self._py,
                "params": {
                    "feature_mins": self.feature_mins,
                    "feature_maxes": self.feature_maxes,
                    "window_size": self.window_size,
                    "num_trees": self.num_trees,
                    "max_depth": self.max_depth,
                    "random_work_space": self.random_work_space,
                    "random_state": self.random_state,
                },
            }
        assert self._cpp is not None
        return {
            "format": _SNAPSHOT_FORMAT,
            "model": "HalfSpaceTrees",
            "backend": self.backend,
            "params": {
                "feature_mins": self.feature_mins,
                "feature_maxes": self.feature_maxes,
                "window_size": self.window_size,
                "num_trees": self.num_trees,
                "max_depth": self.max_depth,
                "random_work_space": self.random_work_space,
                "random_state": self.random_state,
            },
            "snapshot": self._cpp.save_snapshot(),
            "py_model": self._py if self.backend == "verify" else None,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, dict)
            or state.get("format") != _SNAPSHOT_FORMAT
            or state.get("model") != "HalfSpaceTrees"
        ):
            raise ValueError("HalfSpaceTrees: invalid or corrupt pickle state.")
        backend = _validate_backend(state.get("backend", "cpp"))
        params = state.get("params", {})
        self.backend = backend
        self.feature_mins = np.ascontiguousarray(params.get("feature_mins", [0.0]), dtype=np.float64)
        self.feature_maxes = np.ascontiguousarray(params.get("feature_maxes", [1.0]), dtype=np.float64)
        self.window_size = int(params.get("window_size", 250))
        self.num_trees = int(params.get("num_trees", 25))
        self.max_depth = int(params.get("max_depth", 15))
        self.random_work_space = bool(params.get("random_work_space", True))
        self.random_state = params.get("random_state", None)
        self.num_dimensions = int(self.feature_mins.shape[0])

        if backend == "python":
            self._cpp = None
            self._py = state["py_model"]
            return

        blob = _validate_snapshot_state(state, "HalfSpaceTrees")
        cpp = _pysad_cpp.CppHalfSpaceTrees(
            np.array([0.0], dtype=np.float64),
            np.array([1.0], dtype=np.float64),
            window_size=1,
            num_trees=1,
            max_depth=1,
        )
        cpp.load_snapshot(blob)
        self._cpp = cpp
        self.window_size = cpp.window_size
        self.num_trees = cpp.num_trees
        self.max_depth = cpp.max_depth
        self.num_dimensions = cpp.num_dimensions
        self._py = state.get("py_model", None)


# =============================================================================
# 3. RobustRandomCutForest
# =============================================================================


class _RrcfRecordingRng:
    """Proxies numpy.random.RandomState to record exact draws for Tier-2 RRCF replay."""

    def __init__(self, base_rng: np.random.RandomState) -> None:
        self._base = base_rng
        self._tape: _pysad_cpp.ReplayRng | None = None

    def start_tape(self) -> _pysad_cpp.ReplayRng:
        self._tape = _pysad_cpp.ReplayRng()
        return self._tape

    def stop_tape(self) -> _pysad_cpp.ReplayRng | None:
        tape = self._tape
        self._tape = None
        return tape

    def gumbel(self, loc: float = 0.0, scale: float = 1.0, size: Any = None) -> Any:
        out = self._base.gumbel(loc=loc, scale=scale, size=size)
        if self._tape is not None:
            if np.ndim(out) == 0:
                self._tape.push_gumbel(float(out))
            else:
                self._tape.push_gumbels(np.asarray(out, dtype=np.float64).ravel().tolist())
        return out

    def random_sample(self, size: Any = None) -> Any:
        out = self._base.random_sample(size=size)
        if self._tape is not None:
            if np.ndim(out) == 0:
                self._tape.push_uniform(float(out))
            else:
                self._tape.push_uniforms(np.asarray(out, dtype=np.float64).ravel().tolist())
        return out

    def uniform(self, low: float = 0.0, high: float = 1.0, size: Any = None) -> Any:
        out = self._base.uniform(low=low, high=high, size=size)
        if self._tape is not None:
            if np.ndim(out) == 0:
                self._tape.push_uniform_range(float(out))
            else:
                for v in np.asarray(out, dtype=np.float64).ravel():
                    self._tape.push_uniform_range(float(v))
        return out

    def get_state(self) -> Any:
        return self._base.get_state()

    def set_state(self, state: Any) -> None:
        self._base.set_state(state)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


class RobustRandomCutForest(BaseModel):
    """C++-accelerated Generational-Handle Robust Random Cut Forest (drop-in BaseModel)."""

    _is_cpp_accelerated: ClassVar[bool] = True

    def __init__(
        self,
        num_trees: int = 100,
        shingle_size: int = 1,
        tree_size: int = 256,
        time_decay: float = 0.0,
        random_state: int | np.random.RandomState | None = None,
        *,
        backend: str = "cpp",
    ) -> None:
        self.backend = _validate_backend(backend)
        self.num_trees = _require_pos_int("num_trees", num_trees)
        self.shingle_size = _require_pos_int("shingle_size", shingle_size)
        self.tree_size = _require_pos_int("tree_size", tree_size)
        self.time_decay = float(time_decay)
        if not math.isfinite(self.time_decay):
            raise ValueError(f"time_decay must be finite, got {time_decay!r}.")
        self.random_state = random_state

        self._cpp: _pysad_cpp.CppRobustRandomCutForest | None = None
        self._py: _PyRobustRandomCutForest | None = None
        self._rec_rng: _RrcfRecordingRng | None = None

        if self.backend in ("cpp", "verify"):
            seed = _seed_from_random_state(random_state)
            self._cpp = _pysad_cpp.CppRobustRandomCutForest(
                num_trees=self.num_trees,
                shingle_size=self.shingle_size,
                tree_size=self.tree_size,
                time_decay=self.time_decay,
                seed=seed,
            )

        if self.backend in ("python", "verify"):
            self._py = _PyRobustRandomCutForest(
                num_trees=self.num_trees,
                shingle_size=self.shingle_size,
                tree_size=self.tree_size,
                time_decay=self.time_decay,
                random_state=random_state,
            )
            if self.backend == "verify":
                self._rec_rng = _RrcfRecordingRng(self._py.rng)
                self._py.rng = self._rec_rng  # type: ignore[assignment]

    def fit_partial(self, X: Any, y: int | None = None) -> RobustRandomCutForest:
        x = as_1d_f64(X, "RobustRandomCutForest")
        if self.backend == "python":
            assert self._py is not None
            self._py.fit_partial(x, y)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None and self._rec_rng is not None
            tape = self._rec_rng.start_tape()
            try:
                self._py.fit_partial(x, y)
            finally:
                self._rec_rng.stop_tape()
            self._cpp.fit_partial_with_replay(x, tape)
            tape.assert_exhausted()
            return self
        self._cpp.fit_partial(x)
        return self

    def score_partial(self, X: Any) -> float:
        x = as_1d_f64(X, "RobustRandomCutForest")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.score_partial(x))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None and self._rec_rng is not None
            tape = self._rec_rng.start_tape()
            try:
                py_s = float(self._py.score_partial(x))
            finally:
                self._rec_rng.stop_tape()
            cpp_s = float(self._cpp.score_partial_with_replay(x, tape))
            tape.assert_exhausted()
            _assert_close_scalar("RobustRandomCutForest", cpp_s, py_s)
            return cpp_s
        return float(self._cpp.score_partial(x))

    def fit_score_partial(self, X: Any, y: int | None = None) -> float:
        x = as_1d_f64(X, "RobustRandomCutForest")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.fit_score_partial(x, y))
        assert self._cpp is not None
        if self.backend == "verify":
            s = self.score_partial(x)
            self.fit_partial(x, y)
            return s
        return float(self._cpp.fit_score_partial(x))

    def fit(self, X: Any, y: NDArray[Any] | None = None) -> RobustRandomCutForest:
        X_arr = as_2d_f64(X, "RobustRandomCutForest")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return self
        if self.backend == "python":
            assert self._py is not None
            self._py.fit(X_arr, y)
            return self
        if self.backend == "verify":
            for i in range(X_arr.shape[0]):
                self.fit_partial(X_arr[i], None if y is None else y[i])
            return self
        assert self._cpp is not None
        self._cpp.fit_batch(X_arr)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        X_arr = as_2d_f64(X, "RobustRandomCutForest")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.score(X_arr), dtype=np.float64)
        if self.backend == "verify":
            return np.array(
                [self.score_partial(X_arr[i]) for i in range(X_arr.shape[0])],
                dtype=np.float64,
            )
        assert self._cpp is not None
        return np.asarray(self._cpp.score_batch(X_arr), dtype=np.float64)

    def fit_score(self, X: Any, y: NDArray[Any] | None = None) -> NDArray[np.float64]:
        X_arr = as_2d_f64(X, "RobustRandomCutForest")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.fit_score(X_arr, y), dtype=np.float64)
        if self.backend == "verify":
            return np.array(
                [
                    self.fit_score_partial(X_arr[i], None if y is None else y[i])
                    for i in range(X_arr.shape[0])
                ],
                dtype=np.float64,
            )
        assert self._cpp is not None
        return np.asarray(self._cpp.fit_score_batch(X_arr), dtype=np.float64)

    def __getstate__(self) -> dict[str, Any]:
        if self.backend == "python":
            return {
                "format": _SNAPSHOT_FORMAT,
                "model": "RobustRandomCutForest",
                "backend": "python",
                "py_model": self._py,
                "params": {
                    "num_trees": self.num_trees,
                    "shingle_size": self.shingle_size,
                    "tree_size": self.tree_size,
                    "time_decay": self.time_decay,
                    "random_state": self.random_state,
                },
            }
        assert self._cpp is not None
        py_to_save = None
        if self.backend == "verify" and self._py is not None:
            # Temporarily unwrap recording proxy before pickling upstream RRCF
            orig_rng = self._rec_rng._base if self._rec_rng is not None else self._py.rng
            self._py.rng = orig_rng
            py_to_save = self._py
        return {
            "format": _SNAPSHOT_FORMAT,
            "model": "RobustRandomCutForest",
            "backend": self.backend,
            "params": {
                "num_trees": self.num_trees,
                "shingle_size": self.shingle_size,
                "tree_size": self.tree_size,
                "time_decay": self.time_decay,
                "random_state": self.random_state,
            },
            "snapshot": self._cpp.save_snapshot(),
            "py_model": py_to_save,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, dict)
            or state.get("format") != _SNAPSHOT_FORMAT
            or state.get("model") != "RobustRandomCutForest"
        ):
            raise ValueError("RobustRandomCutForest: invalid or corrupt pickle state.")
        backend = _validate_backend(state.get("backend", "cpp"))
        params = state.get("params", {})
        self.backend = backend
        self.num_trees = int(params.get("num_trees", 100))
        self.shingle_size = int(params.get("shingle_size", 1))
        self.tree_size = int(params.get("tree_size", 256))
        self.time_decay = float(params.get("time_decay", 0.0))
        self.random_state = params.get("random_state", None)
        self._rec_rng = None

        if backend == "python":
            self._cpp = None
            self._py = state["py_model"]
            return

        blob = _validate_snapshot_state(state, "RobustRandomCutForest")
        cpp = _pysad_cpp.CppRobustRandomCutForest(num_trees=1, shingle_size=1, tree_size=1)
        cpp.load_snapshot(blob)
        self._cpp = cpp
        self.num_trees = cpp.num_trees
        self.shingle_size = cpp.shingle_size
        self.tree_size = cpp.tree_size
        self.time_decay = cpp.time_decay
        self._py = state.get("py_model", None)
        if self.backend == "verify" and self._py is not None:
            self._rec_rng = _RrcfRecordingRng(self._py.rng)
            self._py.rng = self._rec_rng  # type: ignore[assignment]


# =============================================================================
# 4. ExactStorm
# =============================================================================


class ExactStorm(BaseModel):
    """C++-accelerated SIMD/AMX Exact-STORM sliding-window outlier detector (drop-in BaseModel)."""

    _is_cpp_accelerated: ClassVar[bool] = True

    def __init__(
        self,
        window_size: int = 10000,
        max_radius: float | None = None,
        calibration_size: int = 256,
        outlier_fraction: float = 0.05,
        *,
        backend: str = "cpp",
        use_metal_f32: bool = False,
        max_neighbors_cap: int = 0,
    ) -> None:
        self.backend = _validate_backend(backend)
        self.window_size = _require_pos_int("window_size", window_size)
        self.max_radius = None if max_radius is None else float(max_radius)
        self.calibration_size = _require_pos_int("calibration_size", calibration_size)
        self.outlier_fraction = float(outlier_fraction)
        self.use_metal_f32 = bool(use_metal_f32)
        self.max_neighbors_cap = _require_nonneg_int("max_neighbors_cap", max_neighbors_cap)

        self._cpp: _pysad_cpp.CppExactStorm | None = None
        self._py: _PyExactStorm | None = None

        if self.backend in ("cpp", "verify"):
            self._cpp = _pysad_cpp.CppExactStorm(
                window_size=self.window_size,
                max_radius=self.max_radius,
                calibration_size=self.calibration_size,
                outlier_fraction=self.outlier_fraction,
                max_neighbors_cap=self.max_neighbors_cap,
            )

        if self.backend in ("python", "verify"):
            self._py = _PyExactStorm(
                window_size=self.window_size,
                max_radius=self.max_radius,
                calibration_size=self.calibration_size,
                outlier_fraction=self.outlier_fraction,
            )

    @property
    def radius_(self) -> float | None:
        if self.backend == "python":
            assert self._py is not None
            return self._py.radius_
        assert self._cpp is not None
        return self._cpp.radius

    def fit_partial(self, X: Any, y: int | None = None) -> ExactStorm:
        x = as_1d_f64(X, "ExactStorm")
        if self.backend == "python":
            assert self._py is not None
            self._py.fit_partial(x, y)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._py.fit_partial(x, y)
            self._cpp.fit_partial(x)
            return self
        self._cpp.fit_partial(x)
        return self

    def score_partial(self, X: Any) -> float:
        x = as_1d_f64(X, "ExactStorm")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.score_partial(x))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_s = float(self._py.score_partial(x))
            cpp_s = float(self._cpp.score_partial(x))
            _assert_close_scalar("ExactStorm", cpp_s, py_s)
            return cpp_s
        return float(self._cpp.score_partial(x))

    def fit_score_partial(self, X: Any, y: int | None = None) -> float:
        x = as_1d_f64(X, "ExactStorm")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.fit_score_partial(x, y))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_s = float(self._py.fit_score_partial(x, y))
            cpp_s = float(self._cpp.fit_score_partial(x))
            _assert_close_scalar("ExactStorm", cpp_s, py_s)
            return cpp_s
        return float(self._cpp.fit_score_partial(x))

    def fit(self, X: Any, y: NDArray[Any] | None = None) -> ExactStorm:
        X_arr = as_2d_f64(X, "ExactStorm")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return self
        if self.backend == "python":
            assert self._py is not None
            self._py.fit(X_arr, y)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._py.fit(X_arr, y)
            self._cpp.fit_batch(X_arr)
            return self
        self._cpp.fit_batch(X_arr)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        X_arr = as_2d_f64(X, "ExactStorm")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.score(X_arr), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_scores = np.asarray(self._py.score(X_arr), dtype=np.float64)
            cpp_scores = np.asarray(
                self._cpp.score_batch(X_arr, opt_in_metal_f32=self.use_metal_f32),
                dtype=np.float64,
            )
            tol = (1e-4, 1e-4) if self.use_metal_f32 else (1e-9, 1e-11)
            _assert_close_array("ExactStorm.score", cpp_scores, py_scores, rtol=tol[0], atol=tol[1])
            return cpp_scores
        return np.asarray(
            self._cpp.score_batch(X_arr, opt_in_metal_f32=self.use_metal_f32),
            dtype=np.float64,
        )

    def fit_score(self, X: Any, y: NDArray[Any] | None = None) -> NDArray[np.float64]:
        X_arr = as_2d_f64(X, "ExactStorm")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.fit_score(X_arr, y), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_scores = np.asarray(self._py.fit_score(X_arr, y), dtype=np.float64)
            cpp_scores = np.asarray(self._cpp.fit_score_batch(X_arr), dtype=np.float64)
            _assert_close_array("ExactStorm.fit_score", cpp_scores, py_scores)
            return cpp_scores
        return np.asarray(self._cpp.fit_score_batch(X_arr), dtype=np.float64)

    def __getstate__(self) -> dict[str, Any]:
        if self.backend == "python":
            return {
                "format": _SNAPSHOT_FORMAT,
                "model": "ExactStorm",
                "backend": "python",
                "py_model": self._py,
                "params": {
                    "window_size": self.window_size,
                    "max_radius": self.max_radius,
                    "calibration_size": self.calibration_size,
                    "outlier_fraction": self.outlier_fraction,
                    "use_metal_f32": self.use_metal_f32,
                    "max_neighbors_cap": self.max_neighbors_cap,
                },
            }
        assert self._cpp is not None
        return {
            "format": _SNAPSHOT_FORMAT,
            "model": "ExactStorm",
            "backend": self.backend,
            "params": {
                "window_size": self.window_size,
                "max_radius": self.max_radius,
                "calibration_size": self.calibration_size,
                "outlier_fraction": self.outlier_fraction,
                "use_metal_f32": self.use_metal_f32,
                "max_neighbors_cap": self.max_neighbors_cap,
            },
            "snapshot": self._cpp.save_snapshot(),
            "py_model": self._py if self.backend == "verify" else None,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, dict)
            or state.get("format") != _SNAPSHOT_FORMAT
            or state.get("model") != "ExactStorm"
        ):
            raise ValueError("ExactStorm: invalid or corrupt pickle state.")
        backend = _validate_backend(state.get("backend", "cpp"))
        params = state.get("params", {})
        self.backend = backend
        self.window_size = int(params.get("window_size", 10000))
        self.max_radius = params.get("max_radius", None)
        self.calibration_size = int(params.get("calibration_size", 256))
        self.outlier_fraction = float(params.get("outlier_fraction", 0.05))
        self.use_metal_f32 = bool(params.get("use_metal_f32", False))
        self.max_neighbors_cap = int(params.get("max_neighbors_cap", 0))

        if backend == "python":
            self._cpp = None
            self._py = state["py_model"]
            return

        blob = _validate_snapshot_state(state, "ExactStorm")
        cpp = _pysad_cpp.CppExactStorm(window_size=1)
        cpp.load_snapshot(blob)
        self._cpp = cpp
        self.window_size = cpp.window_size
        self.max_neighbors_cap = cpp.max_neighbors_cap
        self._py = state.get("py_model", None)


# =============================================================================
# 5. PEWMA
# =============================================================================


class PEWMA(BaseModel):
    """C++-accelerated Probabilistic EWMA univariate detector (drop-in BaseModel)."""

    _input_kind: ClassVar[Literal["multivariate", "univariate", "timestamped", "edge"]] = (
        "univariate"
    )
    _is_cpp_accelerated: ClassVar[bool] = True

    def __init__(
        self,
        alpha: float = 0.99,
        beta: float = 1.0,
        training_period: int = 14,
        *,
        backend: str = "cpp",
    ) -> None:
        self.backend = _validate_backend(backend)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.training_period = _require_pos_int("training_period", training_period)

        self._cpp: _pysad_cpp.CppPEWMA | None = None
        self._py: _PyPEWMA | None = None

        if self.backend in ("cpp", "verify"):
            self._cpp = _pysad_cpp.CppPEWMA(
                alpha=self.alpha,
                beta=self.beta,
                training_period=self.training_period,
            )

        if self.backend in ("python", "verify"):
            self._py = _PyPEWMA(
                alpha=self.alpha,
                beta=self.beta,
                training_period=self.training_period,
            )

    @property
    def count_(self) -> int:
        if self.backend == "python":
            assert self._py is not None
            return int(self._py.count_)
        assert self._cpp is not None
        return int(self._cpp.count)

    @property
    def s1_(self) -> float:
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.s1_)
        assert self._cpp is not None
        return float(self._cpp.s1)

    @property
    def s2_(self) -> float:
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.s2_)
        assert self._cpp is not None
        return float(self._cpp.s2)

    def fit_partial(self, X: Any, y: int | None = None) -> PEWMA:
        v = as_univariate_scalar(X, "PEWMA")
        if self.backend == "python":
            assert self._py is not None
            self._py.fit_partial(v, y)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._py.fit_partial(v, y)
            self._cpp.fit_partial(v)
            return self
        self._cpp.fit_partial(v)
        return self

    def score_partial(self, X: Any) -> float:
        v = as_univariate_scalar(X, "PEWMA")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.score_partial(v))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_s = float(self._py.score_partial(v))
            cpp_s = float(self._cpp.score_partial(v))
            _assert_close_scalar("PEWMA", cpp_s, py_s)
            return cpp_s
        return float(self._cpp.score_partial(v))

    def fit_score_partial(self, X: Any, y: int | None = None) -> float:
        v = as_univariate_scalar(X, "PEWMA")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.fit_score_partial(v, y))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_s = float(self._py.fit_score_partial(v, y))
            cpp_s = float(self._cpp.fit_score_partial(v))
            _assert_close_scalar("PEWMA", cpp_s, py_s)
            return cpp_s
        return float(self._cpp.fit_score_partial(v))

    def fit(self, X: Any, y: NDArray[Any] | None = None) -> PEWMA:
        X_arr = as_univariate_batch_f64(X, "PEWMA")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return self
        if self.backend == "python":
            assert self._py is not None
            self._py.fit(X_arr, y)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._py.fit(X_arr, y)
            self._cpp.fit_batch(X_arr)
            return self
        self._cpp.fit_batch(X_arr)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        X_arr = as_univariate_batch_f64(X, "PEWMA")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.score(X_arr), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_scores = np.asarray(self._py.score(X_arr), dtype=np.float64)
            cpp_scores = np.asarray(self._cpp.score_batch(X_arr), dtype=np.float64)
            _assert_close_array("PEWMA.score", cpp_scores, py_scores)
            return cpp_scores
        return np.asarray(self._cpp.score_batch(X_arr), dtype=np.float64)

    def fit_score(self, X: Any, y: NDArray[Any] | None = None) -> NDArray[np.float64]:
        X_arr = as_univariate_batch_f64(X, "PEWMA")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.fit_score(X_arr, y), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_scores = np.asarray(self._py.fit_score(X_arr, y), dtype=np.float64)
            cpp_scores = np.asarray(self._cpp.fit_score_batch(X_arr), dtype=np.float64)
            _assert_close_array("PEWMA.fit_score", cpp_scores, py_scores)
            return cpp_scores
        return np.asarray(self._cpp.fit_score_batch(X_arr), dtype=np.float64)

    def __getstate__(self) -> dict[str, Any]:
        if self.backend == "python":
            return {
                "format": _SNAPSHOT_FORMAT,
                "model": "PEWMA",
                "backend": "python",
                "py_model": self._py,
                "params": {
                    "alpha": self.alpha,
                    "beta": self.beta,
                    "training_period": self.training_period,
                },
            }
        assert self._cpp is not None
        return {
            "format": _SNAPSHOT_FORMAT,
            "model": "PEWMA",
            "backend": self.backend,
            "params": {
                "alpha": self.alpha,
                "beta": self.beta,
                "training_period": self.training_period,
            },
            "snapshot": self._cpp.save_snapshot(),
            "py_model": self._py if self.backend == "verify" else None,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, dict)
            or state.get("format") != _SNAPSHOT_FORMAT
            or state.get("model") != "PEWMA"
        ):
            raise ValueError("PEWMA: invalid or corrupt pickle state.")
        backend = _validate_backend(state.get("backend", "cpp"))
        params = state.get("params", {})
        self.backend = backend
        self.alpha = float(params.get("alpha", 0.99))
        self.beta = float(params.get("beta", 1.0))
        self.training_period = int(params.get("training_period", 14))

        if backend == "python":
            self._cpp = None
            self._py = state["py_model"]
            return

        blob = _validate_snapshot_state(state, "PEWMA")
        cpp = _pysad_cpp.CppPEWMA()
        cpp.load_snapshot(blob)
        self._cpp = cpp
        self.alpha = cpp.alpha
        self.beta = cpp.beta
        self.training_period = cpp.training_period
        self._py = state.get("py_model", None)


# =============================================================================
# 6. MedianAbsoluteDeviation
# =============================================================================


class MedianAbsoluteDeviation(BaseModel):
    """C++-accelerated O(log m) Sliding-Window MAD univariate detector (drop-in BaseModel)."""

    _input_kind: ClassVar[Literal["multivariate", "univariate", "timestamped", "edge"]] = (
        "univariate"
    )
    _is_cpp_accelerated: ClassVar[bool] = True

    def __init__(
        self,
        window_size: int = 500,
        absolute: bool = True,
        b: float = 1.4826,
        *,
        backend: str = "cpp",
    ) -> None:
        self.backend = _validate_backend(backend)
        self.window_size = _require_pos_int("window_size", window_size)
        self.absolute = bool(absolute)
        self.b = float(b)

        self._cpp: _pysad_cpp.CppMedianAbsoluteDeviation | None = None
        self._py: _PyMedianAbsoluteDeviation | None = None

        if self.backend in ("cpp", "verify"):
            self._cpp = _pysad_cpp.CppMedianAbsoluteDeviation(
                window_size=self.window_size,
                absolute=self.absolute,
                b=self.b,
            )

        if self.backend in ("python", "verify"):
            self._py = _PyMedianAbsoluteDeviation(
                window_size=self.window_size,
                absolute=self.absolute,
                b=self.b,
            )

    def fit_partial(self, X: Any, y: int | None = None) -> MedianAbsoluteDeviation:
        v = as_univariate_scalar(X, "MedianAbsoluteDeviation")
        if self.backend == "python":
            assert self._py is not None
            self._py.fit_partial(v, y)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._py.fit_partial(v, y)
            self._cpp.fit_partial(v)
            return self
        self._cpp.fit_partial(v)
        return self

    def score_partial(self, X: Any) -> float:
        v = as_univariate_scalar(X, "MedianAbsoluteDeviation")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.score_partial(v))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_s = float(self._py.score_partial(v))
            cpp_s = float(self._cpp.score_partial(v))
            _assert_close_scalar("MedianAbsoluteDeviation", cpp_s, py_s)
            return cpp_s
        return float(self._cpp.score_partial(v))

    def fit_score_partial(self, X: Any, y: int | None = None) -> float:
        v = as_univariate_scalar(X, "MedianAbsoluteDeviation")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.fit_score_partial(v, y))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_s = float(self._py.fit_score_partial(v, y))
            cpp_s = float(self._cpp.fit_score_partial(v))
            _assert_close_scalar("MedianAbsoluteDeviation", cpp_s, py_s)
            return cpp_s
        return float(self._cpp.fit_score_partial(v))

    def fit(self, X: Any, y: NDArray[Any] | None = None) -> MedianAbsoluteDeviation:
        X_arr = as_univariate_batch_f64(X, "MedianAbsoluteDeviation")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return self
        if self.backend == "python":
            assert self._py is not None
            self._py.fit(X_arr, y)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._py.fit(X_arr, y)
            self._cpp.fit_batch(X_arr)
            return self
        self._cpp.fit_batch(X_arr)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        X_arr = as_univariate_batch_f64(X, "MedianAbsoluteDeviation")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.score(X_arr), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_scores = np.asarray(self._py.score(X_arr), dtype=np.float64)
            cpp_scores = np.asarray(self._cpp.score_batch(X_arr), dtype=np.float64)
            _assert_close_array("MedianAbsoluteDeviation.score", cpp_scores, py_scores)
            return cpp_scores
        return np.asarray(self._cpp.score_batch(X_arr), dtype=np.float64)

    def fit_score(self, X: Any, y: NDArray[Any] | None = None) -> NDArray[np.float64]:
        X_arr = as_univariate_batch_f64(X, "MedianAbsoluteDeviation")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.fit_score(X_arr, y), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_scores = np.asarray(self._py.fit_score(X_arr, y), dtype=np.float64)
            cpp_scores = np.asarray(self._cpp.fit_score_batch(X_arr), dtype=np.float64)
            _assert_close_array("MedianAbsoluteDeviation.fit_score", cpp_scores, py_scores)
            return cpp_scores
        return np.asarray(self._cpp.fit_score_batch(X_arr), dtype=np.float64)

    def __getstate__(self) -> dict[str, Any]:
        if self.backend == "python":
            return {
                "format": _SNAPSHOT_FORMAT,
                "model": "MedianAbsoluteDeviation",
                "backend": "python",
                "py_model": self._py,
                "params": {
                    "window_size": self.window_size,
                    "absolute": self.absolute,
                    "b": self.b,
                },
            }
        assert self._cpp is not None
        return {
            "format": _SNAPSHOT_FORMAT,
            "model": "MedianAbsoluteDeviation",
            "backend": self.backend,
            "params": {
                "window_size": self.window_size,
                "absolute": self.absolute,
                "b": self.b,
            },
            "snapshot": self._cpp.save_snapshot(),
            "py_model": self._py if self.backend == "verify" else None,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, dict)
            or state.get("format") != _SNAPSHOT_FORMAT
            or state.get("model") != "MedianAbsoluteDeviation"
        ):
            raise ValueError("MedianAbsoluteDeviation: invalid or corrupt pickle state.")
        backend = _validate_backend(state.get("backend", "cpp"))
        params = state.get("params", {})
        self.backend = backend
        self.window_size = int(params.get("window_size", 500))
        self.absolute = bool(params.get("absolute", True))
        self.b = float(params.get("b", 1.4826))

        if backend == "python":
            self._cpp = None
            self._py = state["py_model"]
            return

        blob = _validate_snapshot_state(state, "MedianAbsoluteDeviation")
        cpp = _pysad_cpp.CppMedianAbsoluteDeviation(window_size=1)
        cpp.load_snapshot(blob)
        self._cpp = cpp
        self.window_size = cpp.window_size
        self.absolute = cpp.absolute
        self.b = cpp.b
        self._py = state.get("py_model", None)


# =============================================================================
# 7. StreamKMPlusPlus
# =============================================================================


class _StreamKMRecordingRng:
    """Proxies numpy.random.RandomState to record exact draws for Tier-2 StreamKM++ replay."""

    def __init__(self, base_rng: np.random.RandomState) -> None:
        self._base = base_rng
        self._tape: _pysad_cpp.ReplayRng | None = None

    def start_tape(self) -> _pysad_cpp.ReplayRng:
        self._tape = _pysad_cpp.ReplayRng()
        return self._tape

    def stop_tape(self) -> _pysad_cpp.ReplayRng | None:
        tape = self._tape
        self._tape = None
        return tape

    def choice(
        self, a: Any, size: Any = None, replace: bool = True, p: Any = None
    ) -> Any:
        out = self._base.choice(a, size=size, replace=replace, p=p)
        if self._tape is not None:
            if np.ndim(out) == 0:
                self._tape.push_int(int(out))
            else:
                for v in np.asarray(out).ravel():
                    self._tape.push_int(int(v))
        return out

    def uniform(self, low: float = 0.0, high: float = 1.0, size: Any = None) -> Any:
        out = self._base.uniform(low=low, high=high, size=size)
        if self._tape is not None:
            if np.ndim(out) == 0:
                if low == 0.0 and high == 1.0:
                    self._tape.push_uniform(float(out))
                else:
                    self._tape.push_uniform_range(float(out))
            else:
                for v in np.asarray(out, dtype=np.float64).ravel():
                    self._tape.push_uniform_range(float(v))
        return out

    def get_state(self) -> Any:
        return self._base.get_state()

    def set_state(self, state: Any) -> None:
        self._base.set_state(state)

    def __getstate__(self) -> dict[str, Any]:
        return {"base": self._base}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._base = state["base"]
        self._tape = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


class StreamKMPlusPlus(BaseModel):
    """C++-accelerated StreamKM++ Coreset k-Means++ detector (drop-in BaseModel)."""

    _is_cpp_accelerated: ClassVar[bool] = True

    def __init__(
        self,
        num_clusters: int = 5,
        coreset_size: int = 200,
        num_iterations: int = 10,
        n_max: int = 1_000_000,
        random_state: int | np.random.RandomState | None = None,
        use_rust: bool = False,
        *,
        backend: str = "cpp",
    ) -> None:
        self.backend = _validate_backend(backend)
        self.num_clusters = _require_pos_int("num_clusters", num_clusters)
        self.coreset_size = _require_pos_int("coreset_size", coreset_size)
        self.num_iterations = _require_pos_int("num_iterations", num_iterations)
        self.n_max = _require_pos_int("n_max", n_max)
        self.random_state = random_state
        self.use_rust = bool(use_rust)

        self._cpp: _pysad_cpp.CppStreamKMPlusPlus | None = None
        self._py: _PyStreamKMPlusPlus | None = None
        self._rec_rng: _StreamKMRecordingRng | None = None

        if self.backend in ("cpp", "verify"):
            seed = _seed_from_random_state(random_state)
            self._cpp = _pysad_cpp.CppStreamKMPlusPlus(
                num_clusters=self.num_clusters,
                coreset_size=self.coreset_size,
                num_iterations=self.num_iterations,
                n_max=self.n_max,
                seed=seed,
            )

        if self.backend in ("python", "verify"):
            self._py = _PyStreamKMPlusPlus(
                num_clusters=self.num_clusters,
                coreset_size=self.coreset_size,
                num_iterations=self.num_iterations,
                n_max=self.n_max,
                random_state=random_state,
                use_rust=False if self.backend == "verify" else self.use_rust,
            )
            if self.backend == "verify":
                self._rec_rng = _StreamKMRecordingRng(self._py.rng_)
                self._py.rng_ = self._rec_rng  # type: ignore[assignment]

    @property
    def centers_(self) -> NDArray[np.float64]:
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.centers_, dtype=np.float64)
        assert self._cpp is not None
        return np.asarray(self._cpp.centers, dtype=np.float64)

    def fit_partial(self, X: Any, y: int | None = None) -> StreamKMPlusPlus:
        x = as_1d_f64(X, "StreamKMPlusPlus")
        if self.backend == "python":
            assert self._py is not None
            self._py.fit_partial(x, y)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None and self._rec_rng is not None
            tape = self._rec_rng.start_tape()
            try:
                self._py.fit_partial(x, y)
            finally:
                self._rec_rng.stop_tape()
            self._cpp.fit_partial_with_replay(x, tape)
            tape.assert_exhausted()
            return self
        self._cpp.fit_partial(x)
        return self

    def score_partial(self, X: Any) -> float:
        x = as_1d_f64(X, "StreamKMPlusPlus")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.score_partial(x))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_s = float(self._py.score_partial(x))
            cpp_s = float(self._cpp.score_partial(x))
            _assert_close_scalar("StreamKMPlusPlus", cpp_s, py_s, rtol=1e-8, atol=1e-10)
            return cpp_s
        return float(self._cpp.score_partial(x))

    def fit_score_partial(self, X: Any, y: int | None = None) -> float:
        x = as_1d_f64(X, "StreamKMPlusPlus")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.fit_score_partial(x, y))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None and self._rec_rng is not None
            tape = self._rec_rng.start_tape()
            try:
                py_s = float(self._py.fit_score_partial(x, y))
            finally:
                self._rec_rng.stop_tape()
            cpp_s = float(self._cpp.fit_score_partial_with_replay(x, tape))
            tape.assert_exhausted()
            _assert_close_scalar("StreamKMPlusPlus", cpp_s, py_s, rtol=1e-8, atol=1e-10)
            return cpp_s
        return float(self._cpp.fit_score_partial(x))

    def fit(self, X: Any, y: NDArray[Any] | None = None) -> StreamKMPlusPlus:
        X_arr = as_2d_f64(X, "StreamKMPlusPlus")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return self
        if self.backend == "python":
            assert self._py is not None
            self._py.fit(X_arr, y)
            return self
        if self.backend == "verify":
            for i in range(X_arr.shape[0]):
                self.fit_partial(X_arr[i], None if y is None else y[i])
            return self
        assert self._cpp is not None
        self._cpp.fit_batch(X_arr)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        X_arr = as_2d_f64(X, "StreamKMPlusPlus")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.score(X_arr), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_scores = np.asarray(self._py.score(X_arr), dtype=np.float64)
            cpp_scores = np.asarray(self._cpp.score_batch(X_arr), dtype=np.float64)
            _assert_close_array("StreamKMPlusPlus.score", cpp_scores, py_scores, rtol=1e-8, atol=1e-10)
            return cpp_scores
        return np.asarray(self._cpp.score_batch(X_arr), dtype=np.float64)

    def fit_score(self, X: Any, y: NDArray[Any] | None = None) -> NDArray[np.float64]:
        X_arr = as_2d_f64(X, "StreamKMPlusPlus")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.fit_score(X_arr, y), dtype=np.float64)
        if self.backend == "verify":
            return np.array(
                [
                    self.fit_score_partial(X_arr[i], None if y is None else y[i])
                    for i in range(X_arr.shape[0])
                ],
                dtype=np.float64,
            )
        assert self._cpp is not None
        return np.asarray(self._cpp.fit_score_batch(X_arr), dtype=np.float64)

    def __getstate__(self) -> dict[str, Any]:
        params = {
            "num_clusters": self.num_clusters,
            "coreset_size": self.coreset_size,
            "num_iterations": self.num_iterations,
            "n_max": self.n_max,
            "random_state": self.random_state,
            "use_rust": self.use_rust,
        }
        if self.backend == "python":
            return {
                "format": _SNAPSHOT_FORMAT,
                "model": "StreamKMPlusPlus",
                "backend": "python",
                "py_model": self._py,
                "params": params,
            }
        assert self._cpp is not None
        return {
            "format": _SNAPSHOT_FORMAT,
            "model": "StreamKMPlusPlus",
            "backend": self.backend,
            "params": params,
            "snapshot": self._cpp.save_snapshot(),
            "py_model": self._py if self.backend == "verify" else None,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, dict)
            or state.get("format") != _SNAPSHOT_FORMAT
            or state.get("model") != "StreamKMPlusPlus"
        ):
            raise ValueError("StreamKMPlusPlus: invalid or corrupt pickle state.")
        backend = _validate_backend(state.get("backend", "cpp"))
        params = state.get("params", {})
        self.backend = backend
        self.num_clusters = int(params.get("num_clusters", 5))
        self.coreset_size = int(params.get("coreset_size", 200))
        self.num_iterations = int(params.get("num_iterations", 10))
        self.n_max = int(params.get("n_max", 1_000_000))
        self.random_state = params.get("random_state", None)
        self.use_rust = bool(params.get("use_rust", False))
        self._rec_rng = None

        if backend == "python":
            self._cpp = None
            self._py = state["py_model"]
            return

        blob = _validate_snapshot_state(state, "StreamKMPlusPlus")
        cpp = _pysad_cpp.CppStreamKMPlusPlus()
        cpp.load_snapshot(blob)
        self._cpp = cpp
        self.num_clusters = cpp.num_clusters
        self.coreset_size = cpp.coreset_size
        self.num_iterations = cpp.num_iterations
        self.n_max = cpp.n_max
        self._py = state.get("py_model", None)
        if self.backend == "verify" and self._py is not None:
            if isinstance(self._py.rng_, _StreamKMRecordingRng):
                self._rec_rng = self._py.rng_
            else:
                self._rec_rng = _StreamKMRecordingRng(self._py.rng_)
                self._py.rng_ = self._rec_rng  # type: ignore[assignment]


# =============================================================================
# 8. KNNCAD
# =============================================================================


class KNNCAD(BaseModel):
    """C++-accelerated Conformalized k-NN Anomaly Detector (drop-in BaseModel)."""

    _input_kind: ClassVar[Literal["multivariate", "univariate", "timestamped", "edge"]] = (
        "univariate"
    )
    _is_cpp_accelerated: ClassVar[bool] = True

    def __init__(
        self,
        probationary_period: float,
        *,
        backend: str = "cpp",
    ) -> None:
        self.backend = _validate_backend(backend)
        min_probationary_period = 48  # dim(19) + k(27) + 2
        if isinstance(probationary_period, bool) or not isinstance(
            probationary_period, numbers.Real
        ):
            raise TypeError(
                f"probationary_period must be an int or an integral float, got {probationary_period!r}."
            )
        if not isinstance(probationary_period, numbers.Integral) and not (
            math.isfinite(probationary_period) and float(probationary_period).is_integer()
        ):
            raise ValueError(
                f"probationary_period must be a whole number, got {probationary_period!r}."
            )
        pp = int(probationary_period)
        if pp < min_probationary_period:
            raise ValueError(
                f"probationary_period must be at least {min_probationary_period}, got {pp}."
            )

        self.probationary_period = pp
        self.probationaryPeriod = pp

        self._cpp: _pysad_cpp.CppKNNCAD | None = None
        self._py: _PyKNNCAD | None = None

        if self.backend in ("cpp", "verify"):
            self._cpp = _pysad_cpp.CppKNNCAD(probationary_period=self.probationary_period)

        if self.backend in ("python", "verify"):
            self._py = _PyKNNCAD(probationary_period=self.probationary_period)

    @property
    def sigma(self) -> NDArray[np.float64]:
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.sigma, dtype=np.float64)
        assert self._cpp is not None
        return np.asarray(self._cpp.sigma, dtype=np.float64)

    def fit_partial(self, X: Any, y: int | None = None) -> KNNCAD:
        v = as_univariate_scalar(X, "KNNCAD")
        if self.backend == "python":
            assert self._py is not None
            self._py.fit_partial(v, y)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._py.fit_partial(v, y)
            self._cpp.fit_partial(v)
            return self
        self._cpp.fit_partial(v)
        return self

    def score_partial(self, X: Any) -> float:
        v = as_univariate_scalar(X, "KNNCAD")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.score_partial(v))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_s = float(self._py.score_partial(v))
            cpp_s = float(self._cpp.score_partial(v))
            _assert_close_scalar("KNNCAD", cpp_s, py_s)
            return cpp_s
        return float(self._cpp.score_partial(v))

    def fit_score_partial(self, X: Any, y: int | None = None) -> float:
        v = as_univariate_scalar(X, "KNNCAD")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.fit_score_partial(v, y))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_s = float(self._py.fit_score_partial(v, y))
            cpp_s = float(self._cpp.fit_score_partial(v))
            _assert_close_scalar("KNNCAD", cpp_s, py_s)
            return cpp_s
        return float(self._cpp.fit_score_partial(v))

    def fit(self, X: Any, y: NDArray[Any] | None = None) -> KNNCAD:
        X_arr = as_univariate_batch_f64(X, "KNNCAD")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return self
        if self.backend == "python":
            assert self._py is not None
            self._py.fit(X_arr, y)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._py.fit(X_arr, y)
            self._cpp.fit_batch(X_arr)
            return self
        self._cpp.fit_batch(X_arr)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        X_arr = as_univariate_batch_f64(X, "KNNCAD")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.score(X_arr), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_scores = np.asarray(self._py.score(X_arr), dtype=np.float64)
            cpp_scores = np.asarray(self._cpp.score_batch(X_arr), dtype=np.float64)
            _assert_close_array("KNNCAD.score", cpp_scores, py_scores)
            return cpp_scores
        return np.asarray(self._cpp.score_batch(X_arr), dtype=np.float64)

    def fit_score(self, X: Any, y: NDArray[Any] | None = None) -> NDArray[np.float64]:
        X_arr = as_univariate_batch_f64(X, "KNNCAD")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.fit_score(X_arr, y), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_scores = np.asarray(self._py.fit_score(X_arr, y), dtype=np.float64)
            cpp_scores = np.asarray(self._cpp.fit_score_batch(X_arr), dtype=np.float64)
            _assert_close_array("KNNCAD.fit_score", cpp_scores, py_scores)
            return cpp_scores
        return np.asarray(self._cpp.fit_score_batch(X_arr), dtype=np.float64)

    def __getstate__(self) -> dict[str, Any]:
        params = {"probationary_period": self.probationary_period}
        if self.backend == "python":
            return {
                "format": _SNAPSHOT_FORMAT,
                "model": "KNNCAD",
                "backend": "python",
                "py_model": self._py,
                "params": params,
            }
        assert self._cpp is not None
        return {
            "format": _SNAPSHOT_FORMAT,
            "model": "KNNCAD",
            "backend": self.backend,
            "params": params,
            "snapshot": self._cpp.save_snapshot(),
            "py_model": self._py if self.backend == "verify" else None,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, dict)
            or state.get("format") != _SNAPSHOT_FORMAT
            or state.get("model") != "KNNCAD"
        ):
            raise ValueError("KNNCAD: invalid or corrupt pickle state.")
        backend = _validate_backend(state.get("backend", "cpp"))
        params = state.get("params", {})
        self.backend = backend
        self.probationary_period = int(params.get("probationary_period", 150))
        self.probationaryPeriod = self.probationary_period

        if backend == "python":
            self._cpp = None
            self._py = state["py_model"]
            return

        blob = _validate_snapshot_state(state, "KNNCAD")
        cpp = _pysad_cpp.CppKNNCAD(probationary_period=48)
        cpp.load_snapshot(blob)
        self._cpp = cpp
        self.probationary_period = cpp.probationary_period
        self.probationaryPeriod = cpp.probationary_period
        self._py = state.get("py_model", None)


# =============================================================================
# 9. StandardAbsoluteDeviation
# =============================================================================


class StandardAbsoluteDeviation(BaseModel):
    """C++-accelerated Welford Online Standard Deviation detector (drop-in BaseModel)."""

    _input_kind: ClassVar[Literal["multivariate", "univariate", "timestamped", "edge"]] = (
        "univariate"
    )
    _is_cpp_accelerated: ClassVar[bool] = True

    def __init__(
        self,
        subtracted_statistic: str = "mean",
        absolute: bool = True,
        window_size: int = 500,
        *,
        backend: str = "cpp",
    ) -> None:
        self.backend = _validate_backend(backend)
        self.window_size = _require_pos_int("window_size", window_size)
        if subtracted_statistic not in ("mean", "median"):
            raise ValueError("Unknown subtracted_statistic value! Please choose median or mean.")
        self.subtracted_statistic = subtracted_statistic
        self.absolute = bool(absolute)

        self._cpp: _pysad_cpp.CppStandardAbsoluteDeviation | None = None
        self._py: _PyStandardAbsoluteDeviation | None = None

        if self.backend in ("cpp", "verify"):
            self._cpp = _pysad_cpp.CppStandardAbsoluteDeviation(
                subtracted_statistic=self.subtracted_statistic,
                absolute=self.absolute,
                window_size=self.window_size,
            )

        if self.backend in ("python", "verify"):
            self._py = _PyStandardAbsoluteDeviation(
                subtracted_statistic=self.subtracted_statistic,
                absolute=self.absolute,
                window_size=self.window_size,
            )

    def fit_partial(self, X: Any, y: int | None = None) -> StandardAbsoluteDeviation:
        v = as_univariate_scalar(X, "StandardAbsoluteDeviation")
        if self.backend == "python":
            assert self._py is not None
            self._py.fit_partial(v, y)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._py.fit_partial(v, y)
            self._cpp.fit_partial(v)
            return self
        self._cpp.fit_partial(v)
        return self

    def score_partial(self, X: Any) -> float:
        v = as_univariate_scalar(X, "StandardAbsoluteDeviation")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.score_partial(v))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_s = float(self._py.score_partial(v))
            cpp_s = float(self._cpp.score_partial(v))
            _assert_close_scalar("StandardAbsoluteDeviation", cpp_s, py_s)
            return cpp_s
        return float(self._cpp.score_partial(v))

    def fit_score_partial(self, X: Any, y: int | None = None) -> float:
        v = as_univariate_scalar(X, "StandardAbsoluteDeviation")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.fit_score_partial(v, y))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_s = float(self._py.fit_score_partial(v, y))
            cpp_s = float(self._cpp.fit_score_partial(v))
            _assert_close_scalar("StandardAbsoluteDeviation", cpp_s, py_s)
            return cpp_s
        return float(self._cpp.fit_score_partial(v))

    def fit(self, X: Any, y: NDArray[Any] | None = None) -> StandardAbsoluteDeviation:
        X_arr = as_univariate_batch_f64(X, "StandardAbsoluteDeviation")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return self
        if self.backend == "python":
            assert self._py is not None
            self._py.fit(X_arr, y)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._py.fit(X_arr, y)
            self._cpp.fit_batch(X_arr)
            return self
        self._cpp.fit_batch(X_arr)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        X_arr = as_univariate_batch_f64(X, "StandardAbsoluteDeviation")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.score(X_arr), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_scores = np.asarray(self._py.score(X_arr), dtype=np.float64)
            cpp_scores = np.asarray(self._cpp.score_batch(X_arr), dtype=np.float64)
            _assert_close_array("StandardAbsoluteDeviation.score", cpp_scores, py_scores)
            return cpp_scores
        return np.asarray(self._cpp.score_batch(X_arr), dtype=np.float64)

    def fit_score(self, X: Any, y: NDArray[Any] | None = None) -> NDArray[np.float64]:
        X_arr = as_univariate_batch_f64(X, "StandardAbsoluteDeviation")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.fit_score(X_arr, y), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_scores = np.asarray(self._py.fit_score(X_arr, y), dtype=np.float64)
            cpp_scores = np.asarray(self._cpp.fit_score_batch(X_arr), dtype=np.float64)
            _assert_close_array("StandardAbsoluteDeviation.fit_score", cpp_scores, py_scores)
            return cpp_scores
        return np.asarray(self._cpp.fit_score_batch(X_arr), dtype=np.float64)

    def __getstate__(self) -> dict[str, Any]:
        params = {
            "subtracted_statistic": self.subtracted_statistic,
            "absolute": self.absolute,
            "window_size": self.window_size,
        }
        if self.backend == "python":
            return {
                "format": _SNAPSHOT_FORMAT,
                "model": "StandardAbsoluteDeviation",
                "backend": "python",
                "py_model": self._py,
                "params": params,
            }
        assert self._cpp is not None
        return {
            "format": _SNAPSHOT_FORMAT,
            "model": "StandardAbsoluteDeviation",
            "backend": self.backend,
            "params": params,
            "snapshot": self._cpp.save_snapshot(),
            "py_model": self._py if self.backend == "verify" else None,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, dict)
            or state.get("format") != _SNAPSHOT_FORMAT
            or state.get("model") != "StandardAbsoluteDeviation"
        ):
            raise ValueError("StandardAbsoluteDeviation: invalid or corrupt pickle state.")
        backend = _validate_backend(state.get("backend", "cpp"))
        params = state.get("params", {})
        self.backend = backend
        self.subtracted_statistic = str(params.get("subtracted_statistic", "mean"))
        self.absolute = bool(params.get("absolute", True))
        self.window_size = int(params.get("window_size", 500))

        if backend == "python":
            self._cpp = None
            self._py = state["py_model"]
            return

        blob = _validate_snapshot_state(state, "StandardAbsoluteDeviation")
        cpp = _pysad_cpp.CppStandardAbsoluteDeviation()
        cpp.load_snapshot(blob)
        self._cpp = cpp
        self.subtracted_statistic = (
            "median"
            if cpp.subtracted_statistic == _pysad_cpp.SubtractedStat.Median
            else "mean"
        )
        self.absolute = cpp.absolute
        self.window_size = cpp.window_size
        self._py = state.get("py_model", None)


# =============================================================================
# 10. xStream
# =============================================================================


class xStream(BaseModel):
    """C++-accelerated StreamHash + Half-Space Chains detector (drop-in BaseModel)."""

    _is_cpp_accelerated: ClassVar[bool] = True

    def __init__(
        self,
        num_components: int = 100,
        n_chains: int = 100,
        depth: int = 15,
        window_size: int = 256,
        random_state: int | np.random.RandomState | None = None,
        *,
        backend: str = "cpp",
    ) -> None:
        self.backend = _validate_backend(backend)
        self.num_components = _require_pos_int("num_components", num_components)
        self.n_chains = _require_pos_int("n_chains", n_chains)
        self.depth = _require_pos_int("depth", depth)
        self.window_size = _require_pos_int("window_size", window_size)
        self.random_state = random_state

        self._cpp: _pysad_cpp.CppxStream | None = None
        self._py: _PyXStream | None = None

        if self.backend in ("cpp", "verify"):
            seed = _seed_from_random_state(random_state)
            self._cpp = _pysad_cpp.CppxStream(
                num_components=self.num_components,
                n_chains=self.n_chains,
                depth=self.depth,
                window_size=self.window_size,
                seed=seed,
            )

        if self.backend in ("python", "verify"):
            self._py = _PyXStream(
                num_components=self.num_components,
                n_chains=self.n_chains,
                depth=self.depth,
                window_size=self.window_size,
                random_state=random_state,
            )

        if self.backend == "verify":
            assert self._cpp is not None and self._py is not None
            self._cpp.set_chains_for_replay(
                np.ascontiguousarray(self._py.hs_chains.fs, dtype=np.uint32),
                np.ascontiguousarray(self._py.hs_chains.rand_arr, dtype=np.float64),
            )

    def fit_partial(self, X: Any, y: int | None = None) -> xStream:
        x = as_1d_f64(X, "xStream")
        if self.backend == "python":
            assert self._py is not None
            self._py.fit_partial(x, y)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._py.fit_partial(x, y)
            self._cpp.fit_partial(x)
            return self
        self._cpp.fit_partial(x)
        return self

    def score_partial(self, X: Any) -> float:
        x = as_1d_f64(X, "xStream")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.score_partial(x))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_s = float(self._py.score_partial(x))
            cpp_s = float(self._cpp.score_partial(x))
            _assert_close_scalar("xStream", cpp_s, py_s)
            return cpp_s
        return float(self._cpp.score_partial(x))

    def fit_score_partial(self, X: Any, y: int | None = None) -> float:
        x = as_1d_f64(X, "xStream")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.fit_score_partial(x, y))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_s = float(self._py.fit_score_partial(x, y))
            cpp_s = float(self._cpp.fit_score_partial(x))
            _assert_close_scalar("xStream", cpp_s, py_s)
            return cpp_s
        return float(self._cpp.fit_score_partial(x))

    def score_explain_partial(self, X: Any) -> tuple[float, NDArray[np.float64]]:
        x = as_1d_f64(X, "xStream")
        if self.backend == "python":
            assert self._py is not None
            s, exp = self._py.score_explain_partial(x)
            return float(s), np.asarray(exp, dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_s, py_exp = self._py.score_explain_partial(x)
            cpp_s, cpp_exp = self._cpp.score_explain_partial(x)
            _assert_close_scalar("xStream", float(cpp_s), float(py_s))
            _assert_close_array(
                "xStream.score_explain",
                np.asarray(cpp_exp, dtype=np.float64),
                np.asarray(py_exp, dtype=np.float64),
                rtol=1e-7,
                atol=1e-9,
            )
            return float(cpp_s), np.asarray(cpp_exp, dtype=np.float64)
        s, exp = self._cpp.score_explain_partial(x)
        return float(s), np.asarray(exp, dtype=np.float64)

    def fit(self, X: Any, y: NDArray[Any] | None = None) -> xStream:
        X_arr = as_2d_f64(X, "xStream")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return self
        if self.backend == "python":
            assert self._py is not None
            self._py.fit(X_arr, y)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._py.fit(X_arr, y)
            self._cpp.fit_batch(X_arr)
            return self
        self._cpp.fit_batch(X_arr)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        X_arr = as_2d_f64(X, "xStream")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.score(X_arr), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_scores = np.asarray(self._py.score(X_arr), dtype=np.float64)
            cpp_scores = np.asarray(self._cpp.score_batch(X_arr), dtype=np.float64)
            _assert_close_array("xStream.score", cpp_scores, py_scores)
            return cpp_scores
        return np.asarray(self._cpp.score_batch(X_arr), dtype=np.float64)

    def fit_score(self, X: Any, y: NDArray[Any] | None = None) -> NDArray[np.float64]:
        X_arr = as_2d_f64(X, "xStream")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.fit_score(X_arr, y), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_scores = np.asarray(self._py.fit_score(X_arr, y), dtype=np.float64)
            cpp_scores = np.asarray(self._cpp.fit_score_batch(X_arr), dtype=np.float64)
            _assert_close_array("xStream.fit_score", cpp_scores, py_scores)
            return cpp_scores
        return np.asarray(self._cpp.fit_score_batch(X_arr), dtype=np.float64)

    def __getstate__(self) -> dict[str, Any]:
        params = {
            "num_components": self.num_components,
            "n_chains": self.n_chains,
            "depth": self.depth,
            "window_size": self.window_size,
            "random_state": self.random_state,
        }
        if self.backend == "python":
            return {
                "format": _SNAPSHOT_FORMAT,
                "model": "xStream",
                "backend": "python",
                "py_model": self._py,
                "params": params,
            }
        assert self._cpp is not None
        return {
            "format": _SNAPSHOT_FORMAT,
            "model": "xStream",
            "backend": self.backend,
            "params": params,
            "snapshot": self._cpp.save_snapshot(),
            "py_model": self._py if self.backend == "verify" else None,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, dict)
            or state.get("format") != _SNAPSHOT_FORMAT
            or state.get("model") != "xStream"
        ):
            raise ValueError("xStream: invalid or corrupt pickle state.")
        backend = _validate_backend(state.get("backend", "cpp"))
        params = state.get("params", {})
        self.backend = backend
        self.num_components = int(params.get("num_components", 100))
        self.n_chains = int(params.get("n_chains", 100))
        self.depth = int(params.get("depth", 15))
        self.window_size = int(params.get("window_size", 256))
        self.random_state = params.get("random_state", None)

        if backend == "python":
            self._cpp = None
            self._py = state["py_model"]
            return

        blob = _validate_snapshot_state(state, "xStream")
        cpp = _pysad_cpp.CppxStream(num_components=1, n_chains=1, depth=1, window_size=1)
        cpp.load_snapshot(blob)
        self._cpp = cpp
        self.num_components = cpp.num_components
        self.n_chains = cpp.n_chains
        self.depth = cpp.depth
        self.window_size = cpp.window_size
        self._py = state.get("py_model", None)


# =============================================================================
# 11. RSHash
# =============================================================================


class RSHash(BaseModel):
    """C++-accelerated Randomized Subspace Hashing detector (drop-in BaseModel)."""

    _is_cpp_accelerated: ClassVar[bool] = True

    def __init__(
        self,
        feature_mins: NDArray[np.float64] | list[float] | tuple[float, ...],
        feature_maxes: NDArray[np.float64] | list[float] | tuple[float, ...],
        decay: float = 0.015,
        num_components: int = 100,
        num_hash_fns: int = 1,
        hash_range: int = 10000,
        random_state: int | np.random.RandomState | None = None,
        *,
        backend: str = "cpp",
    ) -> None:
        self.backend = _validate_backend(backend)
        self.feature_mins = as_1d_f64(feature_mins, "RSHash")
        self.feature_maxes = as_1d_f64(feature_maxes, "RSHash")
        if self.feature_mins.shape != self.feature_maxes.shape:
            raise ValueError("feature_mins and feature_maxes must have the same length.")
        self.decay = float(decay)
        self.num_components = _require_pos_int("num_components", num_components)
        self.num_hash_fns = _require_pos_int("num_hash_fns", num_hash_fns)
        self.hash_range = _require_pos_int("hash_range", hash_range)
        self.random_state = random_state

        self._cpp: _pysad_cpp.CppRSHash | None = None
        self._py: _PyRSHash | None = None

        if self.backend in ("cpp", "verify"):
            seed = _seed_from_random_state(random_state)
            self._cpp = _pysad_cpp.CppRSHash(
                self.feature_mins,
                self.feature_maxes,
                decay=self.decay,
                num_components=self.num_components,
                num_hash_fns=self.num_hash_fns,
                hash_range=self.hash_range,
                seed=seed,
            )

        if self.backend in ("python", "verify"):
            self._py = _PyRSHash(
                self.feature_mins,
                self.feature_maxes,
                decay=self.decay,
                num_components=self.num_components,
                num_hash_fns=self.num_hash_fns,
                hash_range=self.hash_range,
                random_state=random_state,
            )

        if self.backend == "verify":
            assert self._cpp is not None and self._py is not None
            offsets = [0]
            for v in self._py.V:
                offsets.append(offsets[-1] + len(v))
            hash_a = np.array([a for a, _ in self._py._hash_params], dtype=np.uint64)
            hash_b = np.array([b for _, b in self._py._hash_params], dtype=np.uint64)
            self._cpp.set_params_for_replay(
                np.ascontiguousarray(self._py.f, dtype=np.float64),
                np.ascontiguousarray(self._py._V_flat, dtype=np.uint32),
                np.ascontiguousarray(offsets, dtype=np.uint32),
                np.ascontiguousarray(self._py._alpha_flat, dtype=np.float64),
                hash_a,
                hash_b,
            )

    def _py_slots(self, x: NDArray[np.float64]) -> NDArray[np.uint64]:
        assert self._py is not None
        slots = [self._py._cell_slots(key) for key in self._py._cell_keys(x)]
        return np.ascontiguousarray(slots, dtype=np.uint64)

    def fit_partial(self, X: Any, y: int | None = None) -> RSHash:
        x = as_1d_f64(X, "RSHash")
        if self.backend == "python":
            assert self._py is not None
            self._py.fit_partial(x, y)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            slots = self._py_slots(x)
            self._py.fit_partial(x, y)
            self._cpp.fit_slots(slots)
            return self
        self._cpp.fit_partial(x)
        return self

    def score_partial(self, X: Any) -> float:
        x = as_1d_f64(X, "RSHash")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.score_partial(x))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            slots = self._py_slots(x)
            py_s = float(self._py.score_partial(x))
            cpp_s = float(self._cpp.score_slots(slots))
            _assert_close_scalar("RSHash", cpp_s, py_s)
            return cpp_s
        return float(self._cpp.score_partial(x))

    def fit_score_partial(self, X: Any, y: int | None = None) -> float:
        x = as_1d_f64(X, "RSHash")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.fit_score_partial(x, y))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            slots = self._py_slots(x)
            py_s = float(self._py.fit_score_partial(x, y))
            cpp_s = float(self._cpp.fit_score_slots(slots))
            _assert_close_scalar("RSHash", cpp_s, py_s)
            return cpp_s
        return float(self._cpp.fit_score_partial(x))

    def fit(self, X: Any, y: NDArray[Any] | None = None) -> RSHash:
        X_arr = as_2d_f64(X, "RSHash")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return self
        if self.backend == "python":
            assert self._py is not None
            self._py.fit(X_arr, y)
            return self
        if self.backend == "verify":
            for i in range(X_arr.shape[0]):
                self.fit_partial(X_arr[i], None if y is None else y[i])
            return self
        assert self._cpp is not None
        self._cpp.fit_batch(X_arr)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        X_arr = as_2d_f64(X, "RSHash")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.score(X_arr), dtype=np.float64)
        if self.backend == "verify":
            return np.array(
                [self.score_partial(X_arr[i]) for i in range(X_arr.shape[0])],
                dtype=np.float64,
            )
        assert self._cpp is not None
        return np.asarray(self._cpp.score_batch(X_arr), dtype=np.float64)

    def fit_score(self, X: Any, y: NDArray[Any] | None = None) -> NDArray[np.float64]:
        X_arr = as_2d_f64(X, "RSHash")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.fit_score(X_arr, y), dtype=np.float64)
        if self.backend == "verify":
            return np.array(
                [
                    self.fit_score_partial(X_arr[i], None if y is None else y[i])
                    for i in range(X_arr.shape[0])
                ],
                dtype=np.float64,
            )
        assert self._cpp is not None
        return np.asarray(self._cpp.fit_score_batch(X_arr), dtype=np.float64)

    def __getstate__(self) -> dict[str, Any]:
        params = {
            "feature_mins": self.feature_mins,
            "feature_maxes": self.feature_maxes,
            "decay": self.decay,
            "num_components": self.num_components,
            "num_hash_fns": self.num_hash_fns,
            "hash_range": self.hash_range,
            "random_state": self.random_state,
        }
        if self.backend == "python":
            return {
                "format": _SNAPSHOT_FORMAT,
                "model": "RSHash",
                "backend": "python",
                "py_model": self._py,
                "params": params,
            }
        assert self._cpp is not None
        return {
            "format": _SNAPSHOT_FORMAT,
            "model": "RSHash",
            "backend": self.backend,
            "params": params,
            "snapshot": self._cpp.save_snapshot(),
            "py_model": self._py if self.backend == "verify" else None,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, dict)
            or state.get("format") != _SNAPSHOT_FORMAT
            or state.get("model") != "RSHash"
        ):
            raise ValueError("RSHash: invalid or corrupt pickle state.")
        backend = _validate_backend(state.get("backend", "cpp"))
        params = state.get("params", {})
        self.backend = backend
        self.feature_mins = np.ascontiguousarray(params.get("feature_mins", [0.0]), dtype=np.float64)
        self.feature_maxes = np.ascontiguousarray(params.get("feature_maxes", [1.0]), dtype=np.float64)
        self.decay = float(params.get("decay", 0.015))
        self.num_components = int(params.get("num_components", 100))
        self.num_hash_fns = int(params.get("num_hash_fns", 1))
        self.hash_range = int(params.get("hash_range", 10000))
        self.random_state = params.get("random_state", None)

        if backend == "python":
            self._cpp = None
            self._py = state["py_model"]
            return

        blob = _validate_snapshot_state(state, "RSHash")
        cpp = _pysad_cpp.CppRSHash(
            np.array([0.0], dtype=np.float64),
            np.array([1.0], dtype=np.float64),
            num_components=1,
            num_hash_fns=1,
            hash_range=1,
        )
        cpp.load_snapshot(blob)
        self._cpp = cpp
        self.decay = cpp.decay
        self.num_components = cpp.num_components
        self.num_hash_fns = cpp.num_hash_fns
        self.hash_range = cpp.hash_range
        self._py = state.get("py_model", None)


# =============================================================================
# 12. OnlineIsolationForest
# =============================================================================


class _OifRecordingRng:
    """Proxies numpy.random.RandomState to record exact draws for Tier-2 OIF replay."""

    def __init__(self, base_rng: np.random.RandomState) -> None:
        self._base = base_rng
        self._tape: _pysad_cpp.ReplayRng | None = None

    def start_tape(self) -> _pysad_cpp.ReplayRng:
        self._tape = _pysad_cpp.ReplayRng()
        return self._tape

    def stop_tape(self) -> _pysad_cpp.ReplayRng | None:
        tape = self._tape
        self._tape = None
        return tape

    def random_sample(self, size: Any = None) -> Any:
        out = self._base.random_sample(size=size)
        if self._tape is not None:
            if np.ndim(out) == 0:
                self._tape.push_uniform(float(out))
            else:
                self._tape.push_uniforms(np.asarray(out, dtype=np.float64).ravel().tolist())
        return out

    def choice(
        self, a: Any, size: Any = None, replace: bool = True, p: Any = None
    ) -> Any:
        out = self._base.choice(a, size=size, replace=replace, p=p)
        if self._tape is not None:
            if np.ndim(out) == 0:
                self._tape.push_int(int(out))
            else:
                for v in np.asarray(out).ravel():
                    self._tape.push_int(int(v))
        return out

    def uniform(self, low: Any = 0.0, high: Any = 1.0, size: Any = None) -> Any:
        out = self._base.uniform(low=low, high=high, size=size)
        if self._tape is not None:
            if np.ndim(out) == 0:
                self._tape.push_uniform_range(float(out))
            else:
                for v in np.asarray(out, dtype=np.float64).ravel():
                    self._tape.push_uniform_range(float(v))
        return out

    def get_state(self) -> Any:
        return self._base.get_state()

    def set_state(self, state: Any) -> None:
        self._base.set_state(state)

    def __getstate__(self) -> dict[str, Any]:
        return {"base": self._base}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._base = state["base"]
        self._tape = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


class OnlineIsolationForest(BaseModel):
    """C++-accelerated SlabPool Generational-Handle Online Isolation Forest (drop-in BaseModel)."""

    _is_cpp_accelerated: ClassVar[bool] = True

    def __init__(
        self,
        num_trees: int = 100,
        max_leaf_samples: int = 32,
        window_size: int = 2048,
        growth_criterion: str = "adaptive",
        subsample: float = 1.0,
        branching_factor: int = 2,
        split: str = "axisparallel",
        random_state: int | np.random.RandomState | None = None,
        *,
        backend: str = "cpp",
    ) -> None:
        self.backend = _validate_backend(backend)
        self.num_trees = _require_pos_int("num_trees", num_trees)
        self.max_leaf_samples = _require_pos_int("max_leaf_samples", max_leaf_samples)
        self.window_size = _require_pos_int("window_size", window_size)
        if growth_criterion not in ("adaptive", "fixed"):
            raise ValueError("growth_criterion must be 'adaptive' or 'fixed'.")
        self.growth_criterion = growth_criterion
        self.subsample = float(subsample)
        if not (math.isfinite(self.subsample) and 0.0 < self.subsample <= 1.0):
            raise ValueError("subsample must be in (0, 1].")
        if isinstance(branching_factor, bool) or not isinstance(branching_factor, numbers.Integral) or int(branching_factor) < 2:
            raise ValueError("branching_factor must be at least two.")
        self.branching_factor = int(branching_factor)
        if split != "axisparallel":
            raise ValueError("split must be 'axisparallel'.")
        self.split = split
        self.random_state = random_state

        self._cpp: _pysad_cpp.CppOnlineIsolationForest | None = None
        self._py: _PyOnlineIsolationForest | None = None
        self._rec_rng: _OifRecordingRng | None = None

        if self.backend in ("cpp", "verify"):
            seed = _seed_from_random_state(random_state)
            self._cpp = _pysad_cpp.CppOnlineIsolationForest(
                num_trees=self.num_trees,
                max_leaf_samples=self.max_leaf_samples,
                window_size=self.window_size,
                growth_criterion=self.growth_criterion,
                subsample=self.subsample,
                branching_factor=self.branching_factor,
                seed=seed,
            )

        if self.backend in ("python", "verify"):
            self._py = _PyOnlineIsolationForest(
                num_trees=self.num_trees,
                max_leaf_samples=self.max_leaf_samples,
                window_size=self.window_size,
                growth_criterion=self.growth_criterion,
                subsample=self.subsample,
                branching_factor=self.branching_factor,
                split=self.split,
                random_state=random_state,
            )
            if self.backend == "verify":
                self._rec_rng = _OifRecordingRng(self._py.rng_)
                self._py.rng_ = self._rec_rng  # type: ignore[assignment]

    def fit_partial(self, X: Any, y: int | None = None) -> OnlineIsolationForest:
        x = as_1d_f64(X, "OnlineIsolationForest")
        if self.backend == "python":
            assert self._py is not None
            self._py.fit_partial(x, y)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None and self._rec_rng is not None
            tape = self._rec_rng.start_tape()
            try:
                self._py.fit_partial(x, y)
            finally:
                self._rec_rng.stop_tape()
            self._cpp.fit_partial_with_replay(x, tape)
            tape.assert_exhausted()
            return self
        self._cpp.fit_partial(x)
        return self

    def score_partial(self, X: Any) -> float:
        x = as_1d_f64(X, "OnlineIsolationForest")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.score_partial(x))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_s = float(self._py.score_partial(x))
            cpp_s = float(self._cpp.score_partial(x))
            _assert_close_scalar("OnlineIsolationForest", cpp_s, py_s)
            return cpp_s
        return float(self._cpp.score_partial(x))

    def fit_score_partial(self, X: Any, y: int | None = None) -> float:
        x = as_1d_f64(X, "OnlineIsolationForest")
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.fit_score_partial(x, y))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None and self._rec_rng is not None
            tape = self._rec_rng.start_tape()
            try:
                py_s = float(self._py.fit_score_partial(x, y))
            finally:
                self._rec_rng.stop_tape()
            cpp_s = float(self._cpp.fit_score_partial_with_replay(x, tape))
            tape.assert_exhausted()
            _assert_close_scalar("OnlineIsolationForest", cpp_s, py_s)
            return cpp_s
        return float(self._cpp.fit_score_partial(x))

    def explain_partial(self, X: Any) -> NDArray[np.float64]:
        x = as_1d_f64(X, "OnlineIsolationForest")
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.explain_partial(x), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_exp = np.asarray(self._py.explain_partial(x), dtype=np.float64)
            cpp_exp = np.asarray(self._cpp.explain_partial(x), dtype=np.float64)
            _assert_close_array(
                "OnlineIsolationForest.explain",
                cpp_exp,
                py_exp,
                rtol=1e-7,
                atol=1e-9,
            )
            return cpp_exp
        return np.asarray(self._cpp.explain_partial(x), dtype=np.float64)

    def fit(self, X: Any, y: NDArray[Any] | None = None) -> OnlineIsolationForest:
        X_arr = as_2d_f64(X, "OnlineIsolationForest")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return self
        if self.backend == "python":
            assert self._py is not None
            self._py.fit(X_arr, y)
            return self
        if self.backend == "verify":
            for i in range(X_arr.shape[0]):
                self.fit_partial(X_arr[i], None if y is None else y[i])
            return self
        assert self._cpp is not None
        self._cpp.fit_batch(X_arr)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        X_arr = as_2d_f64(X, "OnlineIsolationForest")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.score(X_arr), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_scores = np.asarray(self._py.score(X_arr), dtype=np.float64)
            cpp_scores = np.asarray(self._cpp.score_batch(X_arr), dtype=np.float64)
            _assert_close_array("OnlineIsolationForest.score", cpp_scores, py_scores)
            return cpp_scores
        return np.asarray(self._cpp.score_batch(X_arr), dtype=np.float64)

    def fit_score(self, X: Any, y: NDArray[Any] | None = None) -> NDArray[np.float64]:
        X_arr = as_2d_f64(X, "OnlineIsolationForest")
        if y is not None and len(X_arr) != len(y):
            raise ValueError("X and y must have the same length.")
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.fit_score(X_arr, y), dtype=np.float64)
        if self.backend == "verify":
            return np.array(
                [
                    self.fit_score_partial(X_arr[i], None if y is None else y[i])
                    for i in range(X_arr.shape[0])
                ],
                dtype=np.float64,
            )
        assert self._cpp is not None
        return np.asarray(self._cpp.fit_score_batch(X_arr), dtype=np.float64)

    def __getstate__(self) -> dict[str, Any]:
        params = {
            "num_trees": self.num_trees,
            "max_leaf_samples": self.max_leaf_samples,
            "window_size": self.window_size,
            "growth_criterion": self.growth_criterion,
            "subsample": self.subsample,
            "branching_factor": self.branching_factor,
            "split": self.split,
            "random_state": self.random_state,
        }
        if self.backend == "python":
            return {
                "format": _SNAPSHOT_FORMAT,
                "model": "OnlineIsolationForest",
                "backend": "python",
                "py_model": self._py,
                "params": params,
            }
        assert self._cpp is not None
        return {
            "format": _SNAPSHOT_FORMAT,
            "model": "OnlineIsolationForest",
            "backend": self.backend,
            "params": params,
            "snapshot": self._cpp.save_snapshot(),
            "py_model": self._py if self.backend == "verify" else None,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, dict)
            or state.get("format") != _SNAPSHOT_FORMAT
            or state.get("model") != "OnlineIsolationForest"
        ):
            raise ValueError("OnlineIsolationForest: invalid or corrupt pickle state.")
        backend = _validate_backend(state.get("backend", "cpp"))
        params = state.get("params", {})
        self.backend = backend
        self.num_trees = int(params.get("num_trees", 100))
        self.max_leaf_samples = int(params.get("max_leaf_samples", 32))
        self.window_size = int(params.get("window_size", 2048))
        self.growth_criterion = str(params.get("growth_criterion", "adaptive"))
        self.subsample = float(params.get("subsample", 1.0))
        self.branching_factor = int(params.get("branching_factor", 2))
        self.split = str(params.get("split", "axisparallel"))
        self.random_state = params.get("random_state", None)
        self._rec_rng = None

        if backend == "python":
            self._cpp = None
            self._py = state["py_model"]
            return

        blob = _validate_snapshot_state(state, "OnlineIsolationForest")
        cpp = _pysad_cpp.CppOnlineIsolationForest(num_trees=1, max_leaf_samples=1, window_size=1)
        cpp.load_snapshot(blob)
        self._cpp = cpp
        self.num_trees = cpp.num_trees
        self.max_leaf_samples = cpp.max_leaf_samples
        self.window_size = cpp.window_size
        self.growth_criterion = (
            "fixed"
            if cpp.growth_criterion == _pysad_cpp.GrowthCriterion.Fixed
            else "adaptive"
        )
        self.subsample = cpp.subsample
        self.branching_factor = cpp.branching_factor
        self._py = state.get("py_model", None)
        if self.backend == "verify" and self._py is not None:
            if isinstance(self._py.rng_, _OifRecordingRng):
                self._rec_rng = self._py.rng_
            else:
                self._rec_rng = _OifRecordingRng(self._py.rng_)
                self._py.rng_ = self._rec_rng  # type: ignore[assignment]


class DAMP(BaseModel):
    """Drop-in C++20 accelerated ``DAMP`` (Discord Aware Matrix Profile)."""

    _input_kind: ClassVar[str] = "univariate"
    _is_cpp_accelerated: ClassVar[bool] = True

    def __init__(
        self,
        window_length: int,
        history_size: int = 10000,
        probationary_period: int | None = None,
        *,
        backend: str = "cpp",
    ) -> None:
        _validate_backend(backend)
        if isinstance(window_length, bool) or not isinstance(window_length, numbers.Integral):
            raise TypeError("window_length must be an integer.")
        if isinstance(history_size, bool) or not isinstance(history_size, numbers.Integral):
            raise TypeError("history_size must be an integer.")
        if probationary_period is not None and (
            isinstance(probationary_period, bool)
            or not isinstance(probationary_period, numbers.Integral)
        ):
            raise TypeError("probationary_period must be an integer or None.")
        self.window_length = int(window_length)
        self.history_size = int(history_size)
        self.probationary_period = (
            4 * self.window_length if probationary_period is None else int(probationary_period)
        )
        self.backend = backend
        self._cpp = (
            None
            if backend == "python"
            else _pysad_cpp.CppDAMP(
                self.window_length, self.history_size, self.probationary_period
            )
        )
        self._py = (
            _PyDAMP(self.window_length, self.history_size, self.probationary_period)
            if backend in ("python", "verify")
            else None
        )

    def fit_partial(self, X: Any, y: Any = None) -> DAMP:
        if self.backend == "python":
            assert self._py is not None
            self._py.fit_partial(X, y)
            return self
        val = as_univariate_scalar(X, "DAMP")
        assert self._cpp is not None
        self._cpp.fit_partial(val)
        if self.backend == "verify":
            assert self._py is not None
            self._py.fit_partial(val, y)
        return self

    def score_partial(self, X: Any) -> float:
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.score_partial(X))
        val = as_univariate_scalar(X, "DAMP")
        assert self._cpp is not None
        s_cpp = float(self._cpp.score_partial(val))
        if self.backend == "verify":
            assert self._py is not None
            s_py = float(self._py.score_partial(val))
            _assert_close_scalar("DAMP.score_partial", s_cpp, s_py, atol=1e-9, rtol=1e-8)
        return s_cpp

    def fit_score_partial(self, X: Any, y: Any = None) -> float:
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.fit_score_partial(X, y))
        val = as_univariate_scalar(X, "DAMP")
        assert self._cpp is not None
        s_cpp = float(self._cpp.fit_score_partial(val))
        if self.backend == "verify":
            assert self._py is not None
            s_py = float(self._py.fit_score_partial(val, y))
            _assert_close_scalar("DAMP.fit_score_partial", s_cpp, s_py, atol=1e-9, rtol=1e-8)
        return s_cpp

    def fit(self, X: Any, y: Any = None) -> DAMP:
        if self.backend == "python":
            assert self._py is not None
            self._py.fit(X, y)
            return self
        arr = as_univariate_batch_f64(X, "DAMP")
        if y is not None and len(y) != len(arr):
            raise ValueError("X and y must have the same length.")
        if self.backend == "verify":
            for i in range(len(arr)):
                self.fit_partial(arr[i])
            return self
        assert self._cpp is not None
        self._cpp.fit_batch(arr)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.score(X), dtype=np.float64)
        arr = as_univariate_batch_f64(X, "DAMP")
        if self.backend == "verify":
            return np.array([self.score_partial(arr[i]) for i in range(len(arr))], dtype=np.float64)
        assert self._cpp is not None
        return np.asarray(self._cpp.score_batch(arr), dtype=np.float64)

    def fit_score(self, X: Any, y: Any = None) -> NDArray[np.float64]:
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.fit_score(X, y), dtype=np.float64)
        arr = as_univariate_batch_f64(X, "DAMP")
        if y is not None and len(y) != len(arr):
            raise ValueError("X and y must have the same length.")
        if self.backend == "verify":
            return np.array(
                [self.fit_score_partial(arr[i]) for i in range(len(arr))], dtype=np.float64
            )
        assert self._cpp is not None
        return np.asarray(self._cpp.fit_score_batch(arr), dtype=np.float64)

    def save_snapshot(self) -> bytes:
        assert self._cpp is not None
        return bytes(self._cpp.save_snapshot())

    def __getstate__(self) -> dict[str, Any]:
        return {
            "format_version": _SNAPSHOT_FORMAT,
            "model_type": "DAMP",
            "backend": self.backend,
            "params": {
                "window_length": self.window_length,
                "history_size": self.history_size,
                "probationary_period": self.probationary_period,
            },
            "snapshot": None if self._cpp is None else bytes(self._cpp.save_snapshot()),
            "py_model": self._py,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or state.get("model_type") != "DAMP":
            raise ValueError("Invalid DAMP pickle state.")
        params = state["params"]
        self.window_length = int(params["window_length"])
        self.history_size = int(params["history_size"])
        self.probationary_period = int(params["probationary_period"])
        self.backend = state["backend"]
        self._py = state.get("py_model")
        if self.backend == "python":
            self._cpp = None
            return
        blob = state.get("snapshot")
        if not isinstance(blob, (bytes, bytearray)):
            raise ValueError("Missing binary snapshot for C++ DAMP.")
        cpp = _pysad_cpp.CppDAMP(self.window_length, self.history_size, self.probationary_period)
        cpp.load_snapshot(bytes(blob))
        self._cpp = cpp


class _SandRecordingRng:
    """Intercepts ``SAND`` k-Shape ``randint`` draws for Tier-2 ReplayRng parity."""

    def __init__(self, inner: np.random.RandomState) -> None:
        self._inner = inner
        self.recorded_ints: list[int] = []

    def randint(self, low: int, high: int | None = None, size: Any = None, dtype: Any = int) -> Any:
        res = self._inner.randint(low, high=high, size=size, dtype=dtype)
        arr = np.asarray(res, dtype=np.int64).ravel()
        self.recorded_ints.extend(int(v) for v in arr)
        return res

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class SAND(BaseModel):
    """Drop-in C++20 accelerated ``SAND`` (FFT SBD + k-Shape clustering)."""

    _input_kind: ClassVar[str] = "univariate"
    _is_cpp_accelerated: ClassVar[bool] = True

    def __init__(
        self,
        subsequence_length: int,
        centroid_length: int | None = None,
        num_clusters: int = 6,
        batch_size: int = 5000,
        alpha: float = 0.5,
        min_weight: float | None = None,
        random_state: int | np.random.RandomState | None = None,
        *,
        backend: str = "cpp",
    ) -> None:
        _validate_backend(backend)
        self.subsequence_length = int(subsequence_length)
        self.centroid_length = (
            4 * self.subsequence_length if centroid_length is None else int(centroid_length)
        )
        self.num_clusters = int(num_clusters)
        self.batch_size = int(batch_size)
        self.alpha = float(alpha)
        self.min_weight = None if min_weight is None else float(min_weight)
        self.random_state = random_state
        self.backend = backend
        seed = _seed_from_random_state(random_state)
        self._cpp = (
            None
            if backend == "python"
            else _pysad_cpp.CppSAND(
                self.subsequence_length,
                self.centroid_length,
                self.num_clusters,
                self.batch_size,
                self.alpha,
                self.min_weight,
                seed,
            )
        )
        self._py = (
            _PySAND(
                self.subsequence_length,
                self.centroid_length,
                self.num_clusters,
                self.batch_size,
                self.alpha,
                self.min_weight,
                random_state=random_state,
            )
            if backend in ("python", "verify")
            else None
        )
        self._rec_rng: _SandRecordingRng | None = None
        if backend == "verify" and self._py is not None:
            inner = self._py._rng if self._py._rng is not None else np.random.RandomState(seed)
            self._rec_rng = _SandRecordingRng(inner)
            self._py._rng = self._rec_rng  # type: ignore[assignment]

    def fit_partial(self, X: Any, y: Any = None) -> SAND:
        if self.backend == "python":
            assert self._py is not None
            self._py.fit_partial(X, y)
            return self
        val = as_univariate_scalar(X, "SAND")
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None and self._rec_rng is not None
            self._rec_rng.recorded_ints.clear()
            self._py.fit_partial(val, y)
            tape = _pysad_cpp.ReplayRng(_pysad_cpp.ReplayRng.Mode.TypedQueues)
            for v in self._rec_rng.recorded_ints:
                tape.push_int(v)
            self._cpp.fit_partial_with_replay(val, tape)
            tape.assert_exhausted()
            return self
        self._cpp.fit_partial(val)
        return self

    def score_partial(self, X: Any) -> float:
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.score_partial(X))
        val = as_univariate_scalar(X, "SAND")
        assert self._cpp is not None
        s_cpp = float(self._cpp.score_partial(val))
        if self.backend == "verify":
            assert self._py is not None
            s_py = float(self._py.score_partial(val))
            _assert_close_scalar("SAND.score_partial", s_cpp, s_py, atol=1e-6, rtol=1e-5)
        return s_cpp

    def fit_score_partial(self, X: Any, y: Any = None) -> float:
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.fit_score_partial(X, y))
        if self.backend == "verify":
            s = self.score_partial(X)
            self.fit_partial(X, y)
            return s
        val = as_univariate_scalar(X, "SAND")
        assert self._cpp is not None
        return float(self._cpp.fit_score_partial(val))

    def fit(self, X: Any, y: Any = None) -> SAND:
        if self.backend == "python":
            assert self._py is not None
            self._py.fit(X, y)
            return self
        arr = as_univariate_batch_f64(X, "SAND")
        if y is not None and len(y) != len(arr):
            raise ValueError("X and y must have the same length.")
        if self.backend == "verify":
            for i in range(len(arr)):
                self.fit_partial(arr[i])
            return self
        assert self._cpp is not None
        self._cpp.fit_batch(arr)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.score(X), dtype=np.float64)
        arr = as_univariate_batch_f64(X, "SAND")
        if self.backend == "verify":
            return np.array([self.score_partial(arr[i]) for i in range(len(arr))], dtype=np.float64)
        assert self._cpp is not None
        return np.asarray(self._cpp.score_batch(arr), dtype=np.float64)

    def fit_score(self, X: Any, y: Any = None) -> NDArray[np.float64]:
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.fit_score(X, y), dtype=np.float64)
        arr = as_univariate_batch_f64(X, "SAND")
        if y is not None and len(y) != len(arr):
            raise ValueError("X and y must have the same length.")
        if self.backend == "verify":
            return np.array(
                [self.fit_score_partial(arr[i]) for i in range(len(arr))], dtype=np.float64
            )
        assert self._cpp is not None
        return np.asarray(self._cpp.fit_score_batch(arr), dtype=np.float64)

    def save_snapshot(self) -> bytes:
        assert self._cpp is not None
        return bytes(self._cpp.save_snapshot())

    def __getstate__(self) -> dict[str, Any]:
        return {
            "format_version": _SNAPSHOT_FORMAT,
            "model_type": "SAND",
            "backend": self.backend,
            "params": {
                "subsequence_length": self.subsequence_length,
                "centroid_length": self.centroid_length,
                "num_clusters": self.num_clusters,
                "batch_size": self.batch_size,
                "alpha": self.alpha,
                "min_weight": self.min_weight,
                "random_state": self.random_state,
            },
            "snapshot": None if self._cpp is None else bytes(self._cpp.save_snapshot()),
            "py_model": self._py,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or state.get("model_type") != "SAND":
            raise ValueError("Invalid SAND pickle state.")
        p = state["params"]
        self.subsequence_length = int(p["subsequence_length"])
        self.centroid_length = int(p["centroid_length"])
        self.num_clusters = int(p["num_clusters"])
        self.batch_size = int(p["batch_size"])
        self.alpha = float(p["alpha"])
        self.min_weight = p["min_weight"]
        self.random_state = p["random_state"]
        self.backend = state["backend"]
        self._py = state.get("py_model")
        self._rec_rng = None
        if self.backend == "python":
            self._cpp = None
            return
        blob = state.get("snapshot")
        if not isinstance(blob, (bytes, bytearray)):
            raise ValueError("Missing binary snapshot for C++ SAND.")
        cpp = _pysad_cpp.CppSAND(
            self.subsequence_length,
            self.centroid_length,
            self.num_clusters,
            self.batch_size,
            self.alpha,
            self.min_weight,
            0,
        )
        cpp.load_snapshot(bytes(blob))
        self._cpp = cpp


class EXPoSE(BaseModel):
    """Drop-in C++20 accelerated ``EXPoSE`` (RFF kernel mean embedding)."""

    _input_kind: ClassVar[str] = "multivariate"
    _is_cpp_accelerated: ClassVar[bool] = True

    def __init__(
        self,
        num_random_features: int = 2000,
        gamma: float = 1.0,
        decay: float | None = None,
        random_state: int | np.random.RandomState | None = None,
        *,
        backend: str = "cpp",
    ) -> None:
        _validate_backend(backend)
        self.num_random_features = int(num_random_features)
        self.gamma = float(gamma)
        self.decay = None if decay is None else float(decay)
        self.random_state = random_state
        self.backend = backend
        self._synced_replay = False
        seed = _seed_from_random_state(random_state)
        self._cpp = (
            None
            if backend == "python"
            else _pysad_cpp.CppEXPoSE(
                self.num_random_features, self.gamma, self.decay, seed
            )
        )
        self._py = (
            _PyEXPoSE(
                self.num_random_features,
                self.gamma,
                self.decay,
                random_state=random_state,
            )
            if backend in ("python", "verify")
            else None
        )

    def _sync_replay_if_needed(self) -> None:
        if self.backend == "verify" and not self._synced_replay:
            assert self._py is not None and self._cpp is not None
            if not self._py.to_init:
                freq = np.ascontiguousarray(self._py.frequencies_, dtype=np.float64)
                self._cpp.set_frequencies_for_replay(freq)
                self._synced_replay = True

    def fit_partial(self, X: Any, y: Any = None) -> EXPoSE:
        if self.backend == "python":
            assert self._py is not None
            self._py.fit_partial(X, y)
            return self
        vec = as_1d_f64(X, "EXPoSE")
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            was_uninit = self._py.to_init
            self._py.fit_partial(vec, y)
            if was_uninit:
                self._sync_replay_if_needed()
            self._cpp.fit_partial(vec)
            return self
        self._cpp.fit_partial(vec)
        return self

    def score_partial(self, X: Any) -> float:
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.score_partial(X))
        vec = as_1d_f64(X, "EXPoSE")
        assert self._cpp is not None
        s_cpp = float(self._cpp.score_partial(vec))
        if self.backend == "verify":
            assert self._py is not None
            s_py = float(self._py.score_partial(vec))
            _assert_close_scalar("EXPoSE.score_partial", s_cpp, s_py, atol=1e-10, rtol=1e-9)
        return s_cpp

    def fit_score_partial(self, X: Any, y: Any = None) -> float:
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.fit_score_partial(X, y))
        if self.backend == "verify":
            s = self.score_partial(X)
            self.fit_partial(X, y)
            return s
        vec = as_1d_f64(X, "EXPoSE")
        assert self._cpp is not None
        return float(self._cpp.fit_score_partial(vec))

    def fit(self, X: Any, y: Any = None) -> EXPoSE:
        if self.backend == "python":
            assert self._py is not None
            self._py.fit(X, y)
            return self
        arr = as_2d_f64(X, "EXPoSE")
        if y is not None and len(y) != len(arr):
            raise ValueError("X and y must have the same length.")
        if self.backend == "verify":
            for i in range(len(arr)):
                self.fit_partial(arr[i])
            return self
        assert self._cpp is not None
        self._cpp.fit_batch(arr)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.score(X), dtype=np.float64)
        arr = as_2d_f64(X, "EXPoSE")
        if self.backend == "verify":
            return np.array([self.score_partial(arr[i]) for i in range(len(arr))], dtype=np.float64)
        assert self._cpp is not None
        return np.asarray(self._cpp.score_batch(arr), dtype=np.float64)

    def fit_score(self, X: Any, y: Any = None) -> NDArray[np.float64]:
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.fit_score(X, y), dtype=np.float64)
        arr = as_2d_f64(X, "EXPoSE")
        if y is not None and len(y) != len(arr):
            raise ValueError("X and y must have the same length.")
        if self.backend == "verify":
            return np.array(
                [self.fit_score_partial(arr[i]) for i in range(len(arr))], dtype=np.float64
            )
        assert self._cpp is not None
        return np.asarray(self._cpp.fit_score_batch(arr), dtype=np.float64)

    def save_snapshot(self) -> bytes:
        assert self._cpp is not None
        return bytes(self._cpp.save_snapshot())

    def __getstate__(self) -> dict[str, Any]:
        return {
            "format_version": _SNAPSHOT_FORMAT,
            "model_type": "EXPoSE",
            "backend": self.backend,
            "params": {
                "num_random_features": self.num_random_features,
                "gamma": self.gamma,
                "decay": self.decay,
                "random_state": self.random_state,
            },
            "snapshot": None if self._cpp is None else bytes(self._cpp.save_snapshot()),
            "py_model": self._py,
            "synced_replay": self._synced_replay,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or state.get("model_type") != "EXPoSE":
            raise ValueError("Invalid EXPoSE pickle state.")
        p = state["params"]
        self.num_random_features = int(p["num_random_features"])
        self.gamma = float(p["gamma"])
        self.decay = p["decay"]
        self.random_state = p["random_state"]
        self.backend = state["backend"]
        self._py = state.get("py_model")
        self._synced_replay = bool(state.get("synced_replay", False))
        if self.backend == "python":
            self._cpp = None
            return
        blob = state.get("snapshot")
        if not isinstance(blob, (bytes, bytearray)):
            raise ValueError("Missing binary snapshot for C++ EXPoSE.")
        cpp = _pysad_cpp.CppEXPoSE(self.num_random_features, self.gamma, self.decay, 0)
        cpp.load_snapshot(bytes(blob))
        self._cpp = cpp


# Wire FusedStreamPipeline onto all 15 C++ drop-in BaseModel classes so
# `DrainLogParser() | Detector() | ConformalProbabilityCalibrator()` auto-fuses
# even without calling `patch_pysad()`.
def _cpp_model_or(self: BaseModel, other: Any) -> Any:
    if isinstance(other, BasePostprocessor):
        p_steps = other.steps if isinstance(other, _PostprocessorChain) else (other,)
        return FusedStreamPipeline(self, postprocessors=p_steps)
    return NotImplemented


def _cpp_model_ror(self: BaseModel, other: Any) -> Any:
    if isinstance(other, BaseTransformer):
        t_steps = other.steps if isinstance(other, _TransformerChain) else (other,)
        return FusedStreamPipeline(self, preprocessors=t_steps)
    return NotImplemented


for _cpp_model_cls in (
    LODA,
    HalfSpaceTrees,
    RobustRandomCutForest,
    ExactStorm,
    PEWMA,
    MedianAbsoluteDeviation,
    StreamKMPlusPlus,
    KNNCAD,
    StandardAbsoluteDeviation,
    xStream,
    RSHash,
    OnlineIsolationForest,
    DAMP,
    SAND,
    EXPoSE,
):
    _cpp_model_cls.__or__ = _cpp_model_or  # type: ignore[method-assign]
    _cpp_model_cls.__ror__ = _cpp_model_ror  # type: ignore[method-assign]


__all__ = [
    "LODA",
    "HalfSpaceTrees",
    "RobustRandomCutForest",
    "ExactStorm",
    "PEWMA",
    "MedianAbsoluteDeviation",
    "StreamKMPlusPlus",
    "KNNCAD",
    "StandardAbsoluteDeviation",
    "xStream",
    "RSHash",
    "OnlineIsolationForest",
    "DAMP",
    "SAND",
    "EXPoSE",
]
