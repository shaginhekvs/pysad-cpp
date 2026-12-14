"""Transparent drop-in C++-accelerated PySAD streaming transforms and calibrators.

Every class inherits directly from the corresponding upstream ``pysad.core`` base
class (``BasePostprocessor`` or ``BaseTransformer``) and matches the exact
``pysad==0.9.0`` constructor signature, defaults, validation, and pickle protocol.
"""

from __future__ import annotations

import math
import numbers
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray
from pysad.core.base_model import BaseModel
from pysad.core.base_postprocessor import BasePostprocessor
from pysad.core.base_transformer import BaseTransformer
from pysad.transform.preprocessing.drain import DrainLogParser as _PyDrainLogParser
from pysad.transform.preprocessing.one_shot_stl import OneShotSTL as _PyOneShotSTL
from pysad.transform.probability_calibration.conformal_prediction import (
    ConformalProbabilityCalibrator as _PyConformalProbabilityCalibrator,
)

from . import _pysad_cpp
from ._arrow import extract_arrow_c_array
from .models import (
    _SNAPSHOT_FORMAT,
    _assert_close_array,
    _assert_close_scalar,
    _require_pos_int,
    _validate_backend,
    _validate_snapshot_state,
)
from .pipeline import FusedStreamPipeline


# =============================================================================
# 1. ConformalProbabilityCalibrator
# =============================================================================


def _validate_conformal_score(score: Any) -> float:
    """Convert a scalar score to float, matching upstream TypeError semantics (NaN allowed)."""
    if isinstance(score, bool):
        return float(score)
    try:
        return float(score)
    except (TypeError, ValueError):
        raise TypeError(
            f"score must be convertible to float, got {type(score).__name__}: {score!r}"
        ) from None


def _as_1d_scores_allow_nan(scores: Any) -> NDArray[np.float64]:
    """Converts a 1D batch of scores (including Arrow or NaNs) to C-contiguous float64."""
    if type(scores) is np.ndarray and scores.dtype == np.float64 and scores.ndim == 1 and scores.flags.c_contiguous:
        return scores
    arrow_arr = extract_arrow_c_array(scores, "ConformalProbabilityCalibrator")
    raw = arrow_arr if arrow_arr is not None else scores
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        raise TypeError(
            f"scores must be convertible to float64, got {type(scores).__name__}."
        ) from None
    if arr.ndim != 1:
        raise ValueError(
            f"ConformalProbabilityCalibrator expected 1D score array, got shape {arr.shape}."
        )
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr, dtype=np.float64)
    return arr


class ConformalProbabilityCalibrator(BasePostprocessor):
    """C++-accelerated Conformal Probability Calibrator (drop-in BasePostprocessor)."""

    _output_kind: ClassVar[Literal["score", "probability", "decision"]] = "probability"
    _is_cpp_accelerated: ClassVar[bool] = True

    def __init__(
        self,
        window_size: int = 300,
        *,
        backend: str = "cpp",
    ) -> None:
        self.backend = _validate_backend(backend)
        self.window_size = _require_pos_int("window_size", window_size)

        self._cpp: _pysad_cpp.CppConformalProbabilityCalibrator | None = None
        self._py: _PyConformalProbabilityCalibrator | None = None

        if self.backend in ("cpp", "verify"):
            self._cpp = _pysad_cpp.CppConformalProbabilityCalibrator(
                window_size=self.window_size,
            )

        if self.backend in ("python", "verify"):
            self._py = _PyConformalProbabilityCalibrator(window_size=self.window_size)

    def reset(self) -> ConformalProbabilityCalibrator:
        if self._cpp is not None:
            self._cpp.reset()
        if self._py is not None:
            self._py = _PyConformalProbabilityCalibrator(window_size=self.window_size)
        return self

    def fit_partial(self, score: float) -> ConformalProbabilityCalibrator:
        s = _validate_conformal_score(score)
        if self.backend == "python":
            assert self._py is not None
            self._py.fit_partial(s)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._py.fit_partial(s)
            self._cpp.fit_partial(s)
            return self
        self._cpp.fit_partial(s)
        return self

    def transform_partial(self, score: float) -> float:
        s = _validate_conformal_score(score)
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.transform_partial(s))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_val = float(self._py.transform_partial(s))
            cpp_val = float(self._cpp.transform_partial(s))
            _assert_close_scalar("ConformalProbabilityCalibrator", cpp_val, py_val)
            return cpp_val
        return float(self._cpp.transform_partial(s))

    def fit_transform_partial(self, score: float) -> float:
        s = _validate_conformal_score(score)
        if self.backend == "python":
            assert self._py is not None
            return float(self._py.fit_transform_partial(s))
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_val = float(self._py.fit_transform_partial(s))
            cpp_val = float(self._cpp.fit_transform_partial(s))
            _assert_close_scalar("ConformalProbabilityCalibrator", cpp_val, py_val)
            return cpp_val
        return float(self._cpp.fit_transform_partial(s))

    def fit(self, scores: Any) -> ConformalProbabilityCalibrator:
        arr = _as_1d_scores_allow_nan(scores)
        if arr.shape[0] == 0:
            return self
        if self.backend == "python":
            assert self._py is not None
            self._py.fit(arr)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._py.fit(arr)
            self._cpp.fit_batch(arr)
            return self
        self._cpp.fit_batch(arr)
        return self

    def transform(self, scores: Any) -> NDArray[np.float64]:
        arr = _as_1d_scores_allow_nan(scores)
        if arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.transform(arr), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_out = np.asarray(self._py.transform(arr), dtype=np.float64)
            cpp_out = np.asarray(self._cpp.transform_batch(arr), dtype=np.float64)
            _assert_close_array("ConformalProbabilityCalibrator.transform", cpp_out, py_out)
            return cpp_out
        return np.asarray(self._cpp.transform_batch(arr), dtype=np.float64)

    def fit_transform(self, scores: Any) -> NDArray[np.float64]:
        arr = _as_1d_scores_allow_nan(scores)
        if arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.fit_transform(arr), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_out = np.asarray(self._py.fit_transform(arr), dtype=np.float64)
            cpp_out = np.asarray(self._cpp.fit_transform_batch(arr), dtype=np.float64)
            _assert_close_array("ConformalProbabilityCalibrator.fit_transform", cpp_out, py_out)
            return cpp_out
        return np.asarray(self._cpp.fit_transform_batch(arr), dtype=np.float64)

    def __getstate__(self) -> dict[str, Any]:
        params = {"window_size": self.window_size}
        if self.backend == "python":
            return {
                "format": _SNAPSHOT_FORMAT,
                "model": "ConformalProbabilityCalibrator",
                "backend": "python",
                "py_model": self._py,
                "params": params,
            }
        assert self._cpp is not None
        return {
            "format": _SNAPSHOT_FORMAT,
            "model": "ConformalProbabilityCalibrator",
            "backend": self.backend,
            "params": params,
            "snapshot": self._cpp.save_snapshot(),
            "py_model": self._py if self.backend == "verify" else None,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, dict)
            or state.get("format") != _SNAPSHOT_FORMAT
            or state.get("model") != "ConformalProbabilityCalibrator"
        ):
            raise ValueError("ConformalProbabilityCalibrator: invalid or corrupt pickle state.")
        backend = _validate_backend(state.get("backend", "cpp"))
        params = state.get("params", {})
        self.backend = backend
        self.window_size = int(params.get("window_size", 300))

        if backend == "python":
            self._cpp = None
            self._py = state["py_model"]
            return

        blob = _validate_snapshot_state(state, "ConformalProbabilityCalibrator")
        cpp = _pysad_cpp.CppConformalProbabilityCalibrator(window_size=1)
        cpp.load_snapshot(blob)
        self._cpp = cpp
        self.window_size = cpp.window_size
        self._py = state.get("py_model", None)


# =============================================================================
# 2. DrainLogParser
# =============================================================================


class DrainLogParser(BaseTransformer):
    """C++-accelerated Linear-Time DoS-Hardened Drain Log Parser (drop-in BaseTransformer)."""

    _is_cpp_accelerated: ClassVar[bool] = True

    def __init__(
        self,
        depth: int = 4,
        st: float = 0.4,
        max_child: int = 100,
        *,
        max_clusters: int = 100000,
        max_tokens: int = 4096,
        max_token_len: int = 1024,
        backend: str = "cpp",
    ) -> None:
        super().__init__(1)
        self.backend = _validate_backend(backend)

        if isinstance(depth, bool) or not isinstance(depth, numbers.Integral):
            raise TypeError(f"depth must be an int, got {depth!r}.")
        if int(depth) < 2:
            raise ValueError(f"depth must be at least 2, got {depth}.")
        if isinstance(st, bool) or not isinstance(st, numbers.Real):
            raise TypeError(f"st must be a real number, got {st!r}.")
        st_f = float(st)
        if not (math.isfinite(st_f) and 0.0 <= st_f <= 1.0):
            raise ValueError(f"st must be between 0 and 1, got {st}.")
        if isinstance(max_child, bool) or not isinstance(max_child, numbers.Integral):
            raise TypeError(f"max_child must be an int, got {max_child!r}.")
        if int(max_child) < 1:
            raise ValueError(f"max_child must be at least 1, got {max_child}.")

        self.depth = int(depth)
        self.st = st_f
        self.max_child = int(max_child)
        self.max_clusters = _require_pos_int("max_clusters", max_clusters)
        self.max_tokens = _require_pos_int("max_tokens", max_tokens)
        self.max_token_len = _require_pos_int("max_token_len", max_token_len)

        self._cpp: _pysad_cpp.CppDrainLogParser | None = None
        self._py: _PyDrainLogParser | None = None

        if self.backend in ("cpp", "verify"):
            self._cpp = _pysad_cpp.CppDrainLogParser(
                depth=self.depth,
                st=self.st,
                max_child=self.max_child,
                max_clusters=self.max_clusters,
                max_tokens=self.max_tokens,
                max_token_len=self.max_token_len,
            )

        if self.backend in ("python", "verify"):
            self._py = _PyDrainLogParser(
                depth=self.depth,
                st=self.st,
                max_child=self.max_child,
            )

    def __or__(self, other: Any) -> Any:
        if isinstance(other, BaseModel):
            return FusedStreamPipeline(other, preprocessors=(self,))
        return super().__or__(other)

    @staticmethod
    def _line(X: Any) -> str:
        if isinstance(X, str):
            return X
        arr = np.asarray(X, dtype=object)
        if arr.ndim == 0:
            value = arr.item()
        elif arr.ndim == 1 and arr.size == 1:
            value = arr[0]
        else:
            raise ValueError(
                f"DrainLogParser expected a single log line, got an input of shape {np.shape(X)}."
            )
        if not isinstance(value, str):
            raise TypeError(
                f"DrainLogParser expected a log line string, got {type(value).__name__}."
            )
        return value

    @classmethod
    def _lines_list(cls, X: Any) -> list[str]:
        if isinstance(X, str):
            return [X]
        if isinstance(X, list) and all(isinstance(s, str) for s in X):
            return X
        return [cls._line(element) for element in np.asarray(X, dtype=object).ravel()]

    @property
    def cluster_count(self) -> int:
        if self._cpp is not None:
            return int(self._cpp.cluster_count)
        assert self._py is not None
        return int(self._py._next_id - 1)

    def template_for_event(self, event_id: int) -> list[str] | None:
        if self._cpp is not None:
            return self._cpp.template_for_event(int(event_id))
        return None

    def reset(self) -> DrainLogParser:
        if self._cpp is not None:
            self._cpp.reset()
        if self._py is not None:
            self._py = _PyDrainLogParser(
                depth=self.depth,
                st=self.st,
                max_child=self.max_child,
            )
        return self

    def fit_partial(self, X: Any) -> DrainLogParser:
        line = self._line(X)
        if self.backend == "python":
            assert self._py is not None
            self._py.fit_partial(line)
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._py.fit_partial(line)
            self._cpp.fit_partial(line)
            return self
        self._cpp.fit_partial(line)
        return self

    def transform_partial(self, X: Any) -> NDArray[np.float64]:
        line = self._line(X)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.transform_partial(line), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_out = np.asarray(self._py.transform_partial(line), dtype=np.float64)
            cpp_val = float(self._cpp.transform_partial(line))
            cpp_out = np.array([cpp_val], dtype=np.float64)
            _assert_close_array("DrainLogParser.transform_partial", cpp_out, py_out)
            return cpp_out
        return np.array([float(self._cpp.transform_partial(line))], dtype=np.float64)

    def fit_transform_partial(self, X: Any) -> NDArray[np.float64]:
        line = self._line(X)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.fit_transform_partial(line), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_out = np.asarray(self._py.fit_transform_partial(line), dtype=np.float64)
            cpp_val = float(self._cpp.fit_transform_partial(line))
            cpp_out = np.array([cpp_val], dtype=np.float64)
            _assert_close_array("DrainLogParser.fit_transform_partial", cpp_out, py_out)
            return cpp_out
        return np.array([float(self._cpp.fit_transform_partial(line))], dtype=np.float64)

    def fit(self, X: Any) -> DrainLogParser:
        lines = self._lines_list(X)
        if not lines:
            return self
        if self.backend == "python":
            assert self._py is not None
            self._py.fit(np.array(lines, dtype=object))
            return self
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            self._py.fit(np.array(lines, dtype=object))
            self._cpp.fit_batch(lines)
            return self
        self._cpp.fit_batch(lines)
        return self

    def transform(self, X: Any) -> NDArray[np.float64]:
        lines = self._lines_list(X)
        if not lines:
            return np.empty((0, 1), dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.transform(np.array(lines, dtype=object)), dtype=np.float64)
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_out = np.asarray(
                self._py.transform(np.array(lines, dtype=object)), dtype=np.float64
            )
            cpp_out = np.asarray(self._cpp.transform_batch(lines), dtype=np.float64).reshape(-1, 1)
            _assert_close_array("DrainLogParser.transform", cpp_out, py_out)
            return cpp_out
        return np.asarray(self._cpp.transform_batch(lines), dtype=np.float64).reshape(-1, 1)

    def fit_transform(self, X: Any) -> NDArray[np.float64]:
        lines = self._lines_list(X)
        if not lines:
            return np.empty((0, 1), dtype=np.float64)
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(
                self._py.fit_transform(np.array(lines, dtype=object)), dtype=np.float64
            )
        assert self._cpp is not None
        if self.backend == "verify":
            assert self._py is not None
            py_out = np.asarray(
                self._py.fit_transform(np.array(lines, dtype=object)), dtype=np.float64
            )
            cpp_out = np.asarray(
                self._cpp.fit_transform_batch(lines), dtype=np.float64
            ).reshape(-1, 1)
            _assert_close_array("DrainLogParser.fit_transform", cpp_out, py_out)
            return cpp_out
        return np.asarray(self._cpp.fit_transform_batch(lines), dtype=np.float64).reshape(-1, 1)

    def __getstate__(self) -> dict[str, Any]:
        params = {
            "depth": self.depth,
            "st": self.st,
            "max_child": self.max_child,
            "max_clusters": self.max_clusters,
            "max_tokens": self.max_tokens,
            "max_token_len": self.max_token_len,
        }
        if self.backend == "python":
            return {
                "format": _SNAPSHOT_FORMAT,
                "model": "DrainLogParser",
                "backend": "python",
                "py_model": self._py,
                "params": params,
            }
        assert self._cpp is not None
        return {
            "format": _SNAPSHOT_FORMAT,
            "model": "DrainLogParser",
            "backend": self.backend,
            "params": params,
            "snapshot": self._cpp.save_snapshot(),
            "py_model": self._py if self.backend == "verify" else None,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, dict)
            or state.get("format") != _SNAPSHOT_FORMAT
            or state.get("model") != "DrainLogParser"
        ):
            raise ValueError("DrainLogParser: invalid or corrupt pickle state.")
        backend = _validate_backend(state.get("backend", "cpp"))
        params = state.get("params", {})
        self.output_dims = 1
        self.backend = backend
        self.depth = int(params.get("depth", 4))
        self.st = float(params.get("st", 0.4))
        self.max_child = int(params.get("max_child", 100))
        self.max_clusters = int(params.get("max_clusters", 100000))
        self.max_tokens = int(params.get("max_tokens", 4096))
        self.max_token_len = int(params.get("max_token_len", 1024))

        if backend == "python":
            self._cpp = None
            self._py = state["py_model"]
            return

        blob = _validate_snapshot_state(state, "DrainLogParser")
        cpp = _pysad_cpp.CppDrainLogParser()
        cpp.load_snapshot(blob)
        self._cpp = cpp
        self.depth = cpp.depth
        self.st = cpp.st
        self.max_child = cpp.max_child
        self.max_clusters = cpp.max_clusters
        self.max_tokens = cpp.max_tokens
        self.max_token_len = cpp.max_token_len
        self._py = state.get("py_model", None)


class OneShotSTL(BaseTransformer):
    """Drop-in C++20 accelerated ``OneShotSTL`` (deterministic online seasonal-trend)."""

    _is_cpp_accelerated: ClassVar[bool] = True

    def __init__(
        self,
        period: int,
        lam: float = 1.0,
        num_init_periods: int = 4,
        num_iterations: int = 8,
        shift_window: int = 0,
        shift_threshold: float = 5.0,
        *,
        backend: str = "cpp",
    ) -> None:
        super().__init__(1)
        _validate_backend(backend)
        self.period = int(period)
        self.lam = float(lam)
        self.num_init_periods = int(num_init_periods)
        self.num_iterations = int(num_iterations)
        self.shift_window = int(shift_window)
        self.shift_threshold = float(shift_threshold)
        self.backend = backend
        self._cpp = (
            None
            if backend == "python"
            else _pysad_cpp.CppOneShotSTL(
                self.period,
                self.lam,
                self.num_init_periods,
                self.num_iterations,
                self.shift_window,
                self.shift_threshold,
            )
        )
        self._py = (
            _PyOneShotSTL(
                self.period,
                self.lam,
                self.num_init_periods,
                self.num_iterations,
                self.shift_window,
                self.shift_threshold,
            )
            if backend in ("python", "verify")
            else None
        )

    @staticmethod
    def _scalar(X: Any) -> float:
        arr = np.asarray(X, dtype=np.float64).ravel()
        if arr.size != 1:
            raise ValueError("OneShotSTL expects a univariate input of size 1.")
        return float(arr[0])

    @staticmethod
    def _batch(X: Any) -> NDArray[np.float64]:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        elif arr.ndim != 1:
            raise ValueError("OneShotSTL expects a 1D or (n, 1) array.")
        return np.ascontiguousarray(arr, dtype=np.float64)

    def fit_partial(self, X: Any) -> OneShotSTL:
        if self.backend == "python":
            assert self._py is not None
            self._py.fit_partial(X)
            return self
        val = self._scalar(X)
        assert self._cpp is not None
        self._cpp.fit_partial(val)
        if self.backend == "verify":
            assert self._py is not None
            self._py.fit_partial(val)
        return self

    def transform_partial(self, X: Any) -> NDArray[np.float64]:
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.transform_partial(X), dtype=np.float64)
        val = self._scalar(X)
        assert self._cpp is not None
        out_cpp = float(self._cpp.transform_partial(val))
        if self.backend == "verify":
            assert self._py is not None
            out_py = float(np.asarray(self._py.transform_partial(val), dtype=np.float64).ravel()[0])
            _assert_close_scalar("OneShotSTL.transform_partial", out_cpp, out_py, rtol=1e-7, atol=1e-8)
        return np.array([out_cpp], dtype=np.float64)

    def fit_transform_partial(self, X: Any) -> NDArray[np.float64]:
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.fit_transform_partial(X), dtype=np.float64)
        val = self._scalar(X)
        assert self._cpp is not None
        out_cpp = float(self._cpp.fit_transform_partial(val))
        if self.backend == "verify":
            assert self._py is not None
            out_py = float(
                np.asarray(self._py.fit_transform_partial(val), dtype=np.float64).ravel()[0]
            )
            _assert_close_scalar(
                "OneShotSTL.fit_transform_partial", out_cpp, out_py, rtol=1e-7, atol=1e-8
            )
        return np.array([out_cpp], dtype=np.float64)

    def fit(self, X: Any) -> OneShotSTL:
        if self.backend == "python":
            assert self._py is not None
            self._py.fit(X)
            return self
        arr = self._batch(X)
        if self.backend == "verify":
            for i in range(len(arr)):
                self.fit_partial(arr[i])
            return self
        assert self._cpp is not None
        self._cpp.fit_batch(arr)
        return self

    def transform(self, X: Any) -> NDArray[np.float64]:
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.transform(X), dtype=np.float64)
        arr = self._batch(X)
        if self.backend == "verify":
            return np.array([self.transform_partial(arr[i]) for i in range(len(arr))], dtype=np.float64)
        assert self._cpp is not None
        return np.asarray(self._cpp.transform_batch(arr), dtype=np.float64).reshape(-1, 1)

    def fit_transform(self, X: Any) -> NDArray[np.float64]:
        if self.backend == "python":
            assert self._py is not None
            return np.asarray(self._py.fit_transform(X), dtype=np.float64)
        arr = self._batch(X)
        if self.backend == "verify":
            return np.array(
                [self.fit_transform_partial(arr[i]) for i in range(len(arr))], dtype=np.float64
            )
        assert self._cpp is not None
        return np.asarray(self._cpp.fit_transform_batch(arr), dtype=np.float64).reshape(-1, 1)

    def save_snapshot(self) -> bytes:
        assert self._cpp is not None
        return bytes(self._cpp.save_snapshot())

    def __getstate__(self) -> dict[str, Any]:
        return {
            "format": _SNAPSHOT_FORMAT,
            "model": "OneShotSTL",
            "transform": "OneShotSTL",
            "backend": self.backend,
            "params": {
                "period": self.period,
                "lam": self.lam,
                "num_init_periods": self.num_init_periods,
                "num_iterations": self.num_iterations,
                "shift_window": self.shift_window,
                "shift_threshold": self.shift_threshold,
            },
            "snapshot": None if self._cpp is None else bytes(self._cpp.save_snapshot()),
            "py_model": self._py,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or state.get("transform") != "OneShotSTL":
            raise ValueError("Invalid OneShotSTL pickle state.")
        p = state["params"]
        super().__init__(1)
        self.period = int(p["period"])
        self.lam = float(p["lam"])
        self.num_init_periods = int(p["num_init_periods"])
        self.num_iterations = int(p["num_iterations"])
        self.shift_window = int(p["shift_window"])
        self.shift_threshold = float(p["shift_threshold"])
        self.backend = state["backend"]
        self._py = state.get("py_model")
        if self.backend == "python":
            self._cpp = None
            return
        blob = _validate_snapshot_state(state, "OneShotSTL")
        cpp = _pysad_cpp.CppOneShotSTL(
            self.period,
            self.lam,
            self.num_init_periods,
            self.num_iterations,
            self.shift_window,
            self.shift_threshold,
        )
        cpp.load_snapshot(blob)
        self._cpp = cpp


__all__ = [
    "ConformalProbabilityCalibrator",
    "DrainLogParser",
    "OneShotSTL",
]
