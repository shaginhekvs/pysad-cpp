"""BackendRegistry and transparent pysad.models monkey-patching utilities."""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pysad.models as _pysad_models
import pysad.transform.preprocessing as _pysad_preprocessing
import pysad.transform.probability_calibration as _pysad_calibration
from pysad.core.base_model import BaseModel

from . import models as _cpp_models
from . import transforms as _cpp_transforms
from .pipeline import FusedStreamPipeline

_MODEL_REGISTRY_SPEC: dict[str, tuple[str, type[BaseModel]]] = {
    "LODA": ("pysad.models.loda", _cpp_models.LODA),
    "HalfSpaceTrees": ("pysad.models.half_space_trees", _cpp_models.HalfSpaceTrees),
    "RobustRandomCutForest": (
        "pysad.models.robust_random_cut_forest",
        _cpp_models.RobustRandomCutForest,
    ),
    "ExactStorm": ("pysad.models.exact_storm", _cpp_models.ExactStorm),
    "PEWMA": ("pysad.models.pewma", _cpp_models.PEWMA),
    "MedianAbsoluteDeviation": (
        "pysad.models.median_absolute_deviation",
        _cpp_models.MedianAbsoluteDeviation,
    ),
    "StreamKMPlusPlus": ("pysad.models.stream_km_plusplus", _cpp_models.StreamKMPlusPlus),
    "KNNCAD": ("pysad.models.knn_cad", _cpp_models.KNNCAD),
    "StandardAbsoluteDeviation": (
        "pysad.models.standard_absolute_deviation",
        _cpp_models.StandardAbsoluteDeviation,
    ),
    "xStream": ("pysad.models.xstream", _cpp_models.xStream),
    "RSHash": ("pysad.models.rs_hash", _cpp_models.RSHash),
    "OnlineIsolationForest": (
        "pysad.models.online_isolation_forest",
        _cpp_models.OnlineIsolationForest,
    ),
    "DAMP": ("pysad.models.damp", _cpp_models.DAMP),
    "SAND": ("pysad.models.sand", _cpp_models.SAND),
    "EXPoSE": ("pysad.models.expose", _cpp_models.EXPoSE),
}

_TRANSFORM_REGISTRY_SPEC: dict[str, tuple[Any, str, type[Any]]] = {
    "ConformalProbabilityCalibrator": (
        _pysad_calibration,
        "pysad.transform.probability_calibration.conformal_prediction",
        _cpp_transforms.ConformalProbabilityCalibrator,
    ),
    "DrainLogParser": (
        _pysad_preprocessing,
        "pysad.transform.preprocessing.drain",
        _cpp_transforms.DrainLogParser,
    ),
    "OneShotSTL": (
        _pysad_preprocessing,
        "pysad.transform.preprocessing.one_shot_stl",
        _cpp_transforms.OneShotSTL,
    ),
}


class BackendRegistry:
    """Registry managing C++ drop-in model backends and transparent PySAD patching."""

    _instance: BackendRegistry | None = None

    def __init__(self) -> None:
        self._default_backend: str = "cpp"
        self._originals: dict[str, tuple[Any, type[BaseModel]]] = {}
        self._transform_originals: dict[str, tuple[Any, Any, type[Any]]] = {}
        self._orig_pipeline_cls: Any = None
        self._patched: bool = False

        # Capture true original upstream classes before any patch occurs.
        for name, (mod_path, _) in _MODEL_REGISTRY_SPEC.items():
            submod = importlib.import_module(mod_path)
            orig_cls = getattr(submod, name)
            self._originals[name] = (submod, orig_cls)
        for name, (pkg_mod, mod_path, _) in _TRANSFORM_REGISTRY_SPEC.items():
            submod = importlib.import_module(mod_path)
            orig_cls = getattr(submod, name)
            self._transform_originals[name] = (pkg_mod, submod, orig_cls)

    @classmethod
    def instance(cls) -> BackendRegistry:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @property
    def default_backend(self) -> str:
        return self._default_backend

    def list_models(self) -> tuple[str, ...]:
        return tuple(_MODEL_REGISTRY_SPEC.keys())

    def is_patched(self) -> bool:
        return self._patched

    def get_model_class(self, name: str, backend: str | None = None) -> type[BaseModel]:
        if name not in _MODEL_REGISTRY_SPEC:
            raise KeyError(f"Unknown pysad-cpp model {name!r}.")
        eff = backend if backend is not None else self._default_backend
        if eff == "python":
            return self._originals[name][1]
        return _MODEL_REGISTRY_SPEC[name][1]

    def _make_configured_subclass(
        self, cpp_cls: type[BaseModel], backend: str
    ) -> type[BaseModel]:
        if backend == "cpp":
            return cpp_cls

        class _ConfiguredModel(cpp_cls):  # type: ignore[valid-type, misc]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                kwargs.setdefault("backend", backend)
                super().__init__(*args, **kwargs)

        _ConfiguredModel.__name__ = cpp_cls.__name__
        _ConfiguredModel.__qualname__ = cpp_cls.__qualname__
        _ConfiguredModel.__module__ = cpp_cls.__module__
        _ConfiguredModel.__doc__ = cpp_cls.__doc__
        return _ConfiguredModel

    def patch_pysad(self, backend: str = "cpp") -> None:
        """Swaps supported models in ``pysad.models`` to C++ drop-in classes."""
        if backend not in ("cpp", "python", "verify"):
            raise ValueError(
                f"backend must be one of ('cpp', 'python', 'verify'), got {backend!r}."
            )
        if not self._patched:
            self._orig_pipeline_cls = BaseModel._pipeline_cls
        self._default_backend = backend

        for name, (_, cpp_cls) in _MODEL_REGISTRY_SPEC.items():
            submod, orig_cls = self._originals[name]
            target_cls = (
                orig_cls
                if backend == "python"
                else self._make_configured_subclass(cpp_cls, backend)
            )
            setattr(_pysad_models, name, target_cls)
            setattr(submod, name, target_cls)

        for name, (_, _, cpp_cls) in _TRANSFORM_REGISTRY_SPEC.items():
            pkg_mod, submod, orig_cls = self._transform_originals[name]
            target_cls = (
                orig_cls
                if backend == "python"
                else self._make_configured_subclass(cpp_cls, backend)
            )
            setattr(pkg_mod, name, target_cls)
            setattr(submod, name, target_cls)

        BaseModel._pipeline_cls = (
            self._orig_pipeline_cls if backend == "python" else FusedStreamPipeline
        )
        self._patched = True

    def unpatch_pysad(self) -> None:
        """Restores original upstream Python classes in ``pysad.models``."""
        if not self._patched:
            return
        for name, (submod, orig_cls) in self._originals.items():
            setattr(_pysad_models, name, orig_cls)
            setattr(submod, name, orig_cls)
        for name, (pkg_mod, submod, orig_cls) in self._transform_originals.items():
            setattr(pkg_mod, name, orig_cls)
            setattr(submod, name, orig_cls)
        BaseModel._pipeline_cls = self._orig_pipeline_cls
        self._default_backend = "cpp"
        self._patched = False


def patch_pysad(backend: str = "cpp") -> None:
    """Transparently replaces supported ``pysad.models`` detectors with C++ implementations."""
    BackendRegistry.instance().patch_pysad(backend=backend)


def unpatch_pysad() -> None:
    """Restores original upstream ``pysad.models`` detector classes."""
    BackendRegistry.instance().unpatch_pysad()


@contextmanager
def use_cpp_backend(backend: str = "cpp") -> Iterator[BackendRegistry]:
    """Context manager that temporarily patches ``pysad.models`` to the requested backend."""
    reg = BackendRegistry.instance()
    was_patched = reg.is_patched()
    prev_backend = reg.default_backend
    reg.patch_pysad(backend=backend)
    try:
        yield reg
    finally:
        if was_patched:
            reg.patch_pysad(backend=prev_backend)
        else:
            reg.unpatch_pysad()


__all__ = [
    "BackendRegistry",
    "patch_pysad",
    "unpatch_pysad",
    "use_cpp_backend",
]
