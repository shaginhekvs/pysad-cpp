"""Auto-partitioned fused streaming pipeline bridging C++ and Python PySAD stages."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pysad.core.base_model import BaseModel
from pysad.core.base_postprocessor import BasePostprocessor, _PostprocessorChain
from pysad.core.base_transformer import BaseTransformer, _TransformerChain
from pysad.models.stream_pipeline import StreamPipeline

from ._arrow import extract_arrow_c_array


@dataclass(frozen=True)
class PipelineSegment:
    """Contiguous run of either C++-accelerated or Python stages."""

    kind: Literal["cpp", "python"]
    stages: tuple[tuple[Literal["preprocessor", "model", "postprocessor"], Any], ...]


def is_cpp_stage(stage: Any) -> bool:
    """Returns True when a stage runs in native C++ without Python callbacks."""
    return bool(
        getattr(stage, "_is_cpp_accelerated", False)
        and getattr(stage, "backend", None) == "cpp"
    )


def _copy_boundary(value: Any) -> Any:
    """Copies array boundaries across C++ <-> Python transitions so no C++ view outlives a stage."""
    if isinstance(value, np.ndarray):
        return np.array(value, copy=True)
    return value


class FusedStreamPipeline(StreamPipeline):
    """Drop-in ``StreamPipeline`` that auto-partitions C++ and Python stages.

    Contiguous C++ stages execute in native batches/kernels with the GIL released
    and zero C++ locks ever held across custom Python ``BaseModel`` /
    ``BaseTransformer`` / ``BasePostprocessor`` callbacks.
    """

    def __init__(
        self,
        model: BaseModel,
        preprocessors: Sequence[BaseTransformer] = (),
        postprocessors: Sequence[BasePostprocessor] = (),
    ) -> None:
        super().__init__(
            model=model,
            preprocessors=preprocessors,
            postprocessors=postprocessors,
        )
        self._segments: tuple[PipelineSegment, ...] = self._partition_stages()

    def _partition_stages(self) -> tuple[PipelineSegment, ...]:
        ordered: list[tuple[Literal["preprocessor", "model", "postprocessor"], Any]] = []
        for pre in self.preprocessors:
            ordered.append(("preprocessor", pre))
        ordered.append(("model", self.model))
        for post in self.postprocessors:
            ordered.append(("postprocessor", post))

        segments: list[PipelineSegment] = []
        cur_kind: Literal["cpp", "python"] | None = None
        cur_items: list[tuple[Literal["preprocessor", "model", "postprocessor"], Any]] = []

        for role, stage in ordered:
            kind: Literal["cpp", "python"] = "cpp" if is_cpp_stage(stage) else "python"
            if cur_kind is None:
                cur_kind = kind
                cur_items = [(role, stage)]
            elif kind == cur_kind:
                cur_items.append((role, stage))
            else:
                segments.append(PipelineSegment(kind=cur_kind, stages=tuple(cur_items)))
                cur_kind = kind
                cur_items = [(role, stage)]

        if cur_kind is not None and cur_items:
            segments.append(PipelineSegment(kind=cur_kind, stages=tuple(cur_items)))

        return tuple(segments)

    @property
    def segments(self) -> tuple[PipelineSegment, ...]:
        """Auto-partitioned execution segments: ``[C++ prefix] -> [Python] -> [C++ suffix]``."""
        return self._segments

    def partition_summary(self) -> list[tuple[str, list[str]]]:
        """Returns a readable summary of partitioned segments for diagnostics/testing."""
        return [
            (seg.kind, [type(stage).__name__ for _, stage in seg.stages])
            for seg in self._segments
        ]

    def __or__(self, other: BasePostprocessor) -> FusedStreamPipeline:
        if isinstance(other, BasePostprocessor):
            p_steps = other.steps if isinstance(other, _PostprocessorChain) else (other,)
            return FusedStreamPipeline(
                self.model,
                preprocessors=self.preprocessors,
                postprocessors=(*self.postprocessors, *p_steps),
            )
        return NotImplemented

    def __ror__(self, other: BaseTransformer) -> FusedStreamPipeline:
        if isinstance(other, BaseTransformer):
            t_steps = other.steps if isinstance(other, _TransformerChain) else (other,)
            return FusedStreamPipeline(
                self.model,
                preprocessors=(*t_steps, *self.preprocessors),
                postprocessors=self.postprocessors,
            )
        return NotImplemented

    def _run_partial(
        self,
        X: Any,
        *,
        fit: bool,
        y: int | None = None,
    ) -> float:
        arrow_arr = extract_arrow_c_array(X, "FusedStreamPipeline")
        cur: Any = arrow_arr if arrow_arr is not None else X

        prev_kind: str | None = None
        for seg in self._segments:
            if prev_kind is not None and prev_kind != seg.kind:
                cur = _copy_boundary(cur)
            for role, stage in seg.stages:
                if role == "preprocessor":
                    cur = (
                        stage.fit_transform_partial(cur)
                        if fit
                        else stage.transform_partial(cur)
                    )
                elif role == "model":
                    cur = (
                        stage.fit_score_partial(cur, y)
                        if fit
                        else stage.score_partial(cur)
                    )
                else:
                    cur = (
                        stage.fit_transform_partial(cur)
                        if fit
                        else stage.transform_partial(cur)
                    )
            prev_kind = seg.kind

        return float(cur)

    def fit_partial(self, X: Any, y: int | None = None) -> FusedStreamPipeline:
        self._run_partial(X, fit=True, y=y)
        return self

    def score_partial(self, X: Any) -> float:
        return self._run_partial(X, fit=False)

    def fit_score_partial(self, X: Any, y: int | None = None) -> float:
        return self._run_partial(X, fit=True, y=y)

    def _run_batch(
        self,
        X: Any,
        *,
        fit: bool,
        y: NDArray[Any] | None = None,
    ) -> NDArray[np.float64]:
        arrow_arr = extract_arrow_c_array(X, "FusedStreamPipeline")
        cur: Any = arrow_arr if arrow_arr is not None else X
        if y is not None and len(cur) != len(y):
            raise ValueError("X and y must have the same length.")

        prev_kind: str | None = None
        for seg in self._segments:
            if prev_kind is not None and prev_kind != seg.kind:
                cur = _copy_boundary(cur)
            for role, stage in seg.stages:
                if role == "preprocessor":
                    cur = stage.fit_transform(cur) if fit else stage.transform(cur)
                elif role == "model":
                    cur = stage.fit_score(cur, y) if fit else stage.score(cur)
                else:
                    cur = stage.fit_transform(cur) if fit else stage.transform(cur)
            prev_kind = seg.kind

        return np.asarray(cur, dtype=np.float64)

    def fit(self, X: Any, y: NDArray[Any] | None = None) -> FusedStreamPipeline:
        self._run_batch(X, fit=True, y=y)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        return self._run_batch(X, fit=False)

    def fit_score(self, X: Any, y: NDArray[Any] | None = None) -> NDArray[np.float64]:
        return self._run_batch(X, fit=True, y=y)


__all__ = ["FusedStreamPipeline", "PipelineSegment", "is_cpp_stage"]
