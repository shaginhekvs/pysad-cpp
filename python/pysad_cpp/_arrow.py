"""Lightweight zero-copy Arrow C Data Interface and array normalization helpers."""

from __future__ import annotations

import ctypes
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray


class _ArrowSchema(ctypes.Structure):
    pass


_ArrowSchema._fields_ = [
    ("format", ctypes.c_char_p),
    ("name", ctypes.c_char_p),
    ("metadata", ctypes.c_char_p),
    ("flags", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("children", ctypes.POINTER(ctypes.POINTER(_ArrowSchema))),
    ("dictionary", ctypes.POINTER(_ArrowSchema)),
    ("release", ctypes.c_void_p),
    ("private_data", ctypes.c_void_p),
]


class _ArrowArray(ctypes.Structure):
    pass


_ArrowArray._fields_ = [
    ("length", ctypes.c_int64),
    ("null_count", ctypes.c_int64),
    ("offset", ctypes.c_int64),
    ("n_buffers", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("buffers", ctypes.POINTER(ctypes.c_void_p)),
    ("children", ctypes.POINTER(ctypes.POINTER(_ArrowArray))),
    ("dictionary", ctypes.POINTER(_ArrowArray)),
    ("release", ctypes.c_void_p),
    ("private_data", ctypes.c_void_p),
]


_PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
_PyCapsule_GetPointer.restype = ctypes.c_void_p
_PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]

_ARROW_FORMAT_TO_CTYPE: dict[bytes, tuple[Any, np.dtype[Any]]] = {
    b"g": (ctypes.c_double, np.dtype(np.float64)),
    b"f": (ctypes.c_float, np.dtype(np.float32)),
    b"l": (ctypes.c_int64, np.dtype(np.int64)),
    b"i": (ctypes.c_int32, np.dtype(np.int32)),
    b"s": (ctypes.c_int16, np.dtype(np.int16)),
    b"c": (ctypes.c_int8, np.dtype(np.int8)),
    b"L": (ctypes.c_uint64, np.dtype(np.uint64)),
    b"I": (ctypes.c_uint32, np.dtype(np.uint32)),
    b"S": (ctypes.c_uint16, np.dtype(np.uint16)),
    b"C": (ctypes.c_uint8, np.dtype(np.uint8)),
}


class _OwnedArrowView(np.ndarray):
    """NumPy ndarray view that retains Arrow C Data Interface capsules alive."""

    _arrow_owner: Any = None


def _primitive_arrow_to_view(
    schema: _ArrowSchema,
    array: _ArrowArray,
    owner: Any,
    model_name: str,
) -> NDArray[Any]:
    if array.null_count != 0:
        raise ValueError(f"{model_name} does not accept null/NaN values in Arrow input.")
    fmt = schema.format
    if fmt not in _ARROW_FORMAT_TO_CTYPE:
        raise ValueError(
            f"{model_name}: unsupported Arrow primitive format {fmt!r}."
        )
    ctype, dt = _ARROW_FORMAT_TO_CTYPE[fmt]
    length = int(array.length)
    offset = int(array.offset)
    if length < 0 or offset < 0:
        raise ValueError(f"{model_name}: invalid Arrow array length/offset.")
    if length == 0:
        return np.empty(0, dtype=dt)
    if array.n_buffers < 2 or not array.buffers[1]:
        raise ValueError(f"{model_name}: Arrow primitive array missing data buffer.")

    base_addr = int(array.buffers[1]) + offset * dt.itemsize
    buf_ptr = ctypes.cast(base_addr, ctypes.POINTER(ctype * length))
    raw_view = np.ctypeslib.as_array(buf_ptr.contents)
    view = raw_view.view(_OwnedArrowView)
    view._arrow_owner = owner
    return view


def extract_arrow_c_array(obj: Any, model_name: str) -> NDArray[Any] | None:
    """Extracts a zero-copy NumPy view (when float64 contiguous) from `__arrow_c_array__`."""
    arrow_fn = getattr(obj, "__arrow_c_array__", None)
    if arrow_fn is None:
        return None

    schema_cap, array_cap = arrow_fn()
    owner = (schema_cap, array_cap)

    schema_ptr = _PyCapsule_GetPointer(schema_cap, b"arrow_schema")
    array_ptr = _PyCapsule_GetPointer(array_cap, b"arrow_array")
    schema = ctypes.cast(schema_ptr, ctypes.POINTER(_ArrowSchema)).contents
    array = ctypes.cast(array_ptr, ctypes.POINTER(_ArrowArray)).contents

    if array.null_count != 0:
        raise ValueError(f"{model_name} does not accept null/NaN values in Arrow input.")

    fmt = schema.format or b""

    # 1. Primitive 1D array (e.g. float64 "g", float32 "f", int64 "l", ...).
    if fmt in _ARROW_FORMAT_TO_CTYPE:
        return _primitive_arrow_to_view(schema, array, owner, model_name)

    # 2. FixedSizeList (+w:<D>) of numeric child -> zero-copy 2D (length, D) view when float64!
    if fmt.startswith(b"+w:"):
        list_size = int(fmt[3:])
        if list_size <= 0 or schema.n_children != 1 or array.n_children != 1:
            raise ValueError(f"{model_name}: invalid Arrow FixedSizeList layout.")
        child_schema = schema.children[0].contents
        child_array = array.children[0].contents
        flat = _primitive_arrow_to_view(child_schema, child_array, owner, model_name)
        n_rows = int(array.length)
        start = int(array.offset) * list_size
        end = start + n_rows * list_size
        if end > flat.size:
            raise ValueError(f"{model_name}: Arrow FixedSizeList child buffer truncated.")
        sliced = flat[start:end].reshape((n_rows, list_size))
        view = sliced.view(_OwnedArrowView)
        view._arrow_owner = owner
        return view

    # 3. Struct (+s) of numeric columns (e.g. RecordBatch) -> 2D C-contiguous float64 matrix.
    if fmt == b"+s":
        n_cols = int(schema.n_children)
        n_rows = int(array.length)
        if n_cols <= 0 or array.n_children != n_cols:
            raise ValueError(f"{model_name}: Arrow Struct input has no feature columns.")
        out = np.empty((n_rows, n_cols), dtype=np.float64)
        for j in range(n_cols):
            col_view = _primitive_arrow_to_view(
                schema.children[j].contents,
                array.children[j].contents,
                owner,
                model_name,
            )
            if col_view.size != n_rows:
                raise ValueError(f"{model_name}: Arrow Struct column length mismatch.")
            out[:, j] = col_view
        return out

    raise ValueError(f"{model_name}: unsupported Arrow C Data Interface format {fmt!r}.")


def as_1d_f64(X: Any, model_name: str) -> NDArray[np.float64]:
    """Normalizes a single multivariate point to a C-contiguous 1D float64 array (zero-copy when already contiguous)."""
    if type(X) is np.ndarray and X.dtype == np.float64 and X.ndim == 1 and X.flags.c_contiguous:
        if X.size == 0:
            raise ValueError(f"{model_name} input cannot be empty.")
        return X

    arrow_arr = extract_arrow_c_array(X, model_name)
    raw = arrow_arr if arrow_arr is not None else X
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(
            f"{model_name} expected 1D feature vector, got shape {arr.shape}."
        )
    if arr.size == 0:
        raise ValueError(f"{model_name} input cannot be empty.")
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr, dtype=np.float64)
    if np.isnan(arr).any():
        raise ValueError(f"{model_name} does not accept NaN values.")
    return arr


def as_2d_f64(X: Any, model_name: str) -> NDArray[np.float64]:
    """Normalizes a batch of multivariate points to a C-contiguous 2D float64 array (zero-copy when already contiguous)."""
    if type(X) is np.ndarray and X.dtype == np.float64 and X.ndim == 2 and X.flags.c_contiguous:
        if X.shape[1] == 0:
            raise ValueError(f"{model_name} input cannot have 0 features.")
        return X

    arrow_arr = extract_arrow_c_array(X, model_name)
    raw = arrow_arr if arrow_arr is not None else X
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"{model_name} expected 2D batch array of shape (n_samples, n_features), "
            f"got shape {arr.shape}."
        )
    if arr.shape[1] == 0:
        raise ValueError(f"{model_name} input cannot have 0 features.")
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr, dtype=np.float64)
    if arr.size > 0 and np.isnan(arr).any():
        raise ValueError(f"{model_name} does not accept NaN values.")
    return arr


def as_univariate_scalar(X: Any, model_name: str) -> float:
    """Extracts a single float64 scalar from scalar/0D/shape-(1,) input."""
    if isinstance(X, (float, int, np.floating, np.integer)) and not isinstance(X, bool):
        val = float(X)
        if math.isnan(val):
            raise ValueError(f"{model_name} does not accept NaN values.")
        return val

    arrow_arr = extract_arrow_c_array(X, model_name)
    raw = arrow_arr if arrow_arr is not None else X
    arr = np.asarray(raw, dtype=np.float64).ravel()
    if arr.size != 1:
        raise ValueError(
            f"{model_name} is univariate: expected an instance with one value, "
            f"got an instance of shape {np.shape(raw)}."
        )
    val = float(arr[0])
    if math.isnan(val):
        raise ValueError(f"{model_name} does not accept NaN values.")
    return val


def as_univariate_batch_f64(X: Any, model_name: str) -> NDArray[np.float64]:
    """Normalizes a univariate batch of shape (n,) or (n, 1) to a C-contiguous 1D float64 array."""
    if type(X) is np.ndarray and X.dtype == np.float64 and X.flags.c_contiguous:
        if X.ndim == 1:
            return X
        if X.ndim == 2 and X.shape[1] == 1:
            return X.ravel()

    arrow_arr = extract_arrow_c_array(X, model_name)
    raw = arrow_arr if arrow_arr is not None else X
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 1:
        out = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr, dtype=np.float64)
    elif arr.ndim == 2 and arr.shape[1] == 1:
        out = np.ascontiguousarray(arr[:, 0], dtype=np.float64)
    else:
        raise ValueError(
            f"{model_name} is univariate: expected 1D array or 2D array with 1 column, "
            f"got shape {arr.shape}."
        )
    if out.size > 0 and np.isnan(out).any():
        raise ValueError(f"{model_name} does not accept NaN values.")
    return out
