"""Scalar storage policies shared by append-rgb and extract-rgb."""
from __future__ import annotations

from typing import Literal

import numpy as np

RGBStorage = Literal["native", "uint16", "unit"]

# Each dtype must represent the full encoded range, independent of the slide.
RGB_STORAGE_DTYPES = {
    "native": frozenset({"uint8", "uint16", "uint32", "int16", "int32", "float32", "float64"}),
    "uint16": frozenset({"uint16", "uint32", "int32", "float32", "float64"}),
    "unit": frozenset({"float32", "float64"}),
}


def validate_rgb_storage(dtype: np.dtype, encoding: str) -> None:
    """Reject ambiguous or unrepresentable RGB ranges before processing pixels."""
    name = np.dtype(dtype).name
    if encoding not in RGB_STORAGE_DTYPES:
        raise ValueError("RGB storage encoding must be native, uint16 or unit")
    if name not in RGB_STORAGE_DTYPES["native"]:
        raise TypeError(f"Unsupported scalar RGB storage dtype {name}")
    if name not in RGB_STORAGE_DTYPES[encoding]:
        allowed = ", ".join(sorted(RGB_STORAGE_DTYPES[encoding]))
        raise ValueError(f"{encoding} encoding requires one of {allowed}, got {name}")


def encode_rgb(values: np.ndarray, *, dtype: np.dtype, encoding: RGBStorage) -> np.ndarray:
    """Store uint8 color samples in a scalar panel without changing their shape."""
    validate_rgb_storage(dtype, encoding)
    if values.dtype != np.uint8:
        raise TypeError(f"Expected uint8 RGB samples, got {values.dtype}")
    result = values.astype(dtype, copy=False)
    if encoding == "uint16":
        result *= 257
    elif encoding == "unit":
        result /= 255
    return result
