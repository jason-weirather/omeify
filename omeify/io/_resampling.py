"""Regional separable sampling in source pixel-edge coordinates.

Both grids are tiled. Destination tiles bound the size of working buffers, even
for large enlargements. Source tiles bound each read even when one output pixel
covers a whole slide. Anchor their boundaries to source zero so the order of
floating-point addition for a pixel is independent of the requested region.
"""
from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .spatial import _snap

if TYPE_CHECKING:
    from .base import Image

_TILE = 512
_CHANNEL_BATCH = 4


@dataclass(frozen=True, slots=True)
class _Span:
    """Sparse contributions from one source tile to consecutive output pixels."""

    start: int
    stop: int
    output: slice
    indices: np.ndarray
    weights: np.ndarray
    groups: np.ndarray

    def apply(self, values: np.ndarray, axis: int) -> np.ndarray:
        # Gather consecutive contributors on a contiguous axis. No dense weight
        # matrix, and a NaN outside a footprint cannot contaminate the result.
        if np.all(self.weights == 1) and np.all(np.diff(self.indices) == 1):
            if len(self.groups) == len(self.indices):
                return values
            return np.add.reduceat(values, self.groups, axis=axis)
        gathered = np.take(np.moveaxis(values, axis, -1), self.indices, axis=-1)
        gathered *= self.weights
        reduced = np.add.reduceat(gathered, self.groups, axis=-1)
        return np.moveaxis(reduced, -1, axis)


@dataclass(frozen=True, slots=True)
class _Footprints:
    """One interval per output pixel along an axis, already limited to the crop."""

    left: np.ndarray
    right: np.ndarray

    def spans(self) -> Iterator[_Span]:
        # The intervals are sorted and may overlap, cross many tiles, or skip
        # tiles entirely (sparse nearest-neighbour sampling).
        first = np.floor(self.left).astype(np.intp)
        last = np.ceil(self.right).astype(np.intp)
        start = int(first[0])
        while start < last[-1]:
            end = (start // _TILE + 1) * _TILE
            begin = int(last.searchsorted(start, side="right"))
            finish = int(first.searchsorted(end))
            output = slice(begin, finish)
            low = np.maximum(first[output], start)
            high = np.minimum(last[output], end)
            counts = high - low
            groups = counts.cumsum() - counts
            owners = np.repeat(np.arange(begin, finish), counts)
            # Flatten only the nonzero weights, grouped by output pixel.
            pixels = np.arange(owners.size) + np.repeat(low - groups, counts)
            weights = np.minimum(self.right[owners], pixels + 1) - np.maximum(
                self.left[owners], pixels
            )
            yield _Span(start, int(high[-1]), output, pixels - start, weights, groups)
            start = end
            if last[finish - 1] <= end and finish < len(first):
                start = int(first[finish])


def _footprints(
    first: int, last: int, step: float, offset: float, low: float, high: float, method: str,
) -> _Footprints:
    # Fractional crop boundaries admit the touched pixels only. Area weights
    # use the exact overlap, including a partially covered last output sample.
    first_cell, last_cell = math.floor(low), math.ceil(high) - 1
    if method == "area" or (method == "auto" and step > 1):
        edges = _snap(np.arange(first, last + 1, dtype=np.float64) * step + offset, origin=offset)
        edges = edges.clip(low, high)
        left, right = edges[:-1], edges[1:]
        # A completely clipped or sub-precision footprint uses its nearest cell.
        if np.all(right > left):
            return _Footprints(left, right)
        cell = np.floor(left).clip(first_cell, last_cell)
        return _Footprints(np.where(right > left, left, cell),
                           np.where(right > left, right, cell + 1))

    center = (np.arange(first, last, dtype=np.float64) + 0.5) * step + offset
    # A unit-width interval about the mapped center gives exactly the two
    # linear weights. Center ties for nearest go to the higher pixel index.
    if method == "nearest":
        left = np.floor(_snap(center, origin=offset))
    else:
        left = _snap(center - 0.5, origin=offset)
    left = left.clip(first_cell, last_cell)
    return _Footprints(left, left + 1)


def _restore(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if dtype.kind == "b":
        return np.rint(values).astype(dtype)
    if dtype.kind in "iu":
        limits = np.iinfo(dtype)
        np.rint(values, out=values)
        # float64 cannot represent the largest signed or unsigned 64-bit
        # integer. Assign the saturated endpoint directly to avoid wraparound.
        overflow = values >= limits.max
        values[overflow] = 0
        np.maximum(values, limits.min, out=values)
        result = values.astype(dtype)
        result[overflow] = limits.max
        return result
    return values.astype(dtype, copy=False)


def _tile(
    image: Image, level: int, channels: tuple[int, ...], y: _Footprints,
    x: _Footprints, nearest: bool, out: np.ndarray,
) -> None:
    # Keep nearest entirely in the input dtype, including 64-bit label IDs.
    precision = np.longdouble if image.dtype.itemsize >= 8 else np.float64
    if not nearest:
        total = np.zeros(out.shape, dtype=precision)
    for rows in y.spans():
        for cols in x.spans():
            values = image.read_region(
                rows.start, rows.stop, cols.start, cols.stop, level=level, channels=channels,
            )
            if image.axes == "CYX":
                values = np.moveaxis(values, 0, -1)
            if nearest:
                out[rows.output, cols.output] = values[rows.indices[:, None], cols.indices]
            else:
                weighted = cols.apply(values.astype(precision, copy=False), 1)
                total[rows.output, cols.output] += rows.apply(weighted, 0)
    if not nearest:
        # Normalize once, after adding all source tiles. Integral reductions
        # retain exact half-way averages for nearest-even integer rounding.
        area = (y.right - y.left)[:, None] * (x.right - x.left)
        total /= area[..., None] if out.ndim == 3 else area
        out[...] = _restore(total, image.dtype)


def resample_region(
    image: Image, *, level: int, bounds: tuple[int, int, int, int],
    channels: tuple[int, ...], scale_yx: tuple[float, float], offset_yx: tuple[float, float],
    limits: tuple[float, float, float, float], interpolation: str,
) -> np.ndarray:
    """Render a validated output rectangle without reading beyond source limits.

    The edge map is source = output * scale + offset. Automatic intensity
    sampling integrates shrinking axes and interpolates enlarging axes linearly.
    Categorical pixels are always sampled by nearest neighbor.
    """
    y0, y1, x0, x1 = bounds
    h, w = y1 - y0, x1 - x0
    if image.image_type == "label":
        if interpolation not in {"nearest", "auto"}:
            raise ValueError("Label images require nearest-neighbor sampling")
        interpolation = "nearest"
    if image.axes == "CYX":
        result = np.empty((len(channels), h, w), dtype=image.dtype)
    elif image.axes == "YXS":
        result = np.empty((h, w, 3), dtype=image.dtype)
    else:
        result = np.empty((h, w), dtype=image.dtype)
    for row in range(y0, y1, _TILE):
        bottom = min(row + _TILE, y1)
        y = _footprints(row, bottom, scale_yx[0], offset_yx[0], *limits[:2], interpolation)
        for col in range(x0, x1, _TILE):
            right = min(col + _TILE, x1)
            x = _footprints(col, right, scale_yx[1], offset_yx[1], *limits[2:], interpolation)
            for start in range(0, len(channels), _CHANNEL_BATCH):
                batch = slice(start, start + _CHANNEL_BATCH)
                output = np.moveaxis(result[batch], 0, -1) if image.axes == "CYX" else result
                _tile(image, level, channels[batch], y, x, interpolation == "nearest",
                      output[row-y0:bottom-y0, col-x0:right-x0])
    return result
