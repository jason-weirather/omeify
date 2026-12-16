"""Geometry of a working grid relative to the original 2D observation."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar, Literal, overload

import numpy as np
from numpy.typing import ArrayLike

from .image_metadata import integer
from .pixel_size import PixelSize

CoordinateSpace = Literal["local", "native", "physical"]
Rounding = Literal["cover", "inside", "nearest", "exact"]
_SPACE_NAMES = ("local", "native", "physical")
_EPS = 8 * np.finfo(float).eps


@overload
def _snap(value: float) -> float: ...


@overload
def _snap(value: np.ndarray, *, origin: float | np.ndarray = 0.0) -> np.ndarray: ...


def _snap(value, *, origin=0.0):
    """Discard floating-point noise close to a grid edge before rounding.

    When a large offset is subtracted, the uncertainty can be larger than
    expected from the result alone. Include that offset in target pixel units.
    """
    if not isinstance(value, np.ndarray):
        nearest = round(value)
        return float(nearest) if abs(value - nearest) <= _EPS * max(1, abs(value)) else value
    nearest = np.rint(value)
    magnitude = np.maximum(np.maximum(1, np.abs(value)), np.abs(origin))
    return np.where(np.abs(value - nearest) <= _EPS * magnitude, nearest, value)


def _numbers(values: ArrayLike, name: str, *, integral: bool = False) -> np.ndarray:
    data = np.asarray(values)
    if data.dtype.kind not in ("iu" if integral else "iuf") or np.ma.isMaskedArray(values):
        kind = "integers" if integral else "real numbers"
        raise TypeError(f"{name} must contain {kind}")
    # NumPy can silently promote a boolean in a mixed pair to a number.
    if data.ndim == 1 and not isinstance(values, np.ndarray) and any(
        isinstance(v, (bool, np.bool_)) for v in values
    ):
        raise TypeError(f"{name} cannot contain booleans")
    data = data.astype(float, copy=False)
    if not np.isfinite(data).all():
        raise ValueError(f"{name} must be finite")
    return data


@dataclass(frozen=True, slots=True)
class SpatialTransform:
    """Map local pixel edges to native edges by scale followed by translation.

    Shape, scale and offset follow array order (Y, X). Physical coordinates are
    micrometers from the top-left edge of the native raster, independent of any
    measured stage position. Unknown scale, alignment or calibration stays None.
    Conversions do not clip to an image, read pixels, or require an open source.
    """

    native_shape_yx: tuple[int, int]
    native_pixel_size: PixelSize | None = None
    scale_yx: tuple[float, float] | None = (1.0, 1.0)
    offset_yx: tuple[float, float] | None = (0.0, 0.0)
    physical_unit: ClassVar[str] = "µm"

    def __post_init__(self) -> None:
        height, width = self.native_shape_yx
        object.__setattr__(self, "native_shape_yx", (
            integer(height, "native height", minimum=1),
            integer(width, "native width", minimum=1),
        ))
        if self.native_pixel_size is not None and not isinstance(self.native_pixel_size, PixelSize):
            raise TypeError("native_pixel_size must be a PixelSize or None")
        for name in ("scale_yx", "offset_yx"):
            value = getattr(self, name)
            if value is not None:
                pair = _numbers(value, name)
                if pair.shape != (2,):
                    raise ValueError(f"{name} must contain exactly two values (Y, X)")
                if name == "scale_yx" and np.any(pair <= 0):
                    raise ValueError("scale_yx must be positive")
                object.__setattr__(self, name, (float(pair[0]), float(pair[1])))

    @property
    def is_native(self) -> bool:
        """True for identity pixel coordinates, independently of the view extent."""
        return self.scale_yx == (1.0, 1.0) and self.offset_yx == (0.0, 0.0)

    def _map(
        self, xy: np.ndarray, source: CoordinateSpace, target: CoordinateSpace,
        *, rounding: Rounding | None = None,
    ) -> np.ndarray:
        """Transform continuous XY edge coordinates via native pixels."""
        if source not in _SPACE_NAMES or target not in _SPACE_NAMES:
            raise ValueError("source and target must each be 'local', 'native', or 'physical'")

        def result(edges: np.ndarray, origin: float | np.ndarray = 0.0) -> np.ndarray:
            if target == "physical" or rounding is None:
                return edges
            # For nearest, a tie is a half-integer. Stabilize its location
            # before choosing a side, including after decimal unit conversions.
            shift = 0.5 if rounding == "nearest" else 0.0
            return _snap(edges + shift, origin=origin) - shift

        if source == target:
            return result(xy.copy())
        if "physical" in (source, target):
            if self.native_pixel_size is None:
                raise ValueError("Physical coordinates require native pixel calibration")
            size = self.native_pixel_size.converted_to(self.physical_unit)
            spacing = (size.x, size.y)
        if "local" in (source, target):
            if self.scale_yx is None or self.offset_yx is None:
                raise ValueError("Unknown local-to-native scale or offset prevents alignment")
            scale = self.scale_yx[::-1]
            offset = self.offset_yx[::-1]

        with np.errstate(over="raise", invalid="raise"):
            if source == "physical":
                xy = xy / spacing
            elif source == "local":
                xy = xy * scale + offset
            if target == "physical":
                return xy * spacing
            if target == "local":
                return result((xy - offset) / scale, np.asarray(offset) / scale)
            return result(xy, np.asarray(offset) if source == "local" else 0.0)

    def points(
        self, points: ArrayLike, *, source: CoordinateSpace, target: CoordinateSpace,
        anchor: Literal["edge", "center"] = "edge",
    ) -> tuple[float, float] | np.ndarray:
        """Map continuous XY points. A pair returns a tuple, batches retain (..., 2).

        With anchor="edge", (0, 0) is the upper-left edge. With "center", (0, 0)
        names the center of the first pixel on each pixel grid. Physical points
        always use the same origin. Use indices() for discrete pixel addresses.
        """
        if anchor not in ("edge", "center"):
            raise ValueError("anchor must be 'edge' or 'center'")
        xy = _numbers(points, "points")
        if xy.shape[-1:] != (2,):
            raise ValueError("points must have shape (..., 2) in XY order")
        if anchor == "center" and source != "physical" and source != target:
            xy = xy + 0.5
        xy = self._map(xy, source, target)
        if anchor == "center" and target != "physical" and source != target:
            xy -= 0.5
        return (float(xy[0]), float(xy[1])) if xy.ndim == 1 else xy

    def indices(
        self, indices: ArrayLike, *, source: CoordinateSpace, target: Literal["local", "native"],
    ) -> tuple[int, int] | np.ndarray:
        """Find the XY pixel containing each source pixel center or physical point.

        Pixel input must be integral. A point on a shared edge belongs to the
        pixel on its right or below. The result may be outside the target image.
        """
        if target not in ("local", "native"):
            raise ValueError("indices target must be 'local' or 'native'")
        xy = _numbers(indices, "indices", integral=source != "physical")
        if xy.shape[-1:] != (2,):
            raise ValueError("indices must have shape (..., 2) in XY order")
        if source != "physical":
            xy += 0.5
        xy = np.floor(self._map(xy, source, target, rounding="cover"))
        if (xy < -(2**63)).any() or (xy >= 2**63).any():
            raise OverflowError("Indices exceed the int64 range")
        return (int(xy[0]), int(xy[1])) if xy.ndim == 1 else xy.astype(np.int64)

    def bounds(
        self, bounds: ArrayLike, *, source: CoordinateSpace, target: CoordinateSpace,
        rounding: Rounding = "cover",
    ) -> tuple[int, int, int, int] | tuple[float, float, float, float]:
        """Map half-open (y0, y1, x0, x1) edge bounds for read_region and crop.

        Pixel results round outward with "cover", inward with "inside", or to
        nearest edges with "nearest" (ties toward positive infinity). "exact"
        requires integral edges. Empty intervals stay empty, and physical results
        always retain continuous coordinates.
        """
        return self._bounds(bounds, source=source, target=target, rounding=rounding)

    def _bounds(
        self, bounds: ArrayLike, *, source: CoordinateSpace, target: CoordinateSpace,
        rounding: Rounding, extent: tuple[float, float] | None = None,
    ) -> tuple[int, int, int, int] | tuple[float, float, float, float]:
        if rounding not in ("cover", "inside", "nearest", "exact"):
            raise ValueError("rounding must be 'cover', 'inside', 'nearest', or 'exact'")
        values = _numbers(bounds, "bounds")
        if values.shape != (4,):
            raise ValueError("bounds must be (y0, y1, x0, x1)")
        y0, y1, x0, x1 = values
        if y1 < y0 or x1 < x0:
            raise ValueError("Bounds must be ordered")
        xy = self._map(np.array([[x0, y0], [x1, y1]]), source, target, rounding=rounding)
        (x0, y0), (x1, y1) = xy.tolist()
        if target == "physical":
            return y0, y1, x0, x1

        # Only reads and crops constrain the field. Check before rounding so
        # the unused part of a final cell cannot extend a crop in native space.
        if extent is not None:
            for (lo, hi), length, offset, step in zip(
                ((y0, y1), (x0, x1)), extent, self.offset_yx, self.scale_yx, strict=True,
            ):
                tol = _EPS * max(1, length, abs(offset / step))
                if lo < -tol or hi > length + tol:
                    raise ValueError("Bounds are outside the working image extent")

        def interval(lo: float, hi: float) -> tuple[int, int]:
            if rounding == "exact":
                if not lo.is_integer() or not hi.is_integer():
                    raise ValueError("Bounds do not align exactly with target pixel edges")
                return int(lo), int(hi)
            if rounding == "nearest":
                return math.floor(lo + 0.5), math.floor(hi + 0.5)
            if rounding == "inside":
                low, high = math.ceil(lo), math.floor(hi)
            else:
                low, high = math.floor(lo), math.ceil(hi)
            return low, low if lo == hi else max(low, high)

        return (*interval(y0, y1), *interval(x0, x1))
