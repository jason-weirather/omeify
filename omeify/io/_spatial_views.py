"""Plan working rasters without reading pixels or renumbering the source pyramid.

A plan maps straight to the decoder, even through a chain of borrowed views.
The private provider has one local level so existing region validation applies
unchanged. Its public Image retains the observation's full source descriptors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np

from ._resampling import resample_region
from .image_metadata import ImageLevel, integer
from .image_views import BorrowedSource, calibrated_levels
from .pixel_size import PixelSize
from .spatial import SpatialTransform, _snap

if TYPE_CHECKING:
    from .base import Image

_Pair = tuple[float, float]
_Bounds = tuple[int, int, int, int]


def _shift(origin: _Pair | None, size: PixelSize | None, dy: float, dx: float) -> _Pair | None:
    if origin is None or (dy == 0 and dx == 0):
        return origin
    if size is None:
        raise ValueError("Moving an anchored image requires physical pixel calibration")
    um = size.converted_to("µm")
    return origin[0] + dy * um.y, origin[1] + dx * um.x


def _raster(
    level: ImageLevel, shape: tuple[int, int], size: PixelSize | None, origin: _Pair | None,
) -> ImageLevel:
    dims = list(level.shape)
    dims[level.axes.index("Y")], dims[level.axes.index("X")] = shape
    return ImageLevel(0, level.axes, tuple(dims), size, origin_yx=origin)


def _positive(value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError("scale must be a number or a (Y, X) pair")
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Resampling requires positive finite scales")
    return float(value)


def _target(
    extent: _Pair, current: PixelSize | None, *, pixel_size: PixelSize | None,
    scale: float | _Pair | None, spatial_shape: tuple[int, int] | None,
) -> tuple[_Pair, _Pair, PixelSize | None]:
    """Calculate output step and unrounded pixel extent relative to the current grid."""
    if sum(v is not None for v in (pixel_size, scale, spatial_shape)) != 1:
        raise ValueError("Provide exactly one of pixel_size, scale or spatial_shape")
    if pixel_size is not None:
        if not isinstance(pixel_size, PixelSize):
            raise TypeError("pixel_size must be a PixelSize")
        if current is None:
            raise ValueError("Missing calibration. Use image.with_metadata(pixel_size=...) first.")
        target = pixel_size.converted_to(current.unit)
        sy, sx = target.y / current.y, target.x / current.x
    elif spatial_shape is not None:
        height, width = spatial_shape
        sy = extent[0] / integer(height, "height", minimum=1)
        sx = extent[1] / integer(width, "width", minimum=1)
    else:
        y, x = (scale, scale) if isinstance(scale, Real) else scale
        sy, sx = 1 / _positive(y), 1 / _positive(x)
    step = _positive(sy), _positive(sx)
    if pixel_size is None and current is not None:
        pixel_size = current.scaled(sx, sy)
    size = _positive(extent[0] / sy), _positive(extent[1] / sx)
    if max(size) >= 2**63:
        raise ValueError("Target raster exceeds the supported pixel index range")
    return step, tuple(_snap(v) or v for v in size), pixel_size


@dataclass(frozen=True, slots=True)
class _Sampling:
    """Output edges expressed in a particular stored grid, with decoder limits."""

    level: int
    scale: _Pair
    anchor: _Pair
    limits: tuple[float, float, float, float]
    start: tuple[int, int] = (0, 0)

    @property
    def offset(self) -> _Pair:
        """Crop origin in decoder pixels. Keep the original phase for actual reads."""
        return tuple(_snap(a + b * s) for a, b, s in zip(
            self.anchor, self.start, self.scale, strict=True,
        ))

    def window(self, extent: _Pair, stored_extent: _Pair) -> _Bounds | None:
        """Return an exact stored subarray, or None if any boundary cuts a pixel."""
        y, x = self.offset
        y1 = _snap(y + extent[0] * self.scale[0])
        x1 = _snap(x + extent[1] * self.scale[1])
        # A last stored cell can be partial at the edge of an odd native raster.
        if y1 == stored_extent[0]:
            y1 = math.ceil(y1)
        if x1 == stored_extent[1]:
            x1 = math.ceil(x1)
        edges = (y, y1, x, x1)
        if not all(v == int(v) for v in edges):
            return None
        return tuple(int(v) for v in edges)


@dataclass(frozen=True, slots=True)
class _Plan:
    root: Image
    levels: tuple[ImageLevel, ...]
    raster: ImageLevel
    sampling: _Sampling
    # In working pixels. Do not promote a partially covered last pixel to a
    # larger field when the user changes resolution again.
    extent: _Pair
    cropped: bool = False
    interpolation: str | None = None

    @property
    def source_level(self) -> int:
        return self.sampling.level

    @property
    def transform(self) -> SpatialTransform:
        base = self.levels[0]
        stored = self.levels[self.source_level]
        scale, offset = stored.downsample_yx, stored.offset_yx
        if scale is not None:
            if offset is not None:
                offset = tuple(_snap(o + s * d) for o, s, d in zip(
                    offset, scale, self.sampling.offset, strict=True,
                ))
            scale = tuple(_snap(s * r) or s * r for s, r in zip(
                scale, self.sampling.scale, strict=True,
            ))
        elif self.sampling.offset != (0, 0):
            offset = None
        return SpatialTransform(base.spatial_shape, base.pixel_size, scale, offset)

    def _source(self, level: int) -> ImageLevel:
        level = integer(level, "level")
        if level >= len(self.levels):
            raise IndexError(f"Pyramid level {level} is unavailable")
        return self.levels[level]

    def _stored_extent(self, level: ImageLevel) -> _Pair:
        """Account for a partial last cell only where the declared map proves it."""
        shape = level.spatial_shape
        if level.downsample_yx is None or level.offset_yx is None:
            return shape
        extent = []
        for length, size, offset, step in zip(
            shape, self.levels[0].spatial_shape, level.offset_yx, level.downsample_yx, strict=True,
        ):
            end = _snap((size - offset) / step)
            extent.append(end if offset == 0 and length - 1 < end < length else length)
        return tuple(extent)

    def _mapping(self, level: ImageLevel) -> _Sampling | None:
        """Map this field to a decoder grid, rejecting unknown or insufficient coverage."""
        h, w = level.spatial_shape
        if level.index == self.source_level:
            scale, offset = self.sampling.scale, self.sampling.offset
        else:
            transform = self.transform
            step, start = level.downsample_yx, level.offset_yx
            if (step is None or start is None or transform.scale_yx is None
                    or transform.offset_yx is None):
                return None
            scale = tuple(s / t for s, t in zip(transform.scale_yx, step, strict=True))
            offset = tuple(_snap((o - b) / t) for o, b, t in zip(
                transform.offset_yx, start, step, strict=True,
            ))
        y, x = offset
        end_y = _snap(y + self.extent[0] * scale[0])
        end_x = _snap(x + self.extent[1] * scale[1])
        if y < 0 or x < 0 or end_y > h or end_x > w:
            return None
        # A fractional crop can touch part of a native sample. Never borrow a
        # coarser prefiltered sample straddling the boundary of a native crop.
        limits = (y, end_y, x, end_x)
        mapping = _Sampling(level.index, scale, offset, limits)
        if (self.cropped and level.index != 0
                and level.downsample_yx is not None and level.offset_yx is not None
                and mapping.window(self.extent, self._stored_extent(level)) is None):
            return None
        return mapping

    def at_level(self, index: int) -> _Plan:
        level = self._source(index)
        h, w = level.spatial_shape
        bounds = (0, h, 0, w)
        extent = self._stored_extent(level)
        if self.cropped:
            mapping = self._mapping(level)
            window = mapping.window(self.extent, extent) if mapping else None
            if window is None:
                raise ValueError(
                    "Cropped bounds must align exactly with known edges of the requested level"
                )
            bounds = window
            extent = tuple(_snap(d * s) for d, s in zip(
                self.extent, mapping.scale, strict=True,
            ))
        y, bottom, x, right = bounds
        shape = (bottom - y, right - x)
        # Downstream physical geometry must agree with the edge map. A
        # vendor's separately rounded reduced spacing can otherwise produce an
        # extra row or column on returning to the native grid.
        base = self.levels[0]
        size, origin = level.pixel_size, level.origin_yx
        if base.pixel_size is not None and level.downsample_yx is not None and index != 0:
            sy, sx = level.downsample_yx
            size = base.pixel_size.scaled(sx, sy)
            if origin is None and level.offset_yx is not None:
                dy, dx = level.offset_yx
                origin = _shift(
                    base.origin_yx, base.pixel_size, dy + (sy - 1) / 2, dx + (sx - 1) / 2,
                )
        origin = _shift(origin, size, y, x)
        return _Plan(
            self.root, self.levels, _raster(level, shape, size, origin),
            _Sampling(level.index, (1., 1.), (y, x), bounds), extent, self.cropped,
        )

    def crop(self, bounds: _Bounds) -> _Plan:
        y, bottom, x, right = bounds
        h, w = self.raster.spatial_shape
        if not (0 <= y < bottom <= h and 0 <= x < right <= w):
            raise ValueError("Crop must be a nonempty, in-bounds working rectangle")
        shape = (bottom - y, right - x)
        extent = (min(bottom, self.extent[0]) - y, min(right, self.extent[1]) - x)
        raster = self.raster
        origin = _shift(raster.origin_yx, raster.pixel_size, y, x)
        start = self.sampling.start[0] + y, self.sampling.start[1] + x
        # Preserve the parent's interpolation support for an exact slice.
        # A subsequent resample computes fresh limits from the smaller field.
        return replace(
            self, raster=_raster(raster, shape, raster.pixel_size, origin),
            sampling=replace(self.sampling, start=start), extent=extent, cropped=True,
        )

    def _choose(self, step: _Pair, source_level: int | None, allow_upscale: bool) -> _Sampling:
        levels = self.levels if source_level is None else (self._source(source_level),)
        candidates = []
        for level in levels:
            mapping = self._mapping(level)
            if mapping is None:
                continue
            ratio = tuple(_snap(s * t) or s * t for s, t in zip(mapping.scale, step, strict=True))
            candidates.append(replace(mapping, scale=ratio))
        if not candidates:
            raise ValueError("No source level has known alignment and covers the requested field")
        # Minimize source samples while meeting the target on both axes. If
        # enlargement is unavoidable use the finest accessible source.
        sufficient = [item for item in candidates if min(item.scale) >= 1]
        if sufficient:
            return min(sufficient, key=lambda item: math.prod(item.scale))
        if not allow_upscale:
            raise ValueError("Requested resolution requires upsampling with allow_upscale=False")
        return max(candidates, key=lambda item: math.prod(item.scale))

    def resample(
        self, *, pixel_size: PixelSize | None, scale: float | _Pair | None,
        spatial_shape: tuple[int, int] | None, interpolation: str, allow_upscale: bool,
        source_level: int | None, labels: bool,
    ) -> _Plan:
        if not isinstance(allow_upscale, bool):
            raise TypeError("allow_upscale must be a boolean")
        if interpolation not in ("auto", "area", "bilinear", "nearest"):
            raise ValueError("interpolation must be auto, area, bilinear or nearest")
        if labels and interpolation not in ("auto", "nearest"):
            raise ValueError("Label images require nearest interpolation")
        step, extent, size = _target(
            self.extent, self.raster.pixel_size, pixel_size=pixel_size, scale=scale,
            spatial_shape=spatial_shape,
        )
        # A nearest pyramid discards IDs. Even if a reduced grid covers the
        # whole field (e.g. odd dimensions), its samples need not be those at
        # the requested centers. Older OME-TIFFs may also lack sampling phase.
        if (labels and source_level is None and self.source_level == 0
                and self.root.input_format == "ome_tiff"):
            source_level = 0
        sampling = self._choose(step, source_level, allow_upscale)
        origin = _shift(
            self.raster.origin_yx, self.raster.pixel_size, (step[0] - 1) / 2, (step[1] - 1) / 2,
        )
        shape = (math.ceil(extent[0]), math.ceil(extent[1]))
        return replace(
            self, raster=_raster(self.raster, shape, size, origin),
            sampling=sampling, extent=extent, interpolation="nearest" if labels else interpolation,
        )


def plan_for(image: Image) -> _Plan:
    image._ensure_open()
    if isinstance(image._source, SpatialSource):
        return image._source.plan
    levels = image._metadata.levels
    base = levels[0]
    h, w = base.spatial_shape
    sampling = _Sampling(0, (1., 1.), (0., 0.), (0, h, 0, w))
    return _Plan(image, levels, base, sampling, (h, w))


class SpatialSource(BorrowedSource):
    """Borrow the parent session and decode only once at the final working grid."""

    def __init__(self, image: Image, plan: _Plan, **overrides) -> None:
        raster = plan.raster
        metadata = replace(
            image._metadata, shape=raster.shape, pixel_size=raster.pixel_size, levels=(raster,),
            **overrides,
        )
        super().__init__(metadata, (image,))
        self._source_selection = image.source_selection
        self.plan = plan
        self.transform = plan.transform

    def with_metadata(
        self, image: Image, *, channel_names, pixel_size: PixelSize | None,
        icc_profile: bytes | None, origin_yx: _Pair | None,
    ) -> SpatialSource:
        """Keep geometry attached even when recalibrating the working grid."""
        plan = self.plan
        if pixel_size is not None or origin_yx is not None:
            raster, = calibrated_levels((plan.raster,), pixel_size, origin_yx)
            transform = plan.transform
            levels = plan.levels
            step, offset = transform.scale_yx, transform.offset_yx
            if step is None:
                raise ValueError("Cannot propagate calibration with unknown native scale")
            size = raster.pixel_size.scaled(1 / step[1], 1 / step[0])
            origin = None
            if raster.origin_yx is not None:
                if offset is None:
                    raise ValueError("Cannot propagate an origin with unknown alignment")
                origin = _shift(
                    raster.origin_yx, size, -offset[0] - (step[0] - 1) / 2,
                    -offset[1] - (step[1] - 1) / 2,
                )
            plan = replace(plan, raster=raster, levels=calibrated_levels(levels, size, origin))
        return SpatialSource(
            image, plan,
            channel_names=image.channel_names if channel_names is None else channel_names,
            icc_profile=image.icc_profile if icc_profile is None else icc_profile,
        )

    def _read_region(
        self, y0: int, y1: int, x0: int, x1: int, *, level: int, channels: tuple[int, ...],
    ) -> np.ndarray:
        plan = self.plan
        sampling = plan.sampling
        y, x = sampling.offset
        if sampling.scale == (1, 1) and int(y) == y and int(x) == x:
            return plan.root.read_region(
                y0 + int(y), y1 + int(y), x0 + int(x), x1 + int(x),
                level=sampling.level, channels=channels,
            )
        dy, dx = sampling.start
        return resample_region(
            plan.root, bounds=(y0 + dy, y1 + dy, x0 + dx, x1 + dx),
            channels=channels, level=sampling.level,
            scale_yx=sampling.scale, offset_yx=sampling.anchor, limits=sampling.limits,
            interpolation=plan.interpolation,
        )
