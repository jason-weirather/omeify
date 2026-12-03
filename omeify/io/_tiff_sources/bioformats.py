"""Read-side compatibility for Bio-Formats' copied native TIFF resolution tags.

See https://github.com/ome/bioformats/issues/4525. Do not use this policy for
writing, unrelated TIFFs, or a source with authoritative Omeify geometry.
"""
from __future__ import annotations

import re
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from ..image_metadata import ImageLevel
from ..pyramid import PyramidIssue, level_geometry_issue
from .pyramid_planes import validate_ome_level

if TYPE_CHECKING:
    from .ome import OMESource


# FormatTools.CREATOR in 6.12.0, 8.5.0 and 9.0.0-rc5 is
# "OME Bio-Formats " + VERSION. Accept spelling/case variations without
# matching arbitrary prose or a different writer merely mentioning Bio-Formats.
_CREATOR = re.compile(r"(?:OME\s+)?Bio[-\s]?Formats(?:\s+v?\d[^\r\n]*)?", re.IGNORECASE)


def is_bioformats_creator(creator: str | None) -> bool:
    return creator is not None and _CREATOR.fullmatch(creator.strip()) is not None


def _floor_root(value: int, power: int) -> int:
    """Exact integer root without floating-point rounding or a candidate scan."""
    if power == 1:
        return value
    low, high = 0, 1 << ((value.bit_length() + power - 1) // power)
    while high - low > 1:
        mid = (low + high) // 2
        if mid**power <= value:
            low = mid
        else:
            high = mid
    return low


def _rounded_integer_step(shapes: tuple[tuple[int, int], ...]) -> int:
    """Unique constant isotropic integer step consistent with the full hierarchy.

    For a native length n, reduced length m and integer factor f, floor or
    ceiling of n/f equals m exactly when (m-1)*f < n < (m+1)*f.
    Intersect the integer bounds for both adjacent and base-relative levels;
    a singleton axis supplies no upper bound. Do not round a shape ratio or
    select a favorite factor from an ambiguous interval.
    """
    low, high = 2, None
    for index, (previous, current) in enumerate(zip(shapes, shapes[1:]), start=1):
        if previous == current or any(m > n for n, m in zip(previous, current)):
            raise ValueError("pyramid does not shrink at every level")
        for origin, power in ((previous, 1), (shapes[0], index)):
            for n, m in zip(origin, current, strict=True):
                # f**power > n/(m+1); upper bound is strict too.
                low = max(low, _floor_root(n // (m + 1), power) + 1)
                if m > 1:
                    bound = _floor_root((n - 1) // (m - 1), power)
                    high = bound if high is None else min(high, bound)
        if high is not None and low > high:
            raise ValueError("no constant isotropic integer reduction fits all levels")
    if high != low:
        raise ValueError("constant integer reduction is ambiguous")
    return low


def recover_bioformats_levels(
    source: OMESource, base: ImageLevel, channels: int,
) -> tuple[tuple[ImageLevel, ...], tuple[PyramidIssue, ...]]:
    """Recover a quarantined hierarchy, all-or-nothing, with metadata-only checks.

    Caller has validated native planes and established the writer identity and
    absence of authoritative geometry. All C/Z/T headers must support the same
    inferred nominal grid. Return descriptors only after the entire hierarchy
    passes, with evidence of at least one actual copied calibration pair.
    """
    if base.pixel_size is None:
        raise ValueError("native physical calibration is unavailable")
    base_um = base.pixel_size.converted_to("µm")
    dtype = np.dtype(source.native_levels[0].dtype).newbyteorder("=")
    # Reuse the ordinary layout/dtype/sample checks; defer calibration alone to
    # the source-wide validation below so even mixed per-plane tags are checked.
    raw = (base, *(source._describe_level(
        index, base.axes, channels, base.pixel_size, dtype, read_calibration=False,
    ) for index in range(1, len(source.native_levels))))
    step = _rounded_integer_step(tuple(level.spatial_shape for level in raw))
    levels = [base]
    issues = []
    total_copied = 0
    for item in raw[1:]:
        factor = step**item.index
        level = replace(item, pixel_size=base.pixel_size.scaled(factor),
                        downsample_yx=(float(factor),) * 2, offset_yx=None)
        issue = level_geometry_issue(base, level)
        if issue is not None:
            raise ValueError(issue.message)
        count, copied = validate_ome_level(
            source, level, base_level=base, dtype=dtype,
            samples_per_pixel=3 if base.axes == "YXS" else 1,
            require_reduced_hierarchy=True, recover_copied_resolution=True,
        )
        total_copied += count
        size = level.pixel_size.converted_to("µm")
        message = (f"Bio-Formats copied native TIFF resolution tags on {count} mapped plane(s) "
                   "(ome/bioformats#4525); disregarded for reading only. " if count else "")
        message += (f"Using nominal {factor}x sampling from a unique constant {step}x "
                    "SubIFD hierarchy; independent calibration must agree, phase is unknown.")
        issues.append(PyramidIssue(
            "bioformats_copied_resolution" if count else "bioformats_nominal_sampling",
            level.index, message, base_shape_yx=base.spatial_shape,
            shape_yx=level.spatial_shape,
            declared_downsample_yx=(copied.y / base_um.y, copied.x / base_um.x) if copied else None,
            effective_downsample_yx=level.downsample_yx,
            declared_pixel_size_um_yx=(copied.y, copied.x) if copied else None,
            effective_pixel_size_um_yx=(size.y, size.x), affected_plane_count=count,
        ))
        levels.append(level)
    if not total_copied:
        raise ValueError("no copied native TIFF resolution pairs found")
    return tuple(levels), tuple(issues)
