"""Metadata-only safety assessment for TIFF reduced-resolution hierarchies.

Raster extents normally serve as a consistency check. A documented OME
compatibility recovery can establish nominal sampling, never its phase. The check is intentionally not applied to general ImageLevels or
NGFF arrays, which may describe explicitly translated or cropped grids.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .image_metadata import ImageLevel


class PyramidWarning(UserWarning):
    """A TIFF pyramid required documented recovery or native-only fallback."""


@dataclass(frozen=True, slots=True)
class PyramidIssue:
    code: str
    level: int | None
    message: str
    base_shape_yx: tuple[int, int] | None = None
    shape_yx: tuple[int, int] | None = None
    declared_downsample_yx: tuple[float, float] | None = None
    effective_downsample_yx: tuple[float, float] | None = None
    declared_pixel_size_um_yx: tuple[float, float] | None = None
    effective_pixel_size_um_yx: tuple[float, float] | None = None
    affected_plane_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        result = {"code": self.code, "level": self.level, "message": self.message}
        for name in ("base_shape_yx", "shape_yx", "declared_downsample_yx",
                     "effective_downsample_yx", "declared_pixel_size_um_yx",
                     "effective_pixel_size_um_yx"):
            value = getattr(self, name)
            if value is not None:
                result[name] = list(value)
        if self.affected_plane_count is not None:
            result["affected_plane_count"] = self.affected_plane_count
        return result


@dataclass(frozen=True, slots=True)
class PyramidAssessment:
    """One source-open verdict, serialized by the TIFF inspection report schema."""

    status: str
    stored_level_count: int
    usable_level_indices: tuple[int, ...]
    rejected_level_indices: tuple[int, ...]
    action: str
    issues: tuple[PyramidIssue, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "stored_level_count": self.stored_level_count,
            "usable_level_count": len(self.usable_level_indices),
            "usable_level_indices": list(self.usable_level_indices),
            "rejected_level_indices": list(self.rejected_level_indices),
            "action": self.action,
            "issues": [issue.to_dict() for issue in self.issues],
        }


def level_geometry_issue(base: ImageLevel, level: ImageLevel) -> PyramidIssue | None:
    """Reject a declared full-field TIFF scale that contradicts its raster extent.

    Allow one reduced pixel of floor/ceiling and sampling-phase uncertainty per
    axis, plus the existing 1e-5 TIFF calibration relative tolerance. This handles
    odd sizes and singleton axes without mistaking shape ratios for exact scales.
    """
    scale = level.downsample_yx
    if scale is None:
        return None
    mismatch = any(
        (length < native and math.isclose(step, 1.0, rel_tol=1e-5))
        or abs(length * step - native) > step + 1e-5 * max(native, length * step)
        for native, length, step in zip(base.spatial_shape, level.spatial_shape, scale, strict=True)
    )
    if not mismatch:
        return None
    return PyramidIssue(
        "inconsistent_level_geometry", level.index,
        f"Level {level.index} has YX {level.spatial_shape} and declared native sampling "
        f"step YX={scale}, inconsistent with native YX {base.spatial_shape}. "
        "Shrinking axes require non-unit sampling; full-field extents must agree "
        "within one reduced pixel of rounding. Reduced resolution tags may "
        "have been copied from level zero; the sampling transform will not be guessed.",
        base_shape_yx=base.spatial_shape, shape_yx=level.spatial_shape,
        declared_downsample_yx=scale,
    )


def assess_levels(
    levels: tuple[ImageLevel, ...], *, stored_level_count: int,
    rejected_issues: tuple[PyramidIssue, ...] = (),
    recovered_issues: tuple[PyramidIssue, ...] = (),
) -> PyramidAssessment:
    """Describe the usable level inventory after native and reduced validation."""
    if rejected_issues:
        return PyramidAssessment(
            "unsafe", stored_level_count, (0,), tuple(range(1, stored_level_count)),
            "native_only", rejected_issues,
        )
    if recovered_issues:
        return PyramidAssessment(
            "recovered", stored_level_count, tuple(level.index for level in levels), (),
            "recover_bioformats", recovered_issues,
        )
    unknown = tuple(
        PyramidIssue(
            "unknown_level_geometry", level.index,
            f"Level {level.index} has incomplete sampling scale or offset metadata. "
            "Level-local pixel reads are usable; a complete mapping to native "
            "coordinates is not established.",
            base_shape_yx=levels[0].spatial_shape, shape_yx=level.spatial_shape,
            declared_downsample_yx=level.downsample_yx,
        )
        for level in levels[1:]
        if level.downsample_yx is None or level.offset_yx is None
    )
    status = ("not_pyramidal" if stored_level_count == 1 else
              "unknown" if unknown else "consistent")
    return PyramidAssessment(
        status, stored_level_count, tuple(level.index for level in levels), (), "none", unknown,
    )
