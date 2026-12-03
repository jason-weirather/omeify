"""Validate OME pyramid headers across the complete mapped Z/T observation.

The source publishes one level inventory for every borrowed plane. Checking only
its initially selected Z/T plane would let a different plane reuse contradictory
calibration or SubIFD geometry. This scan reads headers, never raster payloads,
and retains only one physical plane and a calibration reference at a time.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from ..image_metadata import ImageLevel
from ..pixel_size import PixelSize, pixel_size_from_tiff_resolution
from ..pyramid import level_geometry_issue
from ..tiff import validate_rgb_page

if TYPE_CHECKING:
    from .ome import OMESource


def validate_ome_level(
    source: OMESource,
    level: ImageLevel,
    *,
    base_level: ImageLevel,
    dtype: np.dtype,
    samples_per_pixel: int,
    require_reduced_hierarchy: bool = False,
    recover_copied_resolution: bool = False,
) -> tuple[int, PixelSize | None]:
    """Require every mapped plane to support this advertised TIFF level.

    Missing per-plane TIFF calibration may inherit a declared level value. Any
    explicit value must agree with that value and the full-field level geometry.
    Without a selected calibration, compare independent declarations without
    promoting them into a new transform. Base OME XY metadata remains authoritative:
    TIFF fallback is considered only when both OME measurements are absent.

    Errors identify the physical IFD and level. The caller may quarantine errors
    isolated to reduced levels; errors at level zero must remain fatal.
    ``require_reduced_hierarchy`` additionally validates the proof needed for
    exact-grid inference: every mapped parent must link the complete pyramid,
    and every selected child must be marked as reduced. An inferred transform
    must not replace an independent calibration that cannot be related to base.
    The Bio-Formats recovery caller supplies an independently inferred nominal
    level. Only complete copied native tag pairs may be disregarded, and only
    after checking their mapped native plane against the common base calibration.
    Return the count and first example of discarded pairs (otherwise zero/None).
    """
    mapping = source._plane_map
    tiff = source._tiff
    if mapping is None or tiff is None:
        raise RuntimeError("OME source must be loaded before validating plane headers")

    dtype = np.dtype(dtype).newbyteorder("=")
    pixels = mapping.pixels
    check_calibration = level.index != 0 or (
        pixels.get("PhysicalSizeX") is None and pixels.get("PhysicalSizeY") is None
    )
    reference_size = level.pixel_size
    base_size = base_level.pixel_size
    if base_size is not None and level.index:
        base_size = base_size.converted_to("µm")
    copied_count = 0
    first_copied_size = None
    reference_profile = None
    if samples_per_pixel == 3:
        native = tiff.pages[mapping.physical(0)].aspage()
        reference_profile = None if native.iccprofile is None else bytes(native.iccprofile)

    for ordinal in range(mapping.count):
        ifd = mapping.physical(ordinal)
        native = tiff.pages[ifd].aspage()
        context = f"OME series {source.series_index}, level {level.index}, base IFD {ifd}"
        if native.is_reduced:
            raise ValueError(f"{context}: native plane is marked as a reduced IFD")
        page = native
        if level.index:
            if native.subifds is None or len(native.subifds) < level.index:
                raise ValueError(f"{context}: mapped plane has no matching SubIFD")
            if require_reduced_hierarchy and len(native.subifds) != len(source.native_levels) - 1:
                raise ValueError(f"{context}: incomplete direct SubIFD hierarchy for inference")
            offset = int(native.subifds[level.index - 1])
            if offset <= 0:
                raise ValueError(f"{context}: mapped plane has an invalid SubIFD offset")
            child = native.pages[level.index - 1]
            if child is None:
                raise ValueError(f"{context}: mapped plane has no readable SubIFD header")
            page = child.aspage()
            if int(page.offset) != offset:
                raise ValueError(f"{context}: SubIFD does not match its parent linkage")
            if require_reduced_hierarchy and not page.is_reduced:
                raise ValueError(f"{context}: missing reduced-image flag required for inference")

        if (int(page.imagelength), int(page.imagewidth)) != level.spatial_shape:
            raise ValueError(f"{context}: plane geometry disagrees with the advertised level")
        if np.dtype(page.dtype).newbyteorder("=") != dtype:
            raise TypeError(f"{context}: plane dtype differs from the native image")
        if int(page.samplesperpixel) != samples_per_pixel:
            raise ValueError(f"{context}: plane samples differ from the native image")
        if samples_per_pixel == 3:
            validate_rgb_page(page, context=context)
            profile = None if page.iccprofile is None else bytes(page.iccprofile)
            if profile != reference_profile:
                raise ValueError(f"{context}: RGB ICC profile differs from the native image")

        if not check_calibration:
            continue
        size = pixel_size_from_tiff_resolution(page)
        if recover_copied_resolution:
            # Use actual mapped IFD headers, never a tifffile frame's keyframe.
            # This additional check is limited to the known writer workaround:
            # ordinary readers still honor authoritative base OME calibration.
            native_size = pixel_size_from_tiff_resolution(native)
            if base_size is None or native_size is None or not _same_size(native_size, base_size):
                raise ValueError(f"{context}: native TIFF calibration does not support recovery")
            if size is not None and _same_size(size, native_size) and _same_size(size, base_size):
                copied_count += 1
                if first_copied_size is None:
                    first_copied_size = size.converted_to("µm")
                continue
            if size is None:
                # Only genuinely absent or explicitly nonphysical pairs are
                # missing. Do not conceal a partial or malformed declaration.
                from omeify._calibration import tiff_calibration

                tags = tiff_calibration(page)
                issues = (tags["x"]["issue"], tags["y"]["issue"])
                if issues not in (("missing_tag", "missing_tag"),
                                  ("nonphysical_unit", "nonphysical_unit")):
                    raise ValueError(f"{context}: incomplete or invalid TIFF calibration")
        if size is None:
            continue
        if require_reduced_hierarchy and level.index and base_size is None:
            raise ValueError(
                f"{context}: reduced calibration cannot be related to an unknown base",
            )
        if reference_size is not None:
            if not _same_size(size, reference_size):
                raise ValueError(
                    f"{context}: explicit TIFF calibration differs across mapped planes",
                )
        else:
            reference_size = size

        if level.index and base_size is not None:
            actual = size.converted_to("µm")
            calibrated = replace(
                level, pixel_size=size,
                downsample_yx=(actual.y / base_size.y, actual.x / base_size.x),
            )
            issue = level_geometry_issue(base_level, calibrated)
            if issue is not None:
                raise ValueError(f"{context}: {issue.message}")
    return copied_count, first_copied_size


def _same_size(a: PixelSize, b: PixelSize) -> bool:
    a = a.converted_to(b.unit)
    return all(math.isclose(x, y, rel_tol=1e-5, abs_tol=0)
               for x, y in ((a.x, b.x), (a.y, b.y)))
