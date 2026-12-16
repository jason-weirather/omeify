"""Explicit single-plane RGB TIFF input, interpreted from standard TIFF tags."""

from __future__ import annotations

from numbers import Integral
from pathlib import Path

import numpy as np
import tifffile

from ..._calibration import tiff_calibration
from ..image_metadata import ImageMetadata
from ..pixel_size import PixelSize, pixel_size_from_tiff_resolution
from ..read_cache import DEFAULT_CACHE_BYTES
from ..tiff import validate_rgb_page
from .base import TiffSource


def _resolution_unit_value(page: tifffile.TiffPage) -> int | None:
    """Return only a stored integer unit code, without coercing malformed tags."""
    try:
        value = page.tags["ResolutionUnit"].value
    except Exception:
        return None
    return int(value) if isinstance(value, Integral) and not isinstance(value, bool) else None


def _resolution_tags(page: tifffile.TiffPage) -> dict[str, object]:
    """Report the stored tags without inferring an absent unit or copying vendor text."""
    evidence = tiff_calibration(page)
    return {
        "XResolution": evidence["x"]["rational"],
        "YResolution": evidence["y"]["rational"],
        "ResolutionUnit": _resolution_unit_value(page),
    }


class TiffRGBSource(TiffSource):
    _input_format = "tiff"

    def __init__(
        self, path: str | Path, *, series: int = 0,
        pixel_size: PixelSize | None = None, cache_bytes: int = DEFAULT_CACHE_BYTES,
    ) -> None:
        super().__init__(path, series=series, cache_bytes=cache_bytes)
        if pixel_size is not None and not isinstance(pixel_size, PixelSize):
            raise TypeError("pixel_size must be PixelSize")
        self.pixel_size_override = pixel_size

    def _load_file(self, tiff: tifffile.TiffFile) -> None:
        if self.series_index != 0:
            raise IndexError("TiffRGBReader supports one RGB image; series must be 0")
        if len(tiff.pages) != 1:
            raise ValueError("TiffRGBReader requires exactly one top-level TIFF page")
        page = tiff.pages.first
        if page.subifds:
            raise ValueError("TiffRGBReader requires a single TIFF page without SubIFDs")
        validate_rgb_page(page, context="TiffRGBReader input")
        if np.dtype(page.dtype) != np.dtype("uint8"):
            raise TypeError(f"TiffRGBReader requires uint8 RGB pixels, found {page.dtype}")
        shape = (int(page.imagelength), int(page.imagewidth), 3)
        if int(page.imagedepth) != 1 or page.axes != "YXS" or tuple(page.shape) != shape:
            raise ValueError("TiffRGBReader requires one two-dimensional YXS RGB plane")
        orientation = page.tags.get("Orientation")
        if orientation is not None and int(orientation.value) != 1:
            raise ValueError("TiffRGBReader requires TOPLEFT Orientation (1) or an absent tag")

        # Deliberately avoid tiff.series: vendor descriptions, shaped JSON, or
        # OME text must not reinterpret this explicitly selected storage profile.
        self._series = tifffile.TiffPageSeries(
            [page], shape=shape, dtype=page.dtype, axes="YXS", parent=tiff,
            kind="tiff_rgb",
        )

    def _describe(self) -> ImageMetadata:
        page = self.native_levels[0].pages[0]
        size = self.pixel_size_override
        if size is None and _resolution_unit_value(page) is not None:
            size = pixel_size_from_tiff_resolution(page)
        # Unknown calibration is allowed at read time. Conversion can then apply
        # an explicit override before the writer requires physical X/Y spacing.
        levels = self._levels("YXS", 1, size)
        return ImageMetadata(
            axes="YXS", shape=levels[0].shape, dtype=page.dtype, image_type="rgb",
            channel_names=("RGB",), pixel_size=size, levels=levels,
            icc_profile=None if page.iccprofile is None else bytes(page.iccprofile),
        )

    def series_names(self) -> tuple[None]:
        if self._tiff is None:
            raise RuntimeError("TIFF source is not open")
        return (None,)
