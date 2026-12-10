"""Generic RGB TIFF/BigTIFF reader using the shared regional TIFF backend."""

from __future__ import annotations

from pathlib import Path

from .._calibration import tiff_calibration
from ._tiff_sources.rgb import TiffRGBSource, _resolution_unit_value
from .base import RGBImage
from .file_image import FileImage
from .pixel_size import PixelSize
from .read_cache import DEFAULT_CACHE_BYTES


class TiffRGBReader(FileImage, RGBImage):
    """One uint8 RGB page; calibration uses explicit physical TIFF tags only.

    ImageDescription is not a calibration source. Missing or invalid X/Y tags
    leave pixel_size unknown unless the caller supplies an explicit override.
    """

    input_type_description = "Generic RGB TIFF"

    def __init__(
        self, path: str | Path, *, series: int = 0,
        pixel_size: PixelSize | None = None, cache_bytes: int = DEFAULT_CACHE_BYTES,
    ) -> None:
        super().__init__(TiffRGBSource(
            path, series=series, pixel_size=pixel_size, cache_bytes=cache_bytes,
        ))

    @property
    def tiff_resolution_tags(self) -> dict[str, object]:
        """Detached raw numeric tag evidence; missing/unreadable values are None."""
        self._ensure_open()
        page = self._file_source.native_levels[0].pages[0]
        evidence = tiff_calibration(page)
        # Retain declarations only, not inspection's default-inch interpretation.
        return {
            "XResolution": evidence["x"]["rational"],
            "YResolution": evidence["y"]["rational"],
            "ResolutionUnit": _resolution_unit_value(page),
        }
