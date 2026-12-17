"""TIFF and BigTIFF observations with no required vendor profile."""
from __future__ import annotations

from pathlib import Path

import tifffile

from ._tiff_sources.base import TiffSource
from ._tiff_sources.rgb import _resolution_tags, _resolution_unit_value
from .base import MultichannelImage
from .file_image import FileImage
from .image_metadata import ImageMetadata
from .pixel_size import consistent_tiff_resolution_pixel_size, pixel_size_from_tiff_resolution
from .read_cache import DEFAULT_CACHE_BYTES


def _page_series(page: tifffile.TiffPage) -> tifffile.TiffPageSeries:
    """Only linked, explicitly reduced SubIFDs belong to an anonymous page."""
    series = tifffile.TiffPageSeries([page])
    if page.subifds:
        series.levels.extend(
            tifffile.TiffPageSeries([child]) for child in page.pages if child.is_reduced
        )
    return series


def _declared_series(tiff: tifffile.TiffFile) -> list[tifffile.TiffPageSeries] | None:
    """Retain declared axes. Anonymous page sequences have no channel meaning."""
    if not (tiff.is_shaped or tiff.is_imagej):
        # Generic tifffile series can group independent IFDs by raster dimensions.
        return None
    result = []
    for series in tiff.series:
        if series.is_truncated:
            raise ValueError("Plain TIFF requires a physical IFD for every plane")
        if series.axes in {"QYX", "IYX", "QYXS", "IYXS"}:
            result.extend(_page_series(page.aspage()) for page in series.pages)
        else:
            result.append(series)
    return result


class _PlainTiffSource(TiffSource):
    _input_format = "tiff"
    _auto_detected = False

    def _load_file(self, tiff: tifffile.TiffFile) -> None:
        if self._auto_detected:
            # A plain reader can otherwise silently flatten an OME or vendor
            # replacement into independent pages. Check the actual open handle.
            from .resolution import _tiff_format

            detected = _tiff_format(tiff)
            if detected != "tiff":
                raise ValueError(
                    f"Input format changed from tiff to {detected}. Construct a new reader."
                )
        declared = _declared_series(tiff)
        if declared is None:
            self._names = (None,) * len(tiff.pages)
        else:
            self._names = tuple(series.name or None for series in declared)
        if self.series_index >= len(self._names):
            raise IndexError(f"Plain TIFF series {self.series_index} is unavailable")
        self._series = (_page_series(tiff.pages[self.series_index].aspage())
                        if declared is None else declared[self.series_index])

    def series_names(self) -> tuple[str | None, ...]:
        return self._names

    def _level_pages(self, level: int) -> list[tifffile.TiffPage]:
        pages = super()._level_pages(level)
        for page in pages:
            if page.tags.valueof("Orientation", 1) != 1 or page.imagedepth != 1:
                raise ValueError("Plain TIFF requires two-dimensional TOPLEFT pages")
            if level and not page.is_reduced:
                raise ValueError("Plain TIFF pyramid pages must be marked reduced")
            if self.native_levels[0].axes != "YXS" and (
                page.photometric != tifffile.PHOTOMETRIC.MINISBLACK or page.extrasamples
            ):
                raise ValueError("Plain TIFF intensity pages must be MINISBLACK without extras")
        return pages

    def _describe(self) -> ImageMetadata:
        native = self.native_levels[0]
        axes = native.axes
        if axes not in {"YX", "CYX", "YXS"}:
            raise ValueError(f"Plain TIFF supports YX, CYX or YXS, found {axes!r}")
        count = native.shape[0] if axes == "CYX" else 1
        pages = self._level_pages(0)
        size = consistent_tiff_resolution_pixel_size(
            [page for page in pages if _resolution_unit_value(page) is not None]
        )
        levels = self._levels(axes, count, size)
        if levels[0].shape != native.shape:
            raise ValueError("Plain TIFF axes and shape disagree with physical pages")
        rgb = axes == "YXS"
        return ImageMetadata(
            axes=axes, shape=native.shape, dtype=native.dtype, levels=levels,
            image_type="rgb" if rgb else "multichannel", pixel_size=size,
            icc_profile=pages[0].iccprofile if rgb else None,
        )


class PlainTiffReader(FileImage, MultichannelImage):
    """One tagged RGB or MINISBLACK image, with regional access to strips or tiles.

    Anonymous top-level IFDs are independent series in file order. A declared
    CYX series groups scalar pages as channels. Missing calibration stays unknown.
    """

    input_format_description = "Plain TIFF"

    def __init__(
        self, path: str | Path, *, series: int = 0, cache_bytes: int = DEFAULT_CACHE_BYTES,
    ) -> None:
        super().__init__(_PlainTiffSource(path, series=series, cache_bytes=cache_bytes))

    @property
    def tiff_resolution_tags(self) -> dict[str, object]:
        """Raw numeric evidence for the selected image's full-resolution calibration.

        A CYX image can inherit calibration from a later plane. Use the first
        usable declaration, or show the first page's tags if none was usable.
        """
        self._ensure_open()
        pages = self._file_source.native_levels[0].pages
        if self.pixel_size is not None and len(pages) > 1:
            for plane in pages:
                page = plane.aspage()
                if (_resolution_unit_value(page) is not None
                        and pixel_size_from_tiff_resolution(page) is not None):
                    return _resolution_tags(page)
        return _resolution_tags(pages[0].aspage())
