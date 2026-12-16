"""Shared TIFF lifecycle, level geometry, and bounded regional decoding."""
from __future__ import annotations

import logging
import threading
import warnings
from abc import abstractmethod
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import numpy as np
import tifffile

from omeify.inspection import TiffInspector

from ..dataset_metadata import AxisInfo, DatasetLevel
from ..image_metadata import ImageLevel, ImageMetadata, integer
from ..image_source import ImageSource
from ..pixel_size import PixelSize, consistent_tiff_resolution_pixel_size
from ..pyramid import (
    PyramidAssessment,
    PyramidIssue,
    PyramidWarning,
    assess_levels,
    level_geometry_issue,
)
from ..read_cache import DEFAULT_CACHE_BYTES, ReadCache
from ..tiff import TiffPlaneReader, validate_rgb_page

LOGGER = logging.getLogger(__name__)


def level_metadata(metadata: ImageMetadata, level: ImageLevel) -> ImageMetadata:
    """Rebase an isolated native resolution as a one-level observation."""
    base = replace(level, index=0, downsample_yx=(1., 1.), offset_yx=(0., 0.))
    return replace(metadata, shape=base.shape, pixel_size=base.pixel_size, levels=(base,))


def tiff_dataset_levels(
    metadata: ImageMetadata, *, z: AxisInfo | None = None, t: AxisInfo | None = None,
) -> tuple[DatasetLevel, ...]:
    """Describe validated TIFF resolutions with a common set of plane selectors."""
    result = []
    for level in metadata.levels:
        size = None if level.pixel_size is None else level.pixel_size.converted_to("µm")
        origin = level.origin_yx
        axes = [t] if t is not None else []
        if metadata.axes == "CYX":
            axes.append(AxisInfo("C", metadata.logical_channel_count, "channel"))
        if z is not None:
            axes.append(z)
        for j, name in enumerate("YX"):
            axes.append(AxisInfo(name, level.spatial_shape[j], "space",
                "µm" if size else None, (size.y, size.x)[j] if size else None,
                origin[j] if origin else None))
        if metadata.axes == "YXS":
            axes.append(AxisInfo("S", 3, "channel"))
        result.append(DatasetLevel(level.index, tuple(axes), level_metadata(metadata, level)))
    return tuple(result)


class TiffSource(ImageSource):
    def __init__(self, path: str | Path, *, series: int = 0,
                 cache_bytes: int = DEFAULT_CACHE_BYTES) -> None:
        super().__init__()
        self.path = Path(path)
        self.series_index = integer(series, "series")
        self._tiff: tifffile.TiffFile | None = None
        self._series: tifffile.TiffPageSeries | None = None
        self._inspection: TiffInspector | None = None
        self._planes: OrderedDict[tuple, TiffPlaneReader] = OrderedDict()
        self._block_cache = ReadCache(cache_bytes)
        self._read_lock = threading.RLock()
        self._pyramid_assessment: PyramidAssessment | None = None
        self._pyramid_issues: tuple[PyramidIssue, ...] = ()
        self._diagnostic = False

    @property
    def backing_paths(self) -> tuple[Path, ...]:
        return (self.path,)

    @property
    def native_levels(self) -> tuple[tifffile.TiffPageSeries, ...]:
        """Stored levels, including rejected ones; public metadata lists usable levels."""
        if self._series is None:
            raise RuntimeError("TIFF source is not open")
        return tuple(self._series.levels) or (self._series,)

    def inspect(self) -> TiffInspector:
        if self._tiff is None:
            raise RuntimeError("TIFF source is not open")
        if self._inspection is None:
            self._inspection = TiffInspector.from_tiff(self._tiff, file_path=self.path, detail=1)
        return self._inspection

    def _open_tiff(self) -> tifffile.TiffFile:
        # Suppress suffix-based NDPI layout selection. NDPISource checks its own IFDs.
        return tifffile.TiffFile(self.path, _multifile=False, is_ndpi=None)

    def _open(self) -> None:
        self._tiff = self._open_tiff()
        self._load_file(self._tiff)
        self._metadata = self._describe()
        assessment = self._pyramid_assessment
        if assessment is not None and assessment.action == "recover_bioformats":
            warnings.warn(
                f"TIFF {self.path}, series {self.series_index}: recognized Bio-Formats "
                "copied native resolution tags (ome/bioformats#4525). "
                f"Using inferred nominal sampling for {assessment.stored_level_count - 1} "
                "reduced levels; sampling phase remains unknown. Original TIFF tags "
                "are unchanged. Use omeify inspect for the stored and effective calibration.",
                PyramidWarning, stacklevel=3,
            )
        elif assessment is not None and assessment.action == "native_only":
            first = assessment.issues[0].message
            remaining = len(assessment.issues) - 1
            more = f" {remaining} additional issue(s) are described by inspect." if remaining else ""
            warnings.warn(
                f"TIFF {self.path}, series {self.series_index}: {first}{more} "
                f"Ignoring all {assessment.stored_level_count - 1} reduced levels; "
                "only usable native level 0 is exposed. Native metadata passed validation; "
                "pixels remain read on demand. Use omeify inspect for diagnostics, or "
                "omeify convert to rebuild a pyramid from native pixels.",
                PyramidWarning, stacklevel=3,
            )

    def _close(self) -> None:
        self._block_cache.clear()
        self._planes.clear()
        if self._tiff is not None:
            self._tiff.close()
        self._tiff = None
        self._series = None
        self._inspection = None
        self._metadata = None
        self._pyramid_assessment = None
        self._pyramid_issues = ()

    def cache_info(self) -> dict:
        return self._block_cache.info()

    def clear_cache(self) -> None:
        self._ensure_open()
        self._block_cache.clear()
        self._planes.clear()

    @abstractmethod
    def _load_file(self, tiff: tifffile.TiffFile) -> None:
        """Interpret the container and select its physical series."""

    @abstractmethod
    def _describe(self) -> ImageMetadata:
        """Normalize file metadata once, without decoding pixels."""

    @abstractmethod
    def series_names(self) -> tuple[str | None, ...]:
        """Names in TIFF series order, not OME image order."""

    def series_name(self) -> str | None:
        return self.series_names()[self.series_index]

    def _level_pages(self, level: int) -> list[tifffile.TiffPage]:
        pages = self.native_levels[level].pages
        if any(page is None for page in pages):
            raise ValueError("TIFF level contains missing physical planes")
        return [page.aspage() for page in pages]

    def _levels(
        self, axes: str, channels: int, pixel_size: PixelSize | None,
    ) -> tuple[ImageLevel, ...]:
        """Validate native data independently, then isolate unsafe reduced levels."""
        base_dtype = np.dtype(self.native_levels[0].dtype).newbyteorder("=")
        base = self._describe_level(0, axes, channels, pixel_size, base_dtype)
        # A broken native plane cannot be salvaged by changing resolutions.
        self._validate_level(base, base=base, dtype=base_dtype)
        descriptions = [base]
        issues = []
        for index in range(1, len(self.native_levels)):
            try:
                level = self._describe_level(index, axes, channels, pixel_size, base_dtype)
                if any(a > b for a, b in zip(
                    level.spatial_shape, descriptions[-1].spatial_shape, strict=True,
                )):
                    raise ValueError("Pyramid spatial dimensions must not increase")
                issue = level_geometry_issue(base, level)
                if issue is not None:
                    issues.append(issue)
                else:
                    self._validate_level(level, base=base, dtype=base_dtype)
                descriptions.append(level)
            except (ValueError, TypeError, IndexError) as error:
                # Only isolated reduced metadata errors are recoverable. Native
                # mapping errors and all later pixel-decoder errors propagate.
                issues.append(PyramidIssue(
                    "invalid_reduced_level", index,
                    f"Level {index} cannot be used safely: {error}",
                ))
        self._pyramid_issues = tuple(issues)
        levels = (base,) if issues else tuple(descriptions)
        return self._assess_levels(levels)

    def _describe_level(
        self, index: int, axes: str, channels: int, pixel_size: PixelSize | None,
        base_dtype: np.dtype, *, read_calibration: bool = True,
    ) -> ImageLevel:
        item = self.native_levels[index]
        pages = self._level_pages(index)
        if len(pages) != channels:
            raise ValueError("Pyramid level plane count differs from its logical channels")
        if np.dtype(item.dtype).newbyteorder("=") != base_dtype:
            raise TypeError("Pyramid levels must retain the base dtype")
        layout = dict(zip(str(item.axes), item.shape, strict=True))
        if "Y" not in layout or "X" not in layout:
            raise ValueError("TIFF level has no Y/X geometry")
        # Channel axis letters may be vendor-defined (I/Q), so check physical planes.
        height, width = int(layout["Y"]), int(layout["X"])
        for plane_index, page in enumerate(pages):
            if axes == "YXS":
                validate_rgb_page(
                    page, context=f"TIFF series {self.series_index}, level {index}, "
                    f"plane {plane_index}",
                )
            if (int(page.imagelength), int(page.imagewidth)) != (height, width):
                raise ValueError("Pyramid channel geometry differs from the advertised raster")
            if np.dtype(page.dtype).newbyteorder("=") != base_dtype:
                raise TypeError("Pyramid channel dtype differs from the base image")
            if int(page.samplesperpixel) != (3 if axes == "YXS" else 1):
                raise ValueError("Pyramid sample organization differs from the base image")
        shape = ((channels, height, width) if axes == "CYX" else
                 (height, width, 3) if axes == "YXS" else (height, width))
        size = (pixel_size if index == 0 else
                consistent_tiff_resolution_pixel_size(pages) if read_calibration else None)
        if index and size is None and read_calibration:
            # Exact linked OME SubIFDs may independently establish missing scales.
            LOGGER.debug(
                "Pyramid level %s has no independent TIFF physical calibration", index,
            )
        scale = (1., 1.) if index == 0 else None
        if index and pixel_size is not None and size is not None:
            a, b = pixel_size.converted_to("µm"), size.converted_to("µm")
            scale = (b.y / a.y, b.x / a.x)
        return ImageLevel(index, axes, shape, size, scale)

    def _validate_level(self, level: ImageLevel, *, base: ImageLevel, dtype: np.dtype) -> None:
        """Validate additional mapped planes for backends supporting Z/T."""

    def _assess_levels(
        self, levels: tuple[ImageLevel, ...], *, recovered_issues: tuple[PyramidIssue, ...] = (),
    ) -> tuple[ImageLevel, ...]:
        self._pyramid_assessment = assess_levels(
            levels, stored_level_count=len(self.native_levels),
            rejected_issues=self._pyramid_issues, recovered_issues=recovered_issues,
        )
        return levels

    def _plane(self, channel: int, level: int) -> TiffPlaneReader:
        return self._page_reader(self.native_levels[level].pages[channel])

    def _page_reader(self, page: tifffile.TiffPage | tifffile.TiffFrame) -> TiffPlaneReader:
        # A physical IFD identity distinguishes both focus planes and set members.
        key = (id(page.parent), int(page.offset))
        if key not in self._planes:
            self._planes[key] = TiffPlaneReader(
                page.aspage(), lock=self._read_lock, cache=self._block_cache,
            )
        self._planes.move_to_end(key)
        while len(self._planes) > 32:
            self._planes.popitem(last=False)
        return self._planes[key]

    def _read_region(
        self, y0: int, y1: int, x0: int, x1: int, *, level: int, channels: tuple[int, ...],
    ) -> np.ndarray:
        if self.metadata.axes == "CYX":
            return np.stack([self._plane(c, level).read_region(y0, y1, x0, x1) for c in channels])
        return self._plane(0, level).read_region(y0, y1, x0, x1)
