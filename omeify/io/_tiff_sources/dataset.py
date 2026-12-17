"""Dataset access to TIFF image readers, including NanoZoomer focal planes."""
from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from types import MappingProxyType

import numpy as np
import tifffile

from ..dataset_metadata import AxisInfo, DatasetLevel, image_dataset_levels
from ..dataset_source import DatasetSourceBase
from ..image_metadata import ImageMetadata
from .base import TiffSource
from .ndpi import NDPISource


def _focus_axis(offsets: tuple[int, ...] | None) -> AxisInfo:
    """Only evenly spaced, measured offsets describe a regular Z grid."""
    if offsets is None:
        return AxisInfo("Z", 1, "space")
    steps = {b - a for a, b in pairwise(offsets)}
    if len(steps) != 1:
        # A singleton or irregular grid retains measured offsets separately.
        return AxisInfo("Z", len(offsets), "space")
    return AxisInfo("Z", len(offsets), "space", "µm", steps.pop() / 1000, offsets[0] / 1000)


class TiffDatasetSource(DatasetSourceBase):
    """Own a single regional backend. Absent Z and T remain absent."""

    def __init__(self, source: TiffSource) -> None:
        super().__init__()
        self.dataset_levels: tuple[DatasetLevel, ...] = ()
        self._source = source
        self._input_format = source._input_format
        self._read_lock = source._read_lock
        self.focus_offsets_nm: tuple[int, ...] | None = None

    def _open(self) -> None:
        self._source.open()
        z = None
        if isinstance(self._source, NDPISource):
            offsets = self._source.focus_offsets_nm
            self.focus_offsets_nm = offsets if offsets[0] is not None else None
            z = _focus_axis(self.focus_offsets_nm)
            self._metadata = self._source.dataset_metadata()
        else:
            self._metadata = self._source.metadata
        self.dataset_levels = image_dataset_levels(self._metadata, z=z)

    def _close(self) -> None:
        self._metadata = None
        self.dataset_levels = ()
        self.focus_offsets_nm = None
        self._source.close()

    @property
    def backing_paths(self) -> tuple[Path, ...]:
        return self._source.backing_paths

    @property
    def native_levels(self) -> tuple[tifffile.TiffPageSeries, ...]:
        """The physical storage layout of one TIFF observation."""
        return self._source.native_levels

    @property
    def series_index(self) -> int:
        return self._source.series_index

    def series_names(self) -> tuple[str | None, ...]:
        return self._source.series_names()

    def cache_info(self) -> dict:
        return self._source.cache_info()

    def clear_cache(self) -> None:
        self._source.clear_cache()

    def acquisition_plane(
        self, *, z: int | None, t: int | None, channel: int = 0,
    ) -> MappingProxyType:
        offsets = self.focus_offsets_nm
        if offsets is None or z is None:
            return MappingProxyType({})
        return MappingProxyType({"FocusOffset": (offsets[z], "nm")})

    def plane_metadata(self, *, z: int | None, t: int | None, level: int) -> ImageMetadata:
        return self._metadata if level == 0 else self.dataset_levels[level].plane_metadata

    def read_plane_region(
        self, y0: int, y1: int, x0: int, x1: int, *, z: int | None, t: int | None,
        level: int, channels: tuple[int, ...], speculative: bool = False,
    ) -> np.ndarray:
        # ImageDataset has validated selector, level, bounds and channels.
        if isinstance(self._source, NDPISource):
            assert z is not None
            return self._source.read_focus_region(
                y0, y1, x0, x1, z=z, level=level, channels=channels,
            )
        return self._source._read_region(y0, y1, x0, x1, level=level, channels=channels)
