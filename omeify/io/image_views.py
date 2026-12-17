"""Borrowed metadata and channel views for the current library workflows."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .channel import Channel
from .image_metadata import ImageLevel, ImageMetadata
from .image_source import ImageSource
from .pixel_size import PixelSize

if TYPE_CHECKING:
    from .base import Image


class BorrowedSource(ImageSource):
    """Own no parent resources; pin every dependency to its original open session."""

    def __init__(self, metadata: ImageMetadata, parents: Sequence[Image]) -> None:
        super().__init__(metadata)
        self._parents = tuple(dict.fromkeys(parents))
        for image in self._parents:
            image._ensure_open()
        self._sessions = tuple(image._generation for image in self._parents)
        if len(self._parents) == 1:
            self._input_format = self._parents[0].input_format

    @property
    def is_open(self) -> bool:
        return self._is_open and all(
            image.is_open and image._generation == generation
            for image, generation in zip(self._parents, self._sessions, strict=True)
        )

    @property
    def plane_selection(self):
        selections = tuple(image.plane_selection for image in self._parents)
        return selections[0] if selections and all(s == selections[0] for s in selections) else None

    @property
    def backing_paths(self) -> tuple[Path, ...]:
        return tuple(dict.fromkeys(path for image in self._parents for path in image.backing_paths))

    def _open(self) -> None:
        for image, generation in zip(self._parents, self._sessions, strict=True):
            image._ensure_session(generation)

    def clear_cache(self) -> None:
        self._ensure_open()
        for image in self._parents:
            image.clear_cache()


def calibrated_levels(
    levels: tuple[ImageLevel, ...], pixel_size: PixelSize | None,
    origin_yx: tuple[float, float] | None,
) -> tuple[ImageLevel, ...]:
    """Apply native calibration consistently across known grid relationships."""
    if pixel_size is not None:
        if not isinstance(pixel_size, PixelSize):
            raise TypeError("pixel_size must be a PixelSize")
        levels = tuple(replace(
            item, pixel_size=None if item.downsample_yx is None else PixelSize(
                pixel_size.x * item.downsample_yx[1],
                pixel_size.y * item.downsample_yx[0], pixel_size.unit,
            ),
        ) for item in levels)
    base_origin = levels[0].origin_yx if origin_yx is None else replace(
        levels[0], origin_yx=origin_yx,
    ).origin_yx
    base_size = levels[0].pixel_size if pixel_size is None else pixel_size
    if base_origin is not None and base_size is not None:
        base_um = base_size.converted_to("µm")
        levels = tuple(replace(
            item, origin_yx=tuple(
                base_origin[j] + (item.offset_yx[j] + (item.downsample_yx[j] - 1) / 2)
                * (base_um.y, base_um.x)[j] for j in range(2)
            ) if item.offset_yx is not None and item.downsample_yx is not None else None,
        ) for item in levels)
    elif origin_yx is not None:
        raise ValueError("An explicit physical origin requires pixel calibration")
    return levels


class MetadataSource(BorrowedSource):
    """Reinterpret declared metadata without altering any pixel values."""

    def __init__(
        self, image: Image, *, channel_names: Sequence[str] | None,
        pixel_size: PixelSize | None, icc_profile: bytes | None,
        origin_yx: tuple[float, float] | None = None,
    ) -> None:
        metadata = image._metadata
        levels = calibrated_levels(metadata.levels, pixel_size, origin_yx)
        metadata = replace(
            metadata,
            channel_names=metadata.channel_names if channel_names is None else channel_names,
            pixel_size=metadata.pixel_size if pixel_size is None else pixel_size,
            icc_profile=metadata.icc_profile if icc_profile is None else icc_profile,
            levels=levels,
        )
        super().__init__(metadata, (image,))
        self._source_selection = image.source_selection
        self._image = image

    def _read_region(
        self, y0: int, y1: int, x0: int, x1: int, *, level: int, channels: tuple[int, ...],
    ) -> np.ndarray:
        return self._image.read_region(y0, y1, x0, x1, level=level, channels=channels)


class ChannelSource(BorrowedSource):
    """Assemble a single CYX resolution from scalar channel views."""

    @staticmethod
    def _descriptions(channels: tuple[Channel, ...], level: int | None) -> list[ImageLevel]:
        """Check grids relative to a shared observation, even without a stage origin."""
        from ._spatial_views import plan_for

        grids = {}
        descriptions = []
        for image in dict.fromkeys(c._image for c in channels):
            plan = plan_for(image)
            if level is not None:
                plan = plan.at_level(level)
            descriptions.append(plan.raster)
            # Metadata-only overrides do not change the pixel coordinate system.
            root = plan.root._source
            while isinstance(root, MetadataSource):
                root = root._image._source
            transform = plan.transform
            if transform.scale_yx is not None and transform.offset_yx is not None:
                key = (id(root), 0)
                grid = (transform.scale_yx, transform.offset_yx, plan.extent)
            else:
                # A stored grid can still be compared with itself when its
                # alignment with the original raster is unknown.
                key = (id(root), plan.source_level)
                grid = (plan.sampling.scale, plan.sampling.offset, plan.extent)
            if key in grids and not np.allclose(grids[key], grid, rtol=1e-12, atol=1e-12):
                raise ValueError("Channel views of the same image must share a spatial grid")
            grids[key] = grid
        return descriptions

    def __init__(
        self, channels: Sequence[Channel], *, level: int | None,
        channel_names: Sequence[str] | None, pixel_size: PixelSize | None,
    ) -> None:
        selected = tuple(channels)
        if not selected or any(not isinstance(c, Channel) for c in selected):
            raise TypeError("channels must be a nonempty sequence of Channel objects")
        for channel in selected:
            channel._ensure()
            if channel._image.image_type == "label":
                raise ValueError("Categorical labels cannot be assembled as intensity channels")
            if channel.samples_per_pixel != 1:
                raise ValueError("Channel assembly requires scalar channels, not interleaved RGB")
        descriptions = self._descriptions(selected, level)
        shape = descriptions[0].spatial_shape
        dtype = selected[0].dtype
        if any(d.spatial_shape != shape for d in descriptions):
            raise ValueError("Channel images must have matching spatial shapes")
        if any(c.dtype != dtype for c in selected):
            raise TypeError("Channel images must have the same dtype; no implicit casting")
        if pixel_size is None:
            pixel_size = descriptions[0].pixel_size
            sizes = [None if d.pixel_size is None else d.pixel_size.converted_to("µm")
                     for d in descriptions]
            if any(s != sizes[0] for s in sizes):
                raise ValueError("Channel calibrations differ; supply an explicit pixel_size")
        origin = descriptions[0].origin_yx
        if any(d.origin_yx != origin for d in descriptions):
            raise ValueError("Channel origins differ; explicit registration is required")
        metadata = ImageMetadata(
            axes="CYX", shape=(len(selected), *shape), dtype=dtype,
            channel_names=(
                tuple(c.name for c in selected) if channel_names is None else channel_names
            ),
            pixel_size=pixel_size,
            levels=(ImageLevel(0, "CYX", (len(selected), *shape), pixel_size, origin_yx=origin),),
            # New assembled channels get unique IDs; origins remain separate provenance.
            channel_source_ids=tuple(c.source_id for c in selected),
            channel_metadata=tuple(c.source_metadata for c in selected),
            unrepresented_geometry=any(c._image._metadata.unrepresented_geometry for c in selected),
        )
        super().__init__(metadata, tuple(c._image for c in selected))
        self._channels = selected
        self._level = level

    def _read_region(
        self, y0: int, y1: int, x0: int, x1: int, *, level: int, channels: tuple[int, ...],
    ) -> np.ndarray:
        return np.stack([
            self._channels[i].read_region(y0, y1, x0, x1, level=self._level) for i in channels
        ])
