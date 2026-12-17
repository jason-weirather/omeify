"""Private bridge from the one Image contract to physical TIFF planes."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from .base import Image
from .rgb_color import canonical_rgb
from .spec import OMEImageSpec


@contextmanager
def output_image(
    image: Image, *, level: int | None, preserve_roi_grid: bool = False,
) -> Iterator[Image]:
    """Resolve the requested grid once, before wrapping it for color management.

    Writers operate on this grid throughout encoding, verification and reporting.
    Borrow the caller's active image without closing or changing it.
    """
    with ExitStack() as stack:
        if level is not None:
            image = stack.enter_context(image.at_level(level))
        if preserve_roi_grid:
            # A crop resized back to the original shape can pass the XML
            # dimension check. Inspect its mapping before RGB normalization
            # wraps the working raster as a new observation.
            transform = image.transform
            if not transform.is_native or image.extent_yx != transform.native_shape_yx:
                raise ValueError(
                    "Preserving ROIs requires the complete native XY grid. "
                    "Omit preserved_rois when cropping or resampling."
                )
        yield stack.enter_context(canonical_rgb(image))


class ImagePlaneReader:
    """One logical channel bound to an image session, with no independent cache."""

    def __init__(self, image: Image, channel: int, *, level: int | None = None) -> None:
        image._ensure_open()
        descriptor = image._descriptor(level)
        self._image = image
        self._channel = image[channel]
        self._level = level
        self.height, self.width = descriptor.spatial_shape
        self.dtype = image.dtype
        self.samples_per_pixel = image.samples_per_pixel

    def clear_cache(self) -> None:
        # Evict between writer passes/planes without closing the caller's source.
        if self._image.is_open and self._image._generation == self._channel._generation:
            self._channel.clear_cache()

    def read_region(self, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        return self._channel.read_region(y0, y1, x0, x1, level=self._level)


class ImagePlaneSource:
    """The only image-to-writer adapter; no file/array/procedural dispatch."""

    def __init__(self, image: Image, *, level: int | None = None) -> None:
        if not isinstance(image, Image):
            raise TypeError("Writing requires an Image; construct an image before writing")
        image._ensure_open()
        self._image = image
        self._metadata = image._metadata
        self._descriptor = image._descriptor(level)
        self._level = level
        self._generation = image._generation

    @property
    def backing_paths(self) -> tuple[Path, ...]:
        return self._image.backing_paths

    @property
    def writer_read_workers(self) -> int:
        return self._image._source.writer_read_workers

    def ensure_session(self) -> None:
        self._image._ensure_session(self._generation)

    def clear_cache(self):
        self.ensure_session()
        self._image.clear_cache()

    def read_group(self, planes: range, bounds: tuple[int, int, int, int]):
        """Keep one spatial request intact through the public Image boundary."""
        self.ensure_session()
        pixels = self._image.read_region(*bounds, level=self._level, channels=tuple(planes))
        return tuple(pixels) if self._metadata.axes == "CYX" else (pixels,)

    def plane_readers(self) -> list[ImagePlaneReader]:
        self.ensure_session()
        return [ImagePlaneReader(self._image, i, level=self._level)
                for i in range(self._metadata.logical_channel_count)]

    def output_spec(self) -> OMEImageSpec:
        self.ensure_session()
        metadata = self._metadata
        if metadata.unrepresented_geometry:
            raise ValueError("Additional NGFF spatial relationships cannot be preserved by this image "
                             "writer; reopen with intrinsic_only=True for an explicit intrinsic export")
        descriptor = self._descriptor
        if descriptor.pixel_size is None:
            raise ValueError(
                "Writing requires calibrated pixels; use image.with_metadata(pixel_size=...)",
            )
        return OMEImageSpec.from_shape(
            image_type=metadata.image_type, axes=descriptor.axes, shape=descriptor.shape,
            dtype=metadata.dtype, channel_names=metadata.channel_names,
            pixel_size=descriptor.pixel_size, icc_profile=metadata.icc_profile,
            origin_yx=descriptor.origin_yx,
        )


def protect_source_paths(source: ImagePlaneSource, destination: Path) -> None:
    """Do not replace a declared pixel dependency, including symlinks/hard links."""
    for path in source.backing_paths:
        from omeify.path_safety import paths_overlap
        if paths_overlap(destination, path):
            raise ValueError("Output must differ from every local file backing the source image")
