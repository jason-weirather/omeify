"""One semantic image interface, independent of its pixel provider."""
from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Integral
from pathlib import Path
from typing import Literal, Self

import numpy as np

from ._spatial_views import SpatialSource, plan_for
from .channel import Channel
from .formats import InputFormat, SourceSelection, check_image_type
from .image_metadata import ImageLevel, ImageMetadata, integer
from .image_source import ChannelSelection, ImageSource
from .pixel_size import PixelSize
from .spatial import CoordinateSpace, Rounding, SpatialTransform
from .spec import ImageType


class Image:
    """A read-only observation with an explicit resource lifetime.

    Construction does not open sources or read pixels. Enter a context or call
    open(). By default the image owns its source; a borrowed source must already
    be open. Metadata is exposed on the image, not through a second public record.
    """

    _accepted_types = frozenset({"multichannel", "rgb", "label"})
    _array_type = "multichannel"

    def __init__(self, source: ImageSource, *, owns_source: bool = True) -> None:
        if not isinstance(source, ImageSource):
            raise TypeError("source must implement ImageSource")
        if not isinstance(owns_source, bool):
            raise TypeError("owns_source must be a boolean")
        self._source = source
        self._owns_source = owns_source
        self._required_image_type: ImageType | None = None
        self._active = False
        self._context_active = False
        self._generation = 0
        self._source_generation = -1
        self._channels: tuple[Channel, ...] | None = None

    @property
    def _metadata(self) -> ImageMetadata:
        self._ensure_open()
        return self._source.metadata

    @property
    def plane_selection(self):
        """Optional immutable source-plane selection; never a mutable navigation cursor."""
        self._ensure_open()
        return getattr(self._source, "plane_selection", None)

    @property
    def source_selection(self) -> SourceSelection | None:
        """Original file selectors, or None for an array or untraceable view.

        Metadata and spatial views keep the parent selection. Inspect the working
        transform and raster separately before reopening the parent as a full image.
        """
        self._ensure_open()
        if hasattr(self._source, "_source_selection"):
            return self._source._source_selection
        return SourceSelection._from_source(self._source, self.plane_selection)

    @property
    def axes(self) -> str:
        return self._metadata.axes

    @property
    def shape(self) -> tuple[int, ...]:
        return self._metadata.shape

    @property
    def dtype(self) -> np.dtype:
        return self._metadata.dtype

    @property
    def input_format(self) -> InputFormat | None:
        """Source format of this image or view, or None if there is no single origin."""
        self._ensure_open()
        return self._source._input_format

    @property
    def image_type(self) -> ImageType:
        return self._metadata.image_type

    @property
    def pixel_size(self) -> PixelSize | None:
        return self._metadata.pixel_size

    @property
    def icc_profile(self) -> bytes | None:
        return self._metadata.icc_profile

    @property
    def levels(self) -> tuple[ImageLevel, ...]:
        """The observation's usable source pyramid, with stable indices across views.

        Use spatial_shape, pixel_size and origin_yx for the current working raster.

        Unknown sampling remains None. Known Bio-Formats copied calibration can
        be recovered with a PyramidWarning; other contradictory TIFF reduced
        levels are excluded with a warning. inspect() retains their diagnostics.
        """
        self._ensure_open()
        if isinstance(self._source, SpatialSource):
            return self._source.plan.levels
        return self._source.metadata.levels

    @property
    def spatial_shape(self) -> tuple[int, int]:
        """Current working raster size in (height, width) order."""
        return self._metadata.levels[0].spatial_shape

    def require_aligned(self, other: Image) -> None:
        """Require matching working YX dimensions and physical X/Y pixel sizes.

        Both images must be open and calibrated. Raise ValueError for a mismatch
        or missing calibration. This checks local raster compatibility only.
        Callers establish field identity and registration separately.
        """
        if not isinstance(other, Image):
            raise TypeError("other must be an Image")
        shape, other_shape = self.spatial_shape, other.spatial_shape
        if shape != other_shape:
            raise ValueError(f"Spatial shapes differ (Y, X): {shape} vs {other_shape}")
        size, other_size = self.pixel_size, other.pixel_size
        if size is None or other_size is None:
            raise ValueError("Missing calibration. Both images require physical pixel sizes.")
        a, b = size.converted_to("µm"), other_size.converted_to("µm")
        if not (math.isclose(a.x, b.x, rel_tol=1e-9) and math.isclose(a.y, b.y, rel_tol=1e-9)):
            raise ValueError(
                f"Pixel sizes differ (X, Y) in µm: {(a.x, a.y)} vs {(b.x, b.y)}"
            )

    @property
    def extent_yx(self) -> tuple[float, float]:
        """Height and width in working pixels, counting a partial final cell by its fraction."""
        self._ensure_open()
        if isinstance(self._source, SpatialSource):
            return self._source.plan.extent
        return self.spatial_shape

    @property
    def level_index(self) -> int | None:
        """Exact stored grid in use, or None for a resampled view."""
        self._ensure_open()
        if isinstance(self._source, SpatialSource):
            plan = self._source.plan
            return plan.source_level if plan.interpolation is None else None
        return 0

    @property
    def source_level(self) -> int:
        """Source resolution selected for decoding the current working raster."""
        self._ensure_open()
        if isinstance(self._source, SpatialSource):
            return self._source.plan.source_level
        return 0

    @property
    def transform(self) -> SpatialTransform:
        """Immutable mapping between working pixels, native pixels and physical µm."""
        self._ensure_open()
        if isinstance(self._source, SpatialSource):
            return self._source.transform
        return SpatialTransform(self.spatial_shape, self.pixel_size)

    def _descriptor(self, level: int | None) -> ImageLevel:
        """Working geometry after an optional absolute level selection."""
        if level is None:
            return self._metadata.levels[0]
        return plan_for(self).at_level(level).raster

    def best_level(self, pixel_size: PixelSize) -> ImageLevel:
        """Choose the coarsest calibrated XY level meeting both sampling limits.

        The maximum pixel area minimizes source samples per physical region.
        Equal areas prefer the earlier level. Unknown spacings are skipped.
        Raises ValueError if no level suffices without upsampling. This operation
        only selects a level. It does not resample pixels or establish alignment.
        """
        if not isinstance(pixel_size, PixelSize):
            raise TypeError("pixel_size must be a PixelSize")
        target = pixel_size.converted_to("µm")
        best = None
        best_area = 0.0
        calibrated = False
        for level in self.levels:
            if level.pixel_size is None:
                continue
            spacing = level.pixel_size.converted_to("µm")
            calibrated = True
            if spacing.x > target.x or spacing.y > target.y:
                continue
            area = spacing.x * spacing.y
            if best is None or area > best_area:
                best = level
                best_area = area
        if not calibrated:
            raise ValueError("Missing calibration. Use image.with_metadata(pixel_size=...) first.")
        if best is None:
            raise ValueError(
                f"No level meets {target.x:g} × {target.y:g} µm (X, Y) without upsampling"
            )
        return best

    @property
    def origin_yx(self) -> tuple[float, float] | None:
        """Pixel-center (0,0) position in micrometers, or an unspecified local origin."""
        return self._metadata.levels[0].origin_yx

    @property
    def channel_names(self) -> tuple[str, ...]:
        return self._metadata.channel_names

    @property
    def channel_count(self) -> int:
        """Number of logical channels; one for RGB, not three."""
        return self._metadata.logical_channel_count

    @property
    def samples_per_pixel(self) -> int:
        return self._metadata.samples_per_pixel

    @property
    def sample_count(self) -> int:
        return self._metadata.sample_count

    @property
    def sample_names(self) -> tuple[str, ...]:
        return ("Red", "Green", "Blue") if self.image_type == "rgb" else self.channel_names

    @property
    def backing_paths(self) -> tuple[Path, ...]:
        """Local pixel dependencies, used to prevent overwriting the source."""
        return self._source.backing_paths

    @property
    def is_open(self) -> bool:
        return (self._active and self._source.is_open
                and self._source.generation == self._source_generation)

    def open(self) -> Self:
        if self._active:
            self._ensure_open()
            return self
        opened_here = not self._source.is_open
        if self._owns_source:
            self._source.open()
        elif not self._source.is_open:
            raise RuntimeError("Borrowed source must already be open")
        try:
            check_image_type(self._source.metadata.image_type, self._required_image_type)
            if self._source.metadata.image_type not in self._accepted_types:
                raise TypeError(
                    f"{type(self).__name__} cannot wrap {self._source.metadata.image_type!r} pixels"
                )
        except BaseException:
            if self._owns_source and opened_here:
                self._source.close()
            raise
        self._source_generation = self._source.generation
        self._active = True
        self._generation += 1
        return self

    def close(self) -> None:
        if self._active:
            self._active = False
            self._generation += 1
            self._channels = None
            if self._owns_source and self._source.generation == self._source_generation:
                self._source.close()

    def _ensure_open(self) -> None:
        if not self.is_open:
            raise RuntimeError(
                "Image is closed or its source session changed; use 'with' or open()",
            )

    def _ensure_session(self, generation: int) -> None:
        self._ensure_open()
        if self._generation != generation:
            raise RuntimeError("View belongs to an earlier image session; acquire it again")

    def read_region(
        self, y0: float, y1: float, x0: float, x1: float, *,
        level: int | None = None, channels: ChannelSelection = None,
        coordinates: CoordinateSpace = "local", rounding: Rounding = "cover",
    ) -> np.ndarray:
        """Read an owned array for half-open Y, X bounds.

        Omit level to read the working grid. Explicit levels are absolute source
        indices, with local bounds in that selected grid. Native or physical
        bounds change the input coordinates only. Default local bounds must be
        integers. Logical CYX selection retains C, RGB always returns YXS.
        """
        self._ensure_open()
        if level is not None and (
            isinstance(self._source, SpatialSource) or coordinates != "local" or rounding != "cover"
        ):
            with self.at_level(level) as selected:
                return selected.read_region(
                    y0, y1, x0, x1, channels=channels, coordinates=coordinates, rounding=rounding,
                )
        if coordinates != "local" or rounding != "cover":
            y0, y1, x0, x1 = self._local_bounds((y0, y1, x0, x1), coordinates, rounding)
        return self._source.read_region(
            y0, y1, x0, x1, level=0 if level is None else level, channels=channels,
        )

    def _local_bounds(self, bounds, coordinates, rounding):
        if coordinates == "local":
            if rounding not in ("cover", "inside", "nearest", "exact"):
                raise ValueError("Invalid bounds rounding")
            return tuple(integer(v, "local bound") for v in bounds)
        return self.transform._bounds(
            bounds, source=coordinates, target="local", rounding=rounding, extent=self.extent_yx,
        )

    def at_level(self, level: int) -> Image:
        """Borrow the exact source grid at an absolute 2D level for the current field.

        A cropped field must align with the requested grid. No pixels are read.
        Keep this image open while using the returned view.
        """
        return _semantic_image(SpatialSource(self, plan_for(self).at_level(level)))

    def crop(
        self, y0: float, y1: float, x0: float, x1: float, *,
        coordinates: CoordinateSpace = "local", rounding: Rounding = "cover",
    ) -> Image:
        """Borrow an in-bounds rectangle of the current grid, retaining its native offset.

        Bounds follow read_region(). Local indices restart at zero. A later
        resolution change remains confined to the cropped field.
        """
        bounds = self._local_bounds((y0, y1, x0, x1), coordinates, rounding)
        return _semantic_image(SpatialSource(self, plan_for(self).crop(bounds)))

    def resample(
        self, *, pixel_size: PixelSize | None = None,
        scale: float | tuple[float, float] | None = None,
        spatial_shape: tuple[int, int] | None = None,
        interpolation: Literal["auto", "area", "bilinear", "nearest"] = "auto",
        allow_upscale: bool = True, source_level: int | None = None,
    ) -> Image:
        """Borrow a lazy grid specified by exactly one target.

        Pixel size sets physical spacing. Scale multiplies working dimensions
        (scalar or Y, X). Both retain partial final pixels. Spatial shape fits
        the field exactly. Auto filters shrinking axes by area and enlarges
        linearly, using nearest for categorical labels. The upscale guard
        compares against the selected source data. Keep parent views open.
        """
        plan = plan_for(self).resample(
            pixel_size=pixel_size, scale=scale, spatial_shape=spatial_shape,
            interpolation=interpolation, allow_upscale=allow_upscale,
            source_level=source_level, labels=self.image_type == "label",
        )
        return _semantic_image(SpatialSource(self, plan))

    def asarray(self, *, level: int | None = None) -> np.ndarray:
        """Materialize the working raster, or the specified absolute source resolution."""
        height, width = self._descriptor(level).spatial_shape
        return self.read_region(0, height, 0, width, level=level)

    def clear_cache(self) -> None:
        self._ensure_open()
        self._source.clear_cache()

    @property
    def channels(self) -> tuple[Channel, ...]:
        """Lazy logical-channel handles tied to this open image session."""
        self._ensure_open()
        if self._channels is None:
            self._channels = tuple(Channel(self, i) for i in range(self.channel_count))
        return self._channels

    def __getitem__(self, index: int) -> Channel:
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, Integral):
            raise TypeError("Channel index must be an integer")
        index = int(index)
        if index < 0 or index >= self.channel_count:
            raise IndexError(f"Channel {index} is outside 0..{self.channel_count - 1}")
        return self.channels[index]

    def get_by_name(self, name: str) -> Channel:
        matches = [channel for channel in self.channels if channel.name == name]
        if not matches:
            raise KeyError(f"No channel has name {name!r}")
        if len(matches) != 1:
            raise ValueError(f"Channel name {name!r} is ambiguous; use an index or ID")
        return matches[0]

    def get_by_id(self, channel_id: str) -> Channel:
        for channel in self.channels:
            if channel.id == channel_id:
                return channel
        raise KeyError(f"No channel has ID {channel_id!r}")

    @classmethod
    def from_array(
        cls, array: np.ndarray, *, axes: str | None = None,
        channel_names: Sequence[str] | None = None, pixel_size: PixelSize | None = None,
        copy: bool = False, icc_profile: bytes | None = None, background_label: int = 0,
        channel_ids: Sequence[str | None] | None = None,
        level_arrays: Sequence[np.ndarray] = (), levels: Sequence[ImageLevel] = (),
    ) -> Self:
        """Construct an unopened image around existing array storage.

        Borrowing is deliberate for large images. Keep borrowed arrays unchanged
        while the image is in use; copy=True takes an independent full snapshot.
        For multichannel data declare YX or CYX explicitly. RGB/labels fix their
        layout to YXS/YX. Supplied pyramids require explicit level descriptors.
        """
        from .array_source import ArraySource
        if axes is None:
            if cls._array_type == "multichannel":
                raise TypeError("Multichannel array construction requires axes='YX' or 'CYX'")
            axes = "YXS" if cls._array_type == "rgb" else "YX"
        return cls(ArraySource(
            array, axes=axes, image_type=cls._array_type, channel_names=channel_names,
            pixel_size=pixel_size, copy=copy, icc_profile=icc_profile,
            background_label=background_label, channel_ids=channel_ids,
            level_arrays=level_arrays, levels=levels,
        ))

    def with_metadata(
        self, *, channel_names: Sequence[str] | None = None,
        pixel_size: PixelSize | None = None, icc_profile: bytes | None = None,
        origin_yx: tuple[float, float] | None = None,
    ) -> Image:
        """Create an unopened, borrowed observation with explicit metadata overrides.

        Pixels are unchanged. None keeps the existing field. A calibration override
        recalibrates levels with known sampling scales; unknown scales stay unknown.
        The parent must remain open until the returned image is finished.
        """
        from .image_views import MetadataSource
        if isinstance(self._source, SpatialSource):
            return _semantic_image(self._source.with_metadata(
                self, channel_names=channel_names, pixel_size=pixel_size,
                icc_profile=icc_profile, origin_yx=origin_yx,
            ))
        return _semantic_image(MetadataSource(
            self, channel_names=channel_names, pixel_size=pixel_size, icc_profile=icc_profile,
            origin_yx=origin_yx,
        ))

    def __enter__(self) -> Self:
        if self._context_active:
            raise RuntimeError("Nested contexts on the same image are not supported")
        self.open()
        self._context_active = True
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self._context_active = False
        self.close()

    def __repr__(self) -> str:
        if not self.is_open:
            return f"{type(self).__name__}(is_open=False)"
        return (f"{type(self).__name__}(axes={self.axes!r}, shape={self.shape}, "
                f"dtype={self.dtype}, channels={self.channel_names}, "
                f"levels={len(self.levels)}, pixel_size={self.pixel_size!r})")


class MultichannelImage(Image):
    """An intensity image, including the single three-sample RGB logical channel."""

    _accepted_types = frozenset({"multichannel", "rgb"})

    @classmethod
    def from_channels(
        cls, channels: Sequence[Channel], *, level: int | None = None,
        channel_names: Sequence[str] | None = None, pixel_size: PixelSize | None = None,
    ) -> Self:
        """Assemble scalar lazy channels without reading their full arrays.

        All parent images must remain open. Selected channels must have matching
        dtype, spatial shape, and calibration unless explicitly recalibrated.
        The result is CYX with a single level, including a single selected channel.
        """
        from .image_views import ChannelSource
        return cls(ChannelSource(
            channels, level=level, channel_names=channel_names, pixel_size=pixel_size,
        ))


class RGBImage(MultichannelImage):
    """Three interleaved RGB samples, not independently stained channels."""

    _accepted_types = frozenset({"rgb"})
    _array_type = "rgb"


class LabelImage(Image):
    """One categorical integer raster; no inferred object-count or biology."""

    _accepted_types = frozenset({"label"})
    _array_type = "label"

    @property
    def background_label(self) -> int:
        return self._metadata.background_label


def _semantic_image(source: ImageSource) -> Image:
    cls = {"multichannel": MultichannelImage, "rgb": RGBImage, "label": LabelImage}
    return cls[source.metadata.image_type](source)
