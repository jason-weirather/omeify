"""Hamamatsu slide observations and explicitly ordered fluorescence sets."""
from __future__ import annotations

import math
import warnings
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import tifffile

from ..dataset import PlaneSelection
from ..image_metadata import ImageLevel, ImageMetadata, integer
from ..ndpis import read_ndpis
from ..pixel_size import (
    PixelSize,
    consistent_tiff_resolution_pixel_size,
    pixel_size_from_tiff_resolution,
)
from ..pyramid import PyramidWarning
from ..read_cache import DEFAULT_CACHE_BYTES
from ..tiff import open_tiff, validate_ndpi_segments, validate_rgb_page
from .base import TiffSource

# Known CaptureMode values. tifffile corrects misleading RGB TIFF declarations
# on monochrome captures. Never reinterpret those as brightfield on an old parser.
_MONO = {6, 7, 13, 14, 16, 17, 18}


def _integer(page, code):
    value = page.tags.valueof(code)
    if value is None:
        return None
    if not isinstance(value, (int, np.integer)):
        raise ValueError(f"Invalid NDPI integer tag {code} in IFD {page.index}")
    return int(value)


def _number(page, code):
    value = page.tags.valueof(code)
    if value is None:
        return None
    if not isinstance(value, (float, int, np.number)) or not math.isfinite(value):
        raise ValueError(f"Invalid NDPI numeric tag {code} in IFD {page.index}")
    return float(value)


def _shading(page):
    """Read just named optical fields inside NDP Shading Data, never arbitrary Name keys."""
    text = page.tags.valueof(65449)
    fields = {}
    if not isinstance(text, str):
        return fields
    active = False
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(";NDP Shading Data"):
            active = True
        if not line.startswith(";"):
            active = False
        if active:
            for entry in line.split(";"):
                key, _, value = entry.partition("=")
                if key in {"Name", "TransmittanceR", "TransmittanceG", "TransmittanceB"}:
                    value = value.strip()
                    if key in fields and fields[key] != value:
                        raise ValueError(f"Conflicting NDPI shading {key} values")
                    fields[key] = value
    return fields


@dataclass(frozen=True)
class _Signal:
    name: str
    mode: int | None
    emission: float | None
    sample: str | None
    rgb: bool

    def metadata(self):
        return dict(name=self.name, capture_mode=self.mode,
                    emission_nm=self.emission, sample=self.sample)


def _signal(page, index, manifest):
    mode = _integer(page, 65441)
    if mode not in {None, 0, 1, 2, *_MONO}:
        raise ValueError(f"Unsupported NDPI CaptureMode {mode}")
    emission = _number(page, 65451)
    if emission is not None and emission < 0:
        raise ValueError("Invalid negative NDPI emission wavelength")
    shading = _shading(page) if mode != 0 else {}
    value = page.tags.valueof(65434)
    label = (value.strip() if isinstance(value, str) else "") or shading.get("Name")
    name = label or f"Channel {index + 1}"
    if page.samplesperpixel == 1:
        return _Signal(name, mode, emission, None, False)
    if mode in _MONO:
        raise ValueError("NDPI mono CaptureMode requires corrected grayscale TIFF metadata")
    # Single optical signals can be stored as color JPEG. Follow the
    # NanoZoomer/Bio-Formats NDPIS band convention only with explicit evidence.
    active = [c for c in "RGB" if shading.get("Transmittance" + c) not in (None, "", "-")]
    fluorescence = mode in {1, 2} or (mode is None and bool(label))
    band = None
    if emission and mode == 0:
        raise ValueError("NDPI brightfield CaptureMode conflicts with fluorescence emission")
    if emission:
        if not 380 < emission <= 780:
            raise ValueError("Unsupported NDPI emission wavelength for RGB band selection")
        band = "B" if emission <= 490 else "G" if emission <= 580 else "R"
        if len(active) == 1 and active[0] != band:
            raise ValueError("Conflicting NDPI emission and shading band")
    elif emission is None and len(active) == 1 and (manifest or fluorescence):
        band = active[0]
    if band is not None:
        return _Signal(name, mode, emission, band, False)
    if manifest or (emission is None and fluorescence):
        raise ValueError("No unambiguous NDPI fluorescence sample for this RGB member")
    return _Signal("RGB", mode, emission, None, True)


def _focus_maps(tiff):
    """Index by actual focus offset, then magnification. Never sort by area."""
    if not tiff.pages or not tiff.pages.first.is_ndpi:
        raise ValueError("Expected a Hamamatsu NDPI file with vendor tags")
    planes = {}
    for item in tiff.pages:
        page = item.aspage()
        mag = _number(page, 65421)
        if mag is None:
            raise ValueError(f"Missing NDPI magnification in IFD {page.index}")
        if mag <= 0:  # macro, map, label etc. never enter the signal pyramid
            continue
        focus = _integer(page, 65424)
        pages = planes.setdefault(focus, {})
        if mag in pages:
            raise ValueError("Ambiguous NDPI: repeated magnification at the same focus")
        pages[mag] = page
    if not planes:
        raise ValueError("No positive-magnification NDPI image")
    if len(planes) > 1:
        if None in planes:
            raise ValueError("NDPI has incomplete focus offsets")
        if len({max(group) for group in planes.values()}) != 1:
            raise ValueError("Inconsistent native magnifications across NDPI focus planes")
    return planes


def focus_offsets(tiff):
    """Available focus offsets in --z-index order (nm, None if unknown)."""
    return tuple(sorted(_focus_maps(tiff)))


class NDPISource(TiffSource):
    """One 2D observation. One file per signal, one shared decoded segment cache."""

    def __init__(self, path: str | Path, *, manifest=False, series=0, z=None,
                 pixel_size=None, cache_bytes=DEFAULT_CACHE_BYTES):
        super().__init__(path, series=series, cache_bytes=cache_bytes)
        if pixel_size is not None and not isinstance(pixel_size, PixelSize):
            raise TypeError("pixel_size must be PixelSize")
        self.pixel_size_override = pixel_size
        self.manifest = manifest
        self._input_format = "ndpis" if manifest else "ndpi"
        self._requested_z = None if z is None else integer(z, "z")
        self.files = ()
        self._members = ()
        self._extra = ExitStack()

    @property
    def backing_paths(self):
        return (self.path, *self._members)

    def _open_tiff(self):
        if not self.manifest:
            return open_tiff(self.path)
        self._members = read_ndpis(self.path)
        others = tuple(
            self._extra.enter_context(open_tiff(path))
            for path in self._members[1:]
        )
        first = open_tiff(self._members[0])
        self.files = (first, *others)
        return first

    def _close(self):
        self.files = ()
        self._members = ()
        self._signals = ()
        self._groups = ()
        try:
            super()._close()
        finally:
            self._extra.close()

    @property
    def plane_selection(self):
        self._ensure_open()
        return PlaneSelection(self.z, None, 0, (id(self), self.generation))

    def series_names(self):
        return ("Baseline",)

    def inspect(self):
        if not self.manifest:
            return super().inspect()
        from omeify.ndpi_inspection import NdpisInspector
        self._ensure_open()
        if self._inspection is None:
            self._inspection = NdpisInspector.from_source(self)
        return self._inspection

    def _load_file(self, tiff):
        if self.series_index != 0:
            raise IndexError("NDPI exposes only series 0; associated images are not slides")
        self.files = self.files or (tiff,)
        groups = [_focus_maps(item) for item in self.files]
        offsets = tuple(sorted(groups[0]))
        if any(group.keys() != groups[0].keys() for group in groups[1:]):
            raise ValueError("NDPIS members have different focus offsets")
        if self._requested_z is None and len(offsets) > 1:
            raise ValueError(f"NDPI has {len(offsets)} focal planes (nm: {offsets}); "
                             "select one with --z-index or z= (zero-based, ascending)")
        self.z = self._requested_z or 0
        if self.z >= len(offsets):
            raise IndexError(f"NDPI z={self.z} outside {len(offsets)} available planes")
        self.focus_offsets_nm = offsets
        self._groups = groups
        self._load_focus(groups, offsets[self.z])

    def _load_focus(self, groups, offset: int | None) -> None:
        self.focus_nm = offset
        maps = [group[offset] for group in groups]
        self.magnifications = tuple(sorted(set().union(*maps), reverse=True))
        native = self.magnifications[0]
        if any(native not in pages for pages in maps):
            raise ValueError("NDPIS members have different native magnifications")
        self._signals = tuple(_signal(m[native], i, self.manifest) for i, m in enumerate(maps))
        levels = []
        for mag in self.magnifications:
            pages = [m[mag] for m in maps if mag in m]
            first = pages[0]
            axes, shape = first.axes, first.shape
            if self.manifest:
                # Preserve the physical samples for homogeneous color wrappers.
                # In particular, a one-member YXS page must not appear to have
                # zero planes to TiffPageSeries (it infers length from shape).
                axes = "CYX"
                shape = (len(pages), first.imagelength, first.imagewidth)
                if all(p.samplesperpixel == 3 for p in pages):
                    axes, shape = "CYXS", (*shape, 3)
            levels.append(tifffile.TiffPageSeries(pages, shape, first.dtype, axes, kind="ndpi"))
        self._series = levels[0]
        self._series.levels = levels

    def dataset_metadata(self) -> ImageMetadata:
        """Validate a common optical stack using the open files and their focus maps.

        Focus positions are plane measurements in a dataset. Keeping one
        selected offset in shared channel metadata would mislabel other planes.
        """
        if len(self.focus_offsets_nm) == 1:
            return self.metadata

        def shared(metadata: ImageMetadata, signals: tuple[_Signal, ...]) -> ImageMetadata:
            return replace(metadata, levels=metadata.levels[:1],
                           channel_metadata=tuple(item.metadata() for item in signals))

        reference = shared(self.metadata, self._signals)
        native = self._level_pages(0)[0]
        origin = tuple(_integer(native, code) for code in (65422, 65423))
        levels = self.metadata.levels
        for offset in self.focus_offsets_nm[1:]:
            # Reuse the single-observation validator on already indexed pages.
            # This temporary descriptor never opens a handle or reads pixels.
            other = NDPISource(self.path, manifest=self.manifest, cache_bytes=0)
            other._load_focus(self._groups, offset)
            metadata = other._describe()
            page = other._level_pages(0)[0]
            if (shared(metadata, other._signals) != reference
                    or tuple(_integer(page, code) for code in (65422, 65423)) != origin):
                raise ValueError("NDPI focus planes disagree on signal, geometry or calibration")
            if metadata.levels != levels or other.magnifications != self.magnifications:
                levels = levels[:1]
        if len(levels) < len(self.metadata.levels):
            warnings.warn("NDPI focal pyramids differ. Only native level zero is available "
                          "across the dataset.", PyramidWarning, stacklevel=3)
        return replace(reference, levels=levels)

    def _describe(self):
        pages = self._level_pages(0)
        rgb = self._signals[0].rgb
        size = consistent_tiff_resolution_pixel_size(pages)
        if size and any(pixel_size_from_tiff_resolution(p) is None for p in pages):
            raise ValueError("Missing calibration for a subset of NDPIS members")
        axes = "YXS" if rgb else "CYX"
        levels = self._levels(axes, len(pages), self.pixel_size_override or size)
        return ImageMetadata(
            axes=axes, shape=levels[0].shape, dtype=pages[0].dtype,
            image_type="rgb" if rgb else "multichannel",
            channel_names=tuple(signal.name for signal in self._signals),
            channel_metadata=tuple(
                dict(signal.metadata(), focus_nm=self.focus_nm) for signal in self._signals
            ),
            pixel_size=levels[0].pixel_size, levels=levels,
            icc_profile=pages[0].iccprofile if rgb else None,
        )

    def _describe_level(self, index, axes, channels, pixel_size, base_dtype):
        pages = self._level_pages(index)
        if len(pages) != channels:
            raise ValueError("Missing NDPIS channel at this magnification")
        reference = self._level_pages(0)[0]
        h, w = pages[0].imagelength, pages[0].imagewidth
        for page, signal in zip(pages, self._signals, strict=True):
            if (page.imagelength, page.imagewidth) != (h, w) or page.imagedepth != 1:
                raise ValueError("NDPIS channel geometry differs from the slide")
            if page.dtype != base_dtype or base_dtype.name not in {"uint8", "uint16"}:
                raise TypeError("NDPI requires a consistent uint8 or uint16 dtype")
            for code in (65422, 65423, 65424):
                pos = _integer(page, code)
                if (not index or pos is not None) and pos != _integer(reference, code):
                    raise ValueError(f"NDPI slide position or focus disagrees (tag {code})")
            if signal.rgb or signal.sample:
                validate_rgb_page(page, context="NDPI")
                if base_dtype.name != "uint8":
                    raise TypeError("NDPI RGB requires uint8")
            elif page.samplesperpixel != 1 or int(page.photometric) != 1 or page.extrasamples:
                raise ValueError("NDPI grayscale requires one MINISBLACK sample")
            if signal.mode in _MONO and base_dtype.name != "uint16":
                raise ValueError("Monochrome NDPI CaptureMode requires uint16 storage")
            if index:
                mode, emission = _integer(page, 65441), _number(page, 65451)
                label = page.tags.valueof(65434)
                if (
                    (mode is not None and mode != signal.mode)
                    or (emission is not None and emission != signal.emission)
                    or (not signal.rgb and isinstance(label, str) and label.strip()
                        and label.strip() != signal.name)
                ):
                    raise ValueError("NDPI reduced level has inconsistent channel metadata")
            validate_ndpi_segments(page)
        shape = (h, w, 3) if axes == "YXS" else (channels, h, w)
        step = self.magnifications[0] / self.magnifications[index]
        if index:
            # NDPI stores reduced TIFF resolutions rounded to integer pixels/unit.
            # Use the vendor magnification ratio, verified against those declarations
            # and the common full-field geometry check in TiffSource._levels.
            native = pixel_size_from_tiff_resolution(reference)
            reduced = consistent_tiff_resolution_pixel_size(pages)
            if native and reduced:
                calibrated = next(p for p in pages if pixel_size_from_tiff_resolution(p))
                factor = 10000 if int(calibrated.tags.valueof(296)) == 3 else 25400
                for axis in ("x", "y"):
                    expected = factor / (getattr(native, axis) * step)
                    actual = factor / getattr(reduced, axis)
                    if abs(expected - actual) > 1 + expected * 1e-5:
                        raise ValueError("NDPI magnification disagrees with TIFF resolution")
        size = pixel_size.scaled(step) if pixel_size else None
        return ImageLevel(index, axes, shape, size, (step, step))

    def _read_region(self, y0, y1, x0, x1, *, level, channels):
        return self.read_focus_region(y0, y1, x0, x1, z=self.z, level=level, channels=channels)

    def read_focus_region(self, y0: int, y1: int, x0: int, x1: int, *,
                          z: int, level: int, channels: tuple[int, ...]) -> np.ndarray:
        offset, mag = self.focus_offsets_nm[z], self.magnifications[level]

        def read(channel: int) -> np.ndarray:
            page = self._groups[channel][offset][mag]
            return self._page_reader(page).read_region(y0, y1, x0, x1)

        if self.metadata.axes == "YXS":
            return read(0)
        result = np.empty((len(channels), y1 - y0, x1 - x0), dtype=self.metadata.dtype)
        for dest, channel in enumerate(channels):
            region = read(channel)
            sample = self._signals[channel].sample
            result[dest] = region if sample is None else region[..., "RGB".index(sample)]
        return result
