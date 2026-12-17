"""Regional CZI input through czifile's public container and codec interfaces.

Omeify owns plane selection, canonical axes and deterministic mosaic composition.
Czifile owns the binary container, subblock decompression and BGR interpretation.
No whole-scene array, vendor SDK, intermediate file or implicit resampling is used.
"""

from __future__ import annotations

import bisect
import logging
import math
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from threading import RLock

import czifile
import numpy as np

from ._selection import normalize_channel_indices
from .base import MultichannelImage
from .dataset import PlaneReaderMixin
from .dataset_metadata import AxisInfo, DatasetLevel, selected_index, time_unit_seconds
from .file_image import FileImage
from .image_metadata import ImageLevel, ImageMetadata, integer
from .image_source import ImageSource
from .pixel_size import PixelSize
from .read_cache import DEFAULT_CACHE_BYTES, ReadCache

LOGGER = logging.getLogger(__name__)
_PLANE_AXES = "TCZ"
_GRID_CELLS = 4_000_000
# Identifier exposed by czifile's validity-mask reader. Recognizing a mask that
# its decoder cannot interpret must not turn invalid/gap pixels into measurements.
_VALID_PIXEL_MASK = bytes.fromhex("67eae3cbfc5b2b49a16aece378031448")


def _extent(entries, name):
    spans = [
        (e.start[e.dims.index(name)], e.stop[e.dims.index(name)]) if name in e.dims else (0, 1)
        for e in entries
    ]
    return min(a for a, _ in spans), max(b for _, b in spans)


def _regular_grid(entries, bounds):
    """Check the entire C/Z/T plane grid using only directory metadata.

    Coordinate-compressed occupancy handles subblocks containing several planes
    without allocating a pixel raster or expanding large contiguous axis runs.
    """
    boxes = set()
    for entry in entries:
        box = []
        for name in _PLANE_AXES:
            if name in entry.dims:
                i = entry.dims.index(name)
                box.extend((entry.start[i], entry.stop[i]))
            else:
                box.extend((0, 1))
        boxes.add(tuple(box))
    expected = math.prod(bounds[name][1] - bounds[name][0] for name in _PLANE_AXES)
    if all(all(b[i + 1] - b[i] == 1 for i in (0, 2, 4)) for b in boxes):
        complete = len(boxes) == expected
    else:
        edges = [sorted({b[i] for b in boxes} | {b[i + 1] for b in boxes}) for i in (0, 2, 4)]
        shape = tuple(len(e) - 1 for e in edges)
        if math.prod(shape) > _GRID_CELLS:
            raise NotImplementedError("CZI plane-grid validation exceeds the metadata budget")
        indices = [{value: i for i, value in enumerate(axis)} for axis in edges]
        covered = np.zeros(shape, dtype=bool)
        for box in boxes:
            covered[
                tuple(slice(indices[j][box[2 * j]], indices[j][box[2 * j + 1]]) for j in range(3))
            ] = True
        complete = bool(covered.all())
    if not complete:
        raise ValueError(
            "CZI has missing C/Z/T planes; an incomplete plane grid cannot be zero-filled"
        )


@dataclass(frozen=True)
class _Layout:
    image: object
    entries: tuple
    bounds: dict
    origin_yx: tuple[int, int]
    shape_yx: tuple[int, int]
    scale_yx: tuple[int, int]


def _layout(image, *, base=None):
    entries = tuple(sorted(image.directory_entries, key=lambda e: e.mosaic_index))
    if not entries:
        raise ValueError("CZI scene has no pixel subblocks")
    if any(entry.file_part != 0 for entry in entries):
        raise NotImplementedError(
            "Multi-file CZI has external subblocks; partial reads are refused"
        )
    if len({entry.file_position for entry in entries}) != len(entries):
        raise ValueError("Duplicate CZI subblock file positions")
    pixel_types = {entry.pixel_type for entry in entries}
    if len(pixel_types) != 1:
        raise NotImplementedError("Mixed CZI pixel types would require implicit type promotion")
    pixel_type = entries[0].pixel_type
    if pixel_type.name == "UNKNOWN":
        raise NotImplementedError("Unknown CZI pixel type cannot be interpreted as uint8")
    if pixel_type.samples not in (1, 3) or pixel_type.dtype.kind not in "uif":
        raise NotImplementedError("CZI requires real scalar pixels or packed three-sample RGB")
    if base is not None and pixel_type != base.entries[0].pixel_type:
        raise ValueError("CZI overview pixel type differs from the base image")
    dims = entries[0].dims
    if not {"X", "Y"}.issubset(dims) or len(set(dims)) != len(dims):
        raise ValueError("CZI subblocks must have unique X/Y dimensions")
    if any(e.dims != dims for e in entries):
        raise NotImplementedError(
            "CZI subblocks with inconsistent dimension layouts are unsupported"
        )
    bounds = {name: _extent(entries, name) for name in set(dims) | set(_PLANE_AXES)}
    for name in dims:
        if name not in "TCZYXS" and bounds[name][1] - bounds[name][0] != 1:
            raise NotImplementedError(f"Unsupported non-singleton CZI dimension {name!r}")
    if pixel_type.samples == 3 and bounds["C"][1] - bounds["C"][0] != 1:
        raise NotImplementedError("Packed RGB CZI must have one logical channel")
    if any(int(e.compression) > 999 for e in entries):
        raise NotImplementedError(
            "CZI SYSTEMRAW data is not a supported decoded pixel representation"
        )
    scales = set()
    duplicate = set()
    for entry in entries:
        if any(s <= 0 or ss <= 0 for s, ss in zip(entry.shape, entry.stored_shape, strict=True)):
            raise ValueError("CZI subblock dimensions must be positive")
        if any(
            s != ss
            for d, s, ss in zip(dims, entry.shape, entry.stored_shape, strict=True)
            if d not in "YX"
        ):
            raise NotImplementedError("CZI resampling outside X/Y is unsupported")
        scale = []
        for name in "YX":
            i = dims.index(name)
            n, stored = entry.shape[i], entry.stored_shape[i]
            if n % stored or n // stored < 1:
                raise NotImplementedError(
                    "CZI stored/logical sampling requires unsupported resampling"
                )
            scale.append(n // stored)
        scales.add(tuple(scale))
        key = (entry.start, entry.shape, entry.stored_shape, entry.mosaic_index)
        if key in duplicate:
            raise ValueError("Duplicate CZI subblock coordinates")
        duplicate.add(key)
    if len(scales) != 1:
        raise ValueError("CZI subblocks do not share one X/Y sampling scale")
    scale_yx = scales.pop()
    if base is None and scale_yx != (1, 1):
        raise NotImplementedError(
            "CZI base stored/logical sizes differ; implicit resampling is refused"
        )
    if base is not None and (
        scale_yx == (1, 1) or any(bounds[n] != base.bounds[n] for n in _PLANE_AXES)
    ):
        raise ValueError("CZI overview must reduce X/Y and preserve the base C/Z/T grid")
    origin = tuple(bounds[n][0] for n in "YX")
    shape = [0, 0]
    for entry in entries:
        for j, name in enumerate("YX"):
            i = dims.index(name)
            start = entry.start[i] - origin[j]
            if start % scale_yx[j]:
                raise ValueError("CZI overview tiles do not align to one native sampling grid")
            shape[j] = max(shape[j], start // scale_yx[j] + entry.stored_shape[i])
    _regular_grid(entries, bounds)
    return _Layout(image, entries, bounds, origin, tuple(shape), scale_yx)


def _spatial_scales(root, *, warn=True):
    """Normalize the same XY/Z distance declarations for readers and diagnostics."""
    scales = {}
    invalid = set()
    if root is None:
        return scales
    for element in root.findall(".//Scaling/Items/Distance"):
        name = element.get("Id")
        if name not in {"X", "Y", "Z"}:
            continue
        text = element.findtext("Value")
        if text is None:
            continue
        # CZI stores meters; DefaultUnitFormat is display only. Zero and other
        # invalid values cannot establish a physical length, but do not invalidate
        # the pixel raster. Leave the axis unknown and let the writer/operation
        # enforce its calibration contract (including explicit overrides).
        try:
            value = float(text) * 1e6
        except (ValueError, OverflowError):
            invalid.add(name)
            continue
        if not math.isfinite(value) or value <= 0:
            invalid.add(name)
            continue
        if name in scales and not math.isclose(value, scales[name], rel_tol=1e-9):
            raise ValueError(f"Conflicting CZI {name} calibration declarations")
        scales[name] = value
    for name in sorted(invalid):
        # Do not silently prefer a usable declaration over an invalid duplicate.
        scales.pop(name, None)
        if warn:
            LOGGER.warning("CZI %s calibration is invalid; treating it as unknown", name)
    return scales


def _calibration(root):
    scales = _spatial_scales(root)
    if root is None:
        return scales, None
    intervals = []
    for span in root.findall(".//Interval/TimeSpan"):
        text = span.findtext("Value")
        if text is None:
            continue
        value = float(text)
        if not math.isfinite(value) or value < 0:
            raise ValueError("CZI time interval must be finite and nonnegative")
        if value == 0:
            continue
        unit = span.findtext("DefaultUnitFormat")
        if not unit:
            continue  # Unknown unit is not an implied number of seconds.
        seconds = value * time_unit_seconds(unit)
        if not math.isfinite(seconds):
            raise ValueError("CZI time interval is not finite in seconds")
        intervals.append(seconds)
    if intervals and any(not math.isclose(v, intervals[0], rel_tol=1e-9) for v in intervals):
        raise NotImplementedError("CZI declares multiple different acquisition intervals")
    return scales, intervals[0] if intervals else None


def _channels(root, *, start, count, rgb):
    if rgb:
        return ("RGB",), (None,)
    records = {}
    if root is not None:
        for node in root.findall(".//Information/Image/Dimensions/Channels/Channel"):
            identifier = node.get("Id", "")
            try:
                index = int(identifier.rsplit(":", 1)[-1])
            except ValueError:
                continue
            name = node.get("Name") or node.findtext("Name")
            record = (name.strip() if name and name.strip() else None, identifier or None)
            if index in records and records[index] != record:
                raise ValueError("Conflicting CZI channel declarations")
            records[index] = record
    names, ids = [], []
    for index in range(start, start + count):
        name, identifier = records.get(index, (None, None))
        names.append(name or f"Channel {index + 1}")
        ids.append(identifier)
    return tuple(names), tuple(ids)


class CziSource(ImageSource):
    """One local CZI scene, shared by 2D readers and multidimensional sessions.

    Only intersecting native subblocks are decoded. ``cache_bytes`` bounds retained
    decoded pixels and masks, excluding metadata, requested arrays and codec scratch.
    Mosaic gaps are zero background; higher M indices overwrite lower ones, with
    file directory order breaking ties. Missing C/Z/T planes are rejected on open.
    """

    supports_prefetch = False
    mosaic_fill_value = 0
    mosaic_overlap_policy = "higher mosaic index, then file directory order"

    _input_format = "czi"

    def __init__(
        self,
        path,
        *,
        series=0,
        z=None,
        t=None,
        cache_bytes=DEFAULT_CACHE_BYTES,
        _allow_default_selection=False,
    ):
        super().__init__()
        if "://" in str(path):
            raise ValueError("CZI input requires a local self-contained file")
        self.path = Path(path).absolute()
        self.series_index = integer(series, "series")
        # Implicit singleton indices apply only to the current open session.
        self._requested_z, self._requested_t = z, t
        self._allow_default_selection = _allow_default_selection
        self._block_cache = ReadCache(cache_bytes)
        self._read_lock = RLock()
        self._czi = None
        self.scene = None
        self.scene_keys = ()
        self.scene_coordinate = None
        self.native_levels = ()
        self._layouts = ()
        self._plane_indices = OrderedDict()
        self.pyramid_issues = ()
        self.ambiguous_timestamps = False

    @property
    def backing_paths(self):
        return (self.path,)

    def _open(self):
        self._czi = czifile.CziFile(self.path, squeeze=False)
        self._czi.maxcache = 0  # The source-wide byte-bounded ReadCache is authoritative.
        if self._czi.header.update_pending:
            raise ValueError(
                "CZI has an unfinished update; finalize the acquisition before reading"
            )
        if self._czi.header.file_part != 0:
            raise NotImplementedError("Multi-file CZI is unsupported")
        position = self._czi.header.directory_position
        if position:
            directory = czifile.CziSegment(self._czi, position).data()
            if not isinstance(directory, czifile.CziSubBlockDirectorySegmentData):
                raise ValueError("CZI header does not point to a subblock directory")
            if any(e.file_part != 0 for e in directory.entries):
                raise NotImplementedError(
                    "Multi-file CZI has external subblocks; partial reads are refused"
                )
            if len({e.file_position for e in directory.entries}) != len(directory.entries):
                raise ValueError("Duplicate CZI subblock file positions")
        self.scene_keys = tuple(sorted(self._czi.scenes))
        if self.series_index >= len(self.scene_keys):
            raise IndexError(
                f"CZI series {self.series_index} is outside {len(self.scene_keys)} scenes"
            )
        self.scene_coordinate = self.scene_keys[self.series_index]
        self.scene = self._czi.scenes[self.scene_coordinate]
        base = _layout(self.scene)
        layouts, issues = [base], []
        for stored_index, native in enumerate(self.scene.levels[1:], 1):
            try:
                candidate = _layout(native, base=base)
                if any(
                    a > b for a, b in zip(candidate.shape_yx, layouts[-1].shape_yx, strict=True)
                ):
                    raise ValueError("CZI overview dimensions increase")
            except (ValueError, TypeError, NotImplementedError) as error:
                message = f"Excluded CZI stored overview {stored_index}: {error}"
                issues.append(message)
                LOGGER.warning(message)
            else:
                layouts.append(candidate)
        self._layouts = tuple(layouts)
        self.native_levels = tuple(item.image for item in layouts)
        self.pyramid_issues = tuple(issues)
        self._scales, self._time_increment = _calibration(self._czi.xml_element)
        self._sizes = {n: base.bounds[n][1] - base.bounds[n][0] for n in _PLANE_AXES}
        self.z = selected_index(
            self._axis_info("Z"), self._requested_z, name="Z", default=self._allow_default_selection
        )
        self.t = selected_index(
            self._axis_info("T"), self._requested_t, name="T", default=self._allow_default_selection
        )
        rgb = base.entries[0].pixel_type.samples == 3
        axes = "YXS" if rgb else "CYX" if "C" in base.entries[0].dims else "YX"
        names, ids = _channels(
            self._czi.xml_element,
            start=base.bounds["C"][0],
            count=1 if rgb else self._sizes["C"],
            rgb=rgb,
        )
        pixel_size = (
            PixelSize(self._scales["X"], self._scales["Y"], "µm")
            if {"X", "Y"}.issubset(self._scales)
            else None
        )
        if ("X" in self._scales) != ("Y" in self._scales):
            LOGGER.warning(
                "CZI has incomplete X/Y calibration; supply an explicit pixel-size override"
            )
        levels = []
        for index, layout in enumerate(layouts):
            shape = (
                (self._sizes["C"], *layout.shape_yx)
                if axes == "CYX"
                else (*layout.shape_yx, 3)
                if rgb
                else layout.shape_yx
            )
            fy, fx = layout.scale_yx
            size = (
                None
                if pixel_size is None
                else PixelSize(pixel_size.x * fx, pixel_size.y * fy, "µm")
            )
            offset = tuple(a - b for a, b in zip(layout.origin_yx, base.origin_yx, strict=True))
            levels.append(ImageLevel(index, axes, shape, size, (fy, fx), offset_yx=offset))
        self._metadata = ImageMetadata(
            axes,
            levels[0].shape,
            base.entries[0].pixel_type.dtype,
            image_type="rgb" if rgb else "multichannel",
            channel_names=names,
            channel_source_ids=ids,
            pixel_size=pixel_size,
            levels=tuple(levels),
        )
        self.ambiguous_timestamps = self._sizes["T"] > 1 and any(
            a.name == "TimeStamps" for a in self._czi.attachment_directory
        )
        if self.ambiguous_timestamps:
            LOGGER.warning(
                "CZI TimeStamps units are producer-specific; multi-T export is refused "
                "until their timing can be interpreted without guessing"
            )

    def _axis_info(self, name):
        if name not in self._layouts[0].entries[0].dims:
            return None
        if name == "Z":
            scale, unit = self._scales.get("Z"), "µm"
        else:
            scale, unit = self._time_increment, "s"
        return AxisInfo(
            name,
            self._sizes[name],
            "space" if name == "Z" else "time",
            unit if scale is not None else None,
            scale,
        )

    @property
    def dataset_levels(self):
        self._ensure_open()
        result = []
        for level in self.metadata.levels:
            axes = []
            if (time := self._axis_info("T")) is not None:
                axes.append(time)
            if self.metadata.axes == "CYX":
                axes.append(AxisInfo("C", self.metadata.logical_channel_count, "channel"))
            if (depth := self._axis_info("Z")) is not None:
                axes.append(depth)
            size = level.pixel_size
            for j, name in enumerate("YX"):
                axes.append(
                    AxisInfo(
                        name,
                        level.spatial_shape[j],
                        "space",
                        "µm" if size else None,
                        (size.y, size.x)[j] if size else None,
                    )
                )
            if self.metadata.axes == "YXS":
                axes.append(AxisInfo("S", 3, "channel"))
            first = replace(level, index=0, downsample_yx=(1.0, 1.0), offset_yx=(0.0, 0.0))
            metadata = replace(
                self.metadata, shape=first.shape, pixel_size=first.pixel_size, levels=(first,)
            )
            result.append(DatasetLevel(level.index, tuple(axes), metadata))
        return tuple(result)

    def plane_metadata(self, *, z=None, t=None, level=0):
        self._ensure_open()
        selected_index(self._axis_info("Z"), z, name="Z")
        selected_index(self._axis_info("T"), t, name="T")
        descriptor = self.metadata.level(level)
        if descriptor.index == 0:
            return self.metadata
        first = replace(descriptor, index=0, downsample_yx=(1.0, 1.0), offset_yx=(0.0, 0.0))
        return replace(
            self.metadata, shape=first.shape, pixel_size=first.pixel_size, levels=(first,)
        )

    def _index(self, level, z, t, channel):
        key = (level, z, t, channel)
        index = self._plane_indices.get(key)
        if index is not None:
            self._plane_indices.move_to_end(key)
            return index
        layout = self._layouts[level]
        selected = dict(zip(_PLANE_AXES, (t or 0, channel, z or 0), strict=True))
        selected = {n: i + layout.bounds[n][0] for n, i in selected.items()}
        placed = []
        for order, entry in enumerate(layout.entries):
            if any(
                not entry.start[entry.dims.index(n)] <= value < entry.stop[entry.dims.index(n)]
                for n, value in selected.items()
                if n in entry.dims
            ):
                continue
            y, x = (entry.dims.index(n) for n in "YX")
            y0 = (entry.start[y] - layout.origin_yx[0]) // layout.scale_yx[0]
            x0 = (entry.start[x] - layout.origin_yx[1]) // layout.scale_yx[1]
            placed.append((x0, y0, entry.stored_shape[x], entry.stored_shape[y], order, entry))
        placed.sort(key=lambda item: item[0])
        index = (tuple(p[0] for p in placed), tuple(placed), max(p[2] for p in placed), selected)
        self._plane_indices[key] = index
        while len(self._plane_indices) > 32:
            self._plane_indices.popitem(last=False)
        return index

    def _decode(self, entry):
        # read_segment_data() reuses the directory entry in its optimized path;
        # parse the segment independently to validate its own inline header.
        subblock = czifile.CziSegment(self._czi, entry.file_position).data()
        if not isinstance(subblock, czifile.CziSubBlockSegmentData):
            raise ValueError("CZI directory references a non-image segment")
        actual = subblock.directory_entry
        for name in (
            "pixel_type",
            "compression",
            "dims",
            "start",
            "shape",
            "stored_shape",
            "mosaic_index",
            "scene_index",
            "file_part",
        ):
            if getattr(actual, name) != getattr(entry, name):
                raise ValueError(f"CZI directory and subblock disagree about {name}")
        pixels = subblock.data(copy=True)
        if pixels.shape != entry.stored_shape or pixels.dtype != entry.pixel_type.dtype:
            raise ValueError("Decoded CZI subblock shape/type disagrees with its directory")
        mask = subblock.mask() if subblock.attachment_size >= 32 else None
        if subblock.attachment_size > 0 and mask is None:
            # The upstream mask API returns None for unknown representations as
            # well as for absent masks. Distinguish those cases without duplicating
            # its mask parser or codec. Access is serialized by _read_lock.
            handle = self._czi.filehandle
            handle.seek(subblock.data_offset + subblock.data_size)
            header_size = min(32, subblock.attachment_size)
            header = handle.read(header_size)
            if len(header) != header_size:
                raise ValueError("Truncated CZI subblock attachments")
            if header[:16] == _VALID_PIXEL_MASK or header[16:32] == _VALID_PIXEL_MASK:
                raise ValueError("Unsupported or malformed CZI validity mask")
        if mask is not None:
            expected = tuple(entry.stored_shape[entry.dims.index(n)] for n in "YX")
            if mask.shape != expected or mask.dtype != np.dtype(bool):
                raise ValueError("CZI subblock validity mask does not match its stored pixels")
        return pixels, mask

    def read_plane_region(self, y0, y1, x0, x1, *, z, t, level, channels, speculative=False):
        self._ensure_open()
        descriptor = self.metadata.level(level)
        z = selected_index(self._axis_info("Z"), z, name="Z")
        t = selected_index(self._axis_info("T"), t, name="T")
        y0, y1, x0, x1 = (integer(v, "region bound") for v in (y0, y1, x0, x1))
        h, w = descriptor.spatial_shape
        if not (y0 <= y1 <= h and x0 <= x1 <= w):
            raise ValueError("CZI region is outside the selected level")
        channels = tuple(normalize_channel_indices(channels, self.metadata.logical_channel_count))
        axes = self.metadata.axes
        if axes != "CYX" and channels != (0,):
            raise ValueError("A scalar or RGB CZI image permits only logical channel zero")
        shape = (y1 - y0, x1 - x0)
        shape = (
            (len(channels), *shape) if axes == "CYX" else (*shape, 3) if axes == "YXS" else shape
        )
        output = np.zeros(shape, dtype=self.metadata.dtype)
        if y0 == y1 or x0 == x1:
            return output
        with self._read_lock:
            self._ensure_open()
            for output_channel, channel in enumerate(channels):
                starts, placed, max_width, selected = self._index(level, z, t, channel)
                lo = bisect.bisect_right(starts, x0 - max_width)
                hi = bisect.bisect_left(starts, x1)
                candidates = (
                    p for p in placed[lo:hi] if p[0] + p[2] > x0 and p[1] < y1 and p[1] + p[3] > y0
                )
                for bx, by, bw, bh, _, entry in sorted(candidates, key=lambda p: p[4]):
                    pixels, mask = self._block_cache.load(
                        entry.file_position,
                        lambda e=entry: self._decode(e),
                        speculative=speculative,
                    )
                    selection = tuple(
                        slice(None)
                        if name in "YXS"
                        else selected.get(name, entry.start[i]) - entry.start[i]
                        for i, name in enumerate(entry.dims)
                    )
                    plane = pixels[selection]
                    remaining = tuple(n for n in entry.dims if n in "YXS")
                    plane = plane.transpose(tuple(remaining.index(n) for n in "YXS"))
                    if axes != "YXS":
                        plane = plane[..., 0]
                    ay0, ay1, ax0, ax1 = (
                        max(y0, by),
                        min(y1, by + bh),
                        max(x0, bx),
                        min(x1, bx + bw),
                    )
                    source = plane[ay0 - by : ay1 - by, ax0 - bx : ax1 - bx]
                    target = output[output_channel] if axes == "CYX" else output
                    target = target[ay0 - y0 : ay1 - y0, ax0 - x0 : ax1 - x0]
                    if mask is None:
                        target[...] = source
                    else:
                        valid = mask[ay0 - by : ay1 - by, ax0 - bx : ax1 - bx]
                        np.copyto(
                            target, source, where=valid[..., None] if axes == "YXS" else valid
                        )
        return output

    def _read_region(self, y0, y1, x0, x1, *, level, channels):
        return self.read_plane_region(
            y0, y1, x0, x1, z=self.z, t=self.t, level=level, channels=channels
        )

    def validate_export_timing(self, *, size_t):
        if size_t > 1 and self.ambiguous_timestamps:
            raise NotImplementedError(
                "CZI TimeStamps units are unspecified; multi-T export cannot "
                "preserve actual timing without a producer-specific interpretation"
            )

    def clear_cache(self):
        self._ensure_open()
        with self._read_lock:
            self._block_cache.clear()

    def cache_info(self):
        return self._block_cache.info()

    def series_names(self):
        return tuple(f"Scene {key}" for key in self.scene_keys)

    def series_name(self):
        return self.series_names()[self.series_index]

    def inspect(self):
        from omeify.czi_inspection import CziInspector

        self._ensure_open()
        return CziInspector.from_source(self)

    def _close(self):
        with self._read_lock:
            self._block_cache.clear()
            self._plane_indices.clear()
            self._metadata = None
            self._layouts = self.native_levels = self.scene_keys = ()
            self.scene = None
            if self._czi is not None:
                self._czi.close()
                self._czi = None


class CZIReader(PlaneReaderMixin, FileImage, MultichannelImage):
    """Read a CZI scene as an ordinary regional Image, with explicit Z/T choice."""

    input_format_description = "ZEISS CZI"

    def __init__(self, path, *, series=0, z=None, t=None, cache_bytes=DEFAULT_CACHE_BYTES):
        super().__init__(CziSource(path, series=series, z=z, t=t, cache_bytes=cache_bytes))

    @property
    def source_byte_order(self):
        self._ensure_open()
        return "little"
