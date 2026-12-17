"""Multidimensional source sessions that yield ordinary immutable 2D Images.

This is a source/navigation surface, not a replacement Image or a renderer.
Existing Image axes/shapes/read_region/asarray/writer contracts are unchanged.
"""
from __future__ import annotations

from concurrent.futures import CancelledError
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, RLock
from typing import Self
from weakref import WeakSet

import numpy as np

from ._selection import normalize_channel_indices
from .base import _semantic_image
from .dataset_metadata import selected_index
from .dataset_source import check_dataset_source, validate_dataset_levels
from .formats import InputFormat, InputSelection, SourceSelection, check_image_type
from .image_metadata import integer
from .spec import ImageType
from .image_source import ImageSource
from .prefetch import PlaneRequest, PrefetchPolicy, PrefetchQueue
from .read_cache import DEFAULT_CACHE_BYTES


@dataclass(frozen=True, slots=True)
class PlaneSelection:
    z: int | None
    t: int | None
    native_level: int
    session: tuple[int, int]


class _DatasetPlaneSource(ImageSource):
    def __init__(self, dataset, z, t, level, metadata):
        super().__init__(metadata)
        self.dataset = dataset
        self._input_format = dataset.input_format
        self._session = dataset.generation
        self.plane_selection = PlaneSelection(z, t, level, dataset.identity)
        self._source_selection = SourceSelection._from_source(dataset._source, self.plane_selection)
        self._level_map = dataset._plane_level_map(level)

    @property
    def is_open(self):
        return (self._is_open and self.dataset.is_open and
                self._session == self.dataset.generation)

    @property
    def backing_paths(self):
        return self.dataset.backing_paths

    def _open(self):
        self.dataset._ensure_session(self._session)

    def _read_region(self, y0, y1, x0, x1, *, level, channels):
        self.dataset._ensure_session(self._session)
        selected = self.plane_selection
        return self.dataset._read(PlaneRequest((y0, y1, x0, x1), selected.z, selected.t,
                                               self._level_map[level], channels))

    def clear_cache(self):
        self.dataset.clear_cache()


class _ReadGate:
    def __init__(self):
        self.condition = Condition()
        self.foreground = 0
        self.sessions = WeakSet()


class ImageDataset:
    """One source session with Z/T metadata and shared regional I/O.

    ``plane()`` returns an unopened, borrowed ordinary Image. Close the dataset
    only after all consumers are finished. ``levels`` describes *source* levels;
    a plane Image's levels include only plane-preserving resolutions. No pixels
    are read merely to open or select a plane. Background work is opt-in through
    ``prefetch`` or ``hint_navigation``; it is never enabled by construction.
    """
    def __init__(self, source, *, owns_source=True, require_image_type: ImageType | None = None):
        check_dataset_source(source)
        if not isinstance(owns_source, bool):
            raise TypeError("owns_source must be boolean")
        self._source = source
        self._owns_source = owns_source
        self._required_image_type = require_image_type
        self._active = False
        self._generation = 0
        self._source_generation = -1
        self._context_active = False
        self._levels = ()
        self._prefetch = None
        parent = getattr(source, "parent", None)
        gate = getattr(source, "_dataset_gate", None)
        if gate is None:
            gate = parent._gate if parent is not None else _ReadGate()
            source._dataset_gate = gate
        self._gate = gate
        gate.sessions.add(self)
        self._condition = gate.condition
        self._lock = getattr(source, "_read_lock", RLock())

    @property
    def generation(self):
        return self._generation

    @property
    def identity(self):
        self._ensure_open()
        return id(self._source), self._source_generation

    @property
    def is_open(self):
        return (self._active and self._source.is_open and
                self._source_generation == self._source.generation)

    def _ensure_open(self):
        if not self.is_open:
            raise RuntimeError("Dataset is closed or belongs to an earlier source session")

    def _ensure_session(self, generation):
        self._ensure_open()
        if generation != self._generation:
            raise RuntimeError("Plane belongs to an earlier dataset session")

    def open(self) -> Self:
        if self._active:
            self._ensure_open()
            return self
        if self._owns_source:
            self._source.open()
        elif not self._source.is_open:
            raise RuntimeError("Borrowed source must already be open")
        try:
            levels = validate_dataset_levels(self._source.dataset_levels)
            check_image_type(levels[0].plane_metadata.image_type, self._required_image_type)
            self._levels = levels
        except BaseException:
            if self._owns_source:
                self._source.close()
            raise
        self._source_generation = self._source.generation
        self._active = True
        self._generation += 1
        return self

    def _stop_prefetch(self, *, shared=False):
        sessions = tuple(self._gate.sessions) if shared else (self,)
        for session in sessions:
            queue, session._prefetch = session._prefetch, None
            if queue is not None:
                queue.cancel()
                with self._condition:
                    self._condition.notify_all()
                queue.close()

    def close(self):
        # Only a physical owner releases shared resources. Borrowed dataset
        # closure stops its own predictor without ending an unrelated session.
        physical_owner = self._owns_source and not hasattr(self._source, "parent")
        self._stop_prefetch(shared=physical_owner)
        with self._lock:
            if self._active:
                self._active = False
                self._generation += 1
                if self._owns_source:
                    self._source.close()
                self._levels = ()

    def __enter__(self):
        if self._context_active:
            raise RuntimeError("Nested contexts on the same dataset are not supported")
        self.open()
        self._context_active = True
        return self

    def __exit__(self, *args):
        self._context_active = False
        self.close()

    @property
    def levels(self):
        """Usable native resolutions; unsafe TIFF reduced levels are excluded."""
        self._ensure_open()
        return self._levels

    @property
    def axes(self):
        """Canonical *logical* block axes, independent of stored dimension order.

        Dataset blocks retain T and Z as singleton dimensions when the source
        omits them. C denotes logical scalar channels; RGB uses S samples.
        See native_axes/native_shape for the actual storage organization.
        """
        plane_axes = self.levels[0].plane_metadata.axes
        return "TCZYX" if plane_axes == "CYX" else "TZYXS" if plane_axes == "YXS" else "TZYX"

    @property
    def shape(self):
        """Canonical logical shape, matching a complete ``read_block`` result."""
        level = self.levels[0]
        sizes = {axis.name: axis.size for axis in level.axes}
        sizes.setdefault("T", 1)
        sizes.setdefault("Z", 1)
        sizes["C"] = level.plane_metadata.logical_channel_count
        sizes["S"] = level.plane_metadata.samples_per_pixel
        return tuple(sizes[axis] for axis in self.axes)

    def _storage_source(self):
        """Root source behind any borrowed dataset selections/metadata views."""
        source = self._source
        while hasattr(source, "parent"):
            source = source.parent._source
        return source

    @property
    def input_format(self) -> InputFormat | None:
        """Resolved storage family of this dataset, including selected views."""
        self._ensure_open()
        return getattr(self._storage_source(), "_input_format", None)

    @property
    def series_index(self) -> int:
        """Zero-based ordinal of the open series in its source collection."""
        self._ensure_open()
        return getattr(self._storage_source(), "series_index", 0)

    @property
    def series_names(self) -> tuple[str | None, ...]:
        """Advertised series in source order, including unnamed or unvalidated entries.

        Uses the current session. Standalone arrays have one unnamed series.
        Use describe_source() to validate other series before opening them.
        """
        self._ensure_open()
        names = getattr(self._storage_source(), "series_names", None)
        return (None,) if names is None else tuple(names() if callable(names) else names)

    @property
    def native_axes(self):
        """Original source storage order, not normalized block order.

        For OME-TIFF this is the selected tifffile series layout; for OME-Zarr
        it is the declared native array layout. Dataset selections can change
        logical shape without changing the underlying physical array.
        """
        self._ensure_open()
        source = self._storage_source()
        if hasattr(source, "native_levels"):
            return str(source.native_levels[0].axes)
        parsed = getattr(source, "parsed", None)
        if parsed is not None:
            return "".join(parsed.native_axes).upper()
        return getattr(source, "native_axes", self.levels[0].axis_names)

    @property
    def native_shape(self):
        """Original source storage dimensions in native_axes order."""
        self._ensure_open()
        source = self._storage_source()
        if hasattr(source, "native_levels"):
            return tuple(source.native_levels[0].shape)
        if getattr(source, "parsed", None) is not None:
            return tuple(source.arrays[0].shape)
        if hasattr(source, "array"):
            return tuple(source.array.shape)
        return self.levels[0].shape

    @property
    def dtype(self):
        return self.levels[0].plane_metadata.dtype

    @property
    def image_type(self):
        return self.levels[0].plane_metadata.image_type

    @property
    def channel_names(self):
        return self.levels[0].plane_metadata.channel_names

    @property
    def backing_paths(self):
        return self._source.backing_paths

    def axis_info(self, name: str, *, native_level=0):
        native_level = integer(native_level, "native level")
        if native_level >= len(self.levels):
            raise IndexError("Native level outside pyramid")
        return self.levels[native_level].axis(name)

    def _plane_level_map(self, native_level):
        if native_level != 0:
            return (native_level,)
        selected = getattr(self._source, "plane_level_indices", None)
        if selected is not None:
            return tuple(selected)
        parsed = getattr(self._source, "parsed", None)
        return parsed.level_indices if parsed is not None else tuple(range(len(self.levels)))

    def plane(self, *, z=None, t=None, native_level=0):
        """Borrow a 2D Image from a stored resolution, with an immutable Z/T choice.

        ``native_level=0`` offers its exact-plane XY pyramid; nonzero native
        levels select the actual stored coarse observation. The Z index always
        belongs to the selected native level. Image.read_region(level=...) has
        a *different* 2D-relative level index, intentionally left unchanged.
        """
        self._ensure_open()
        native_level = integer(native_level, "native level")
        z = selected_index(self.axis_info("Z", native_level=native_level), z, name="Z")
        t = selected_index(self.axis_info("T", native_level=native_level), t, name="T")
        with self._lock:
            self._ensure_open()
            metadata = self._source.plane_metadata(z=z, t=t, level=native_level)
        return _semantic_image(_DatasetPlaneSource(self, z, t, native_level, metadata))

    @contextmanager
    def _demand(self):
        with self._condition:
            self._gate.foreground += 1
        try:
            with self._lock:
                self._ensure_open()
                yield
        finally:
            with self._condition:
                self._gate.foreground -= 1
                self._condition.notify_all()

    def _read(self, request, *, speculative=False, cancelled=None):
        if not speculative:
            with self._demand():
                return self._source.read_plane_region(*request.bounds, z=request.z, t=request.t,
                    level=request.native_level, channels=request.channels, speculative=False)
        with self._condition:
            self._condition.wait_for(lambda: not self._gate.foreground or cancelled())
        if cancelled():
            raise CancelledError()
        with self._lock:
            self._ensure_open()
            if cancelled():
                raise CancelledError()
            return self._source.read_plane_region(*request.bounds, z=request.z, t=request.t,
                level=request.native_level, channels=request.channels, speculative=True)

    def _normalize_request(self, request):
        with self.plane(z=request.z, t=request.t, native_level=request.native_level) as plane:
            y0, y1, x0, x1 = request.bounds
            h, w = plane.levels[0].spatial_shape
            if not (0 <= y0 <= y1 <= h and 0 <= x0 <= x1 <= w):
                raise ValueError("Prefetch region is outside the selected plane")
            channels = tuple(normalize_channel_indices(request.channels, plane.channel_count))
            if plane.axes != "CYX" and channels != (0,):
                raise ValueError("RGB/label/single-plane images allow only logical channel zero")
            selection = plane._source.plane_selection
            return PlaneRequest(request.bounds, selection.z, selection.t, request.native_level, channels)

    def _estimate(self, request):
        request = self._normalize_request(request)
        y0, y1, x0, x1 = request.bounds
        if y0 == y1 or x0 == x1:
            return 0
        estimate = getattr(self._source, "estimate_read", None)
        if estimate is not None:
            return estimate(request)
        arrays = getattr(self._source, "arrays", None)
        if arrays is not None:
            array = arrays[request.native_level]
            native = self._source.parsed.native_axes
            extent = dict(y=(y0, y1), x=(x0, x1))
            count = 1
            for i, name in enumerate(native):
                chunk = array.chunks[i]
                if name in extent:
                    lo, hi = extent[name]
                    count *= (hi - 1) // chunk - lo // chunk + 1
            if "c" in native:
                width = array.chunks[native.index("c")]
                wanted = range(3) if self.image_type == "rgb" else request.channels
                count *= len({c // width for c in wanted})
            return count * int(np.prod(array.chunks, dtype=object)) * self.dtype.itemsize
        pages_for = getattr(self._source, "_pages_for", None)
        if pages_for is not None:
            pages = pages_for(request.z, request.t, request.native_level)
            total = 0
            for c in request.channels:
                page = pages[c]
                bh = page.tilelength if page.is_tiled else page.rowsperstrip or page.imagelength
                bw = page.tilewidth if page.is_tiled else page.imagewidth
                total += (((y1 - 1) // bh - y0 // bh + 1) *
                          ((x1 - 1) // bw - x0 // bw + 1) * bh * bw *
                          page.samplesperpixel * self.dtype.itemsize)
            return total
        return (y1-y0) * (x1-x0) * len(request.channels) * self.dtype.itemsize * (3 if self.image_type == "rgb" else 1)

    def prefetch(self, requests, *, policy=None):
        """Explicitly enable bounded read-ahead; returns completion Futures.

        Each call supersedes older pending predictions. Errors remain available in
        the Futures and prefetch_info(); demanded reads still receive real errors.
        """
        self._ensure_open()
        if not getattr(self._source, "supports_prefetch", False):
            raise NotImplementedError("This source has not opted into worker-thread prefetch")
        policy = PrefetchPolicy() if policy is None else policy
        if not isinstance(policy, PrefetchPolicy):
            raise TypeError("policy must be PrefetchPolicy")
        if self._prefetch is not None and self._prefetch.policy != policy:
            self._prefetch.close()
            self._prefetch = None
        if self._prefetch is None:
            def execute(request, cancelled):
                self._read(self._normalize_request(request), speculative=True, cancelled=cancelled)
            self._prefetch = PrefetchQueue(execute, self._estimate, policy)
        return self._prefetch.submit(requests)

    def hint_navigation(self, request: PlaneRequest, *, axis, direction=1, count=1, policy=None):
        """Predict adjacent Z/T viewports from caller intent, not whole planes."""
        if axis.upper() not in {"Z", "T"}:
            raise ValueError("Navigation axis must be Z or T")
        if isinstance(direction, bool) or direction not in {-1, 1}:
            raise ValueError("direction must be -1 or 1")
        count = integer(count, "lookahead", minimum=1)
        policy = PrefetchPolicy() if policy is None else policy
        if count > policy.max_pending:
            raise ValueError("lookahead exceeds max_pending")
        request = self._normalize_request(request)
        info = self.axis_info(axis, native_level=request.native_level)
        if info is None or info.size == 1:
            return ()
        current = request.z if axis.upper() == "Z" else request.t
        plans = []
        for step in range(1, count + 1):
            target = current + direction * step
            if 0 <= target < info.size:
                plans.append(PlaneRequest(request.bounds,
                    target if axis.upper() == "Z" else request.z,
                    target if axis.upper() == "T" else request.t,
                    request.native_level, request.channels))
        return self.prefetch(plans, policy=policy)

    def hint_pan(self, request: PlaneRequest, *, dx=0, dy=0, distance=256, policy=None):
        """Explicitly prefetch leading XY strips; ordinary pan/read calls do not predict."""
        if any(isinstance(v, bool) or v not in (-1, 0, 1) for v in (dx, dy)):
            raise ValueError("Pan directions must be -1, 0, or 1")
        distance = integer(distance, "distance", minimum=1)
        request = self._normalize_request(request)
        level = self.levels[request.native_level]
        h, w = level.plane_metadata.levels[0].spatial_shape
        y0,y1,x0,x1 = request.bounds
        bounds = []
        if dx > 0 and x1 < w: bounds.append((y0,y1,x1,min(w,x1+distance)))
        if dx < 0 and x0 > 0: bounds.append((y0,y1,max(0,x0-distance),x0))
        if dy > 0 and y1 < h: bounds.append((y1,min(h,y1+distance),x0,x1))
        if dy < 0 and y0 > 0: bounds.append((max(0,y0-distance),y0,x0,x1))
        return self.prefetch([PlaneRequest(b,request.z,request.t,request.native_level,request.channels)
                              for b in bounds],policy=policy)

    def locate_plane(self, *, z=None, t=None, native_level):
        """Report an explicit nearest native-level Z sample, never select it implicitly.

        Returns requested/actual indices and coordinates. A coarse voxel's support
        or kernel is not inferred merely from its coordinate transform.
        """
        import math
        from types import MappingProxyType
        native_level = integer(native_level, "native level")
        z = selected_index(self.axis_info("Z"), z, name="Z")
        t = selected_index(self.axis_info("T"), t, name="T")
        target = self.levels[native_level]  # range validation is intentional
        source_z, target_z = self.axis_info("Z"), target.axis("Z")
        actual, requested, coordinate = z, None, None
        if source_z is not None:
            requested = source_z.coordinate(z)
            if not target.plane_preserving:
                if (requested is None or target_z is None or target_z.scale is None or
                        target_z.origin is None or target_z.unit != source_z.unit):
                    raise ValueError("Cannot map a coarse plane without comparable declared Z coordinates")
                fractional = (requested-target_z.origin)/target_z.scale
                actual = min(target_z.size-1,max(0,int(math.floor(fractional+.5))))
            coordinate = target_z.coordinate(actual)
        return MappingProxyType({"native_level":native_level,"requested_z":z,"z":actual,"t":t,
            "requested_z_coordinate":requested,"sampled_z_coordinate":coordinate,
            "z_displacement":None if requested is None or coordinate is None else coordinate-requested,
            "unit":None if source_z is None else source_z.unit,
            "plane_preserving":target.plane_preserving})

    def with_metadata(self, **overrides):
        """Borrow an explicit calibration/naming override; pixel values are unchanged."""
        from .dataset_views import DatasetMetadataSource
        return ImageDataset(DatasetMetadataSource(self, **overrides))

    def cancel_prefetch(self):
        if self._prefetch is not None:
            self._prefetch.cancel()
        with self._condition:
            self._condition.notify_all()

    def prefetch_info(self):
        return {"enabled": False} if self._prefetch is None else {"enabled": True, **self._prefetch.info()}

    def cache_info(self):
        self._ensure_open()
        return self._source.cache_info()

    def clear_cache(self):
        # Payload retention is source-wide, so pending predictions in borrowed
        # views must not refill it immediately after the owner's clear.
        for session in tuple(self._gate.sessions):
            session.cancel_prefetch()
        with self._lock:
            self._ensure_open()
            self._source.clear_cache()

    def _indices(self, name, selection, native_level):
        info = self.axis_info(name, native_level=native_level)
        if info is None:
            if selection is not None:
                raise ValueError(f"Source has no {name} axis")
            return (None,)
        if isinstance(selection, slice):
            if selection.step not in (None, 1):
                raise ValueError("Block ranges require unit stride")
            lo = 0 if selection.start is None else integer(selection.start, name + " start")
            hi = info.size if selection.stop is None else integer(selection.stop, name + " stop")
            if not 0 <= lo < hi <= info.size:
                raise ValueError(f"Invalid {name} range")
            return range(lo, hi)
        return (selected_index(info, selection, name=name),)

    def iter_planes(self, *, z=None, t=None, native_level=0):
        """Yield (selection, unopened Image); explicit slices select whole/ranged axes."""
        generation = self.generation
        zs, ts = self._indices("Z", z, native_level), self._indices("T", t, native_level)
        for ti in ts:
            for zi in zs:
                self._ensure_session(generation)
                plane = self.plane(z=zi, t=ti, native_level=native_level)
                yield plane._source.plane_selection, plane

    def read_block(self, y0, y1, x0, x1, *, z=None, t=None, channels=None,
                   native_level=0, max_bytes=64 * 1024 * 1024):
        """Bounded materialization in canonical TCZYX, TZYXS or TZYX axes.

        T/Z stay singleton dimensions when absent or selected by integer; the
        C axis precedes Z for scalar channels, matching dataset.axes/shape.
        Use plane().read_region() for unchanged 2D array conventions.
        """
        max_bytes = integer(max_bytes, "max_bytes", minimum=1)
        zs, ts = self._indices("Z", z, native_level), self._indices("T", t, native_level)
        with self.plane(z=zs[0], t=ts[0], native_level=native_level) as first:
            bounds = tuple(integer(v, "bound") for v in (y0, y1, x0, x1))
            y0, y1, x0, x1 = bounds
            h, w = first.levels[0].spatial_shape
            if not (y0 <= y1 <= h and x0 <= x1 <= w):
                raise ValueError("Block bounds are outside the source")
            selected = tuple(normalize_channel_indices(channels, first.channel_count))
            if first.axes != "CYX" and selected != (0,):
                raise ValueError("Non-channel image permits only logical channel zero")
            shape = (y1-y0, x1-x0)
            if first.axes == "CYX":
                shape = (len(selected), *shape)
            elif first.axes == "YXS":
                shape = (*shape, 3)
            if first.axes == "CYX":
                shape = (len(ts), len(selected), len(zs), y1-y0, x1-x0)
            else:
                shape = (len(ts), len(zs), *shape)
            if int(np.prod(shape, dtype=object)) * first.dtype.itemsize > max_bytes:
                raise ValueError("Requested block exceeds max_bytes")
            output = np.empty(shape, dtype=first.dtype)
        for it, ti in enumerate(ts):
            for iz, zi in enumerate(zs):
                with self.plane(z=zi, t=ti, native_level=native_level) as plane:
                    pixels = plane.read_region(*bounds, channels=selected)
                    if plane.axes == "CYX":
                        output[it, :, iz] = pixels
                    else:
                        output[it, iz] = pixels
        return output

    def acquisition_plane(self, *, z=None, t=None, channel=0):
        """Read declared numeric acquisition fields separately from intrinsic axes."""
        from types import MappingProxyType
        with self.plane(z=z, t=t) as plane:
            channel = normalize_channel_indices(channel, plane.channel_count)[0]
            selected = plane.plane_selection
        function = getattr(self._source, "acquisition_plane", None)
        if function is None:
            return MappingProxyType({})
        return function(z=selected.z, t=selected.t, channel=channel)

    def require_regular_export(self):
        """Validate representability of curated temporal metadata before export.

        Exposure and microscope stage positions are intentionally outside the
        minimized image contract; their presence is not an export blocker.
        """
        from .plane_times import plane_delta_t
        plane_delta_t(self)

    @classmethod
    def from_array(cls, array, *, axes, **metadata):
        from .dataset_array import DatasetArraySource
        return cls(DatasetArraySource(array, axes=axes, **metadata))

    def select(self, *, z=None, t=None, channels=None, bounds=None):
        from .dataset_views import SelectedDatasetSource
        return ImageDataset(SelectedDatasetSource(self, z=z, t=t, channels=channels, bounds=bounds))


def open_dataset(
    path: str | Path, *, input_format: InputSelection = "auto", series: int = 0, group: str = "",
    require_image_type: ImageType | None = None,
    image_type: str | None = None, channel_name_field: str | None = None,
    intrinsic_only: bool = False, storage_options: dict | None = None,
    cache_bytes: int = DEFAULT_CACHE_BYTES,
) -> ImageDataset:
    """Construct an unopened source session without requiring a Z/T selection.

    require_image_type validates the resolved pixels on open, before any reads.
    Automatic format detection reads metadata only. A session owns a shared
    regional cache. Use plane() to borrow a 2D observation within its lifetime.
    """
    from .resolution import resolve_input_format
    from .source_reader import source_reader

    series = integer(series, "series")
    automatic = input_format == "auto"
    input_format = resolve_input_format(path, input_format=input_format)
    if channel_name_field is not None and input_format != "qptiff":
        raise ValueError("channel_name_field is only valid for qptiff input")
    if input_format in {"czi", "isyntax"}:
        label = "CZI" if input_format == "czi" else "iSyntax"
        if group or intrinsic_only or storage_options is not None or "://" in str(path):
            raise ValueError(f"{label} dataset access requires a local, self-contained file")
        if image_type is not None:
            raise ValueError(f"{label} pixel interpretation is declared by the source")
        if input_format == "isyntax":
            from .isyntax import IsyntaxSource
            source = IsyntaxSource(path, series=series, cache_bytes=cache_bytes)
        else:
            from .czi import CziSource
            source = CziSource(path, series=series, cache_bytes=cache_bytes,
                               _allow_default_selection=True)
    elif input_format == "ome_zarr":
        from .ome_zarr.reader import ZarrSource
        source = ZarrSource(path, series=series, group=group,
            image_type=image_type, intrinsic_only=intrinsic_only, storage_options=storage_options,
            cache_bytes=cache_bytes, _allow_default_selection=True)
    elif input_format == "ome_tiff":
        if group or intrinsic_only or storage_options is not None or "://" in str(path):
            raise ValueError("TIFF dataset access requires a local, self-contained file")
        if image_type not in (None, "label"):
            raise ValueError("OME-TIFF permits only an explicit label override")
        from ._tiff_sources.ome import OMESource
        source = OMESource(path, series=series, labels=image_type == "label",
            cache_bytes=cache_bytes, _allow_default_selection=True)
    else:
        from ._tiff_sources.dataset import TiffDatasetSource

        # Establish the common focal grid from the first observation. Accessing
        # any actual non-singleton plane still requires an explicit Z selection.
        reader = source_reader(
            path, input_format=input_format, series=series, group=group, image_type=image_type,
            channel_name_field=channel_name_field, intrinsic_only=intrinsic_only,
            storage_options=storage_options, cache_bytes=cache_bytes,
            z=0 if input_format in {"ndpi", "ndpis"} else None,
        )
        if input_format == "tiff" and automatic:
            reader._file_source._auto_detected = True
        source = TiffDatasetSource(reader._file_source)
    return ImageDataset(source, require_image_type=require_image_type)


class PlaneReaderMixin:
    """A 2D OME reader borrows dataset navigation from its *same* pixel source.

    The reader remains a fixed-observation Image for existing callers. Its
    ``dataset`` does not rediscover the file or create another TIFF/Zarr backend;
    it reuses the source handle and cache. The reader alone owns the source.
    """
    @property
    def plane_selection(self):
        self._ensure_open()
        parsed = getattr(self._source, "parsed", None)
        if parsed is None:
            z, t = self._source.z, self._source.t
        else:
            z = parsed.selections[parsed.native_axes.index("z")] if "z" in parsed.native_axes else None
            t = parsed.selections[parsed.native_axes.index("t")] if "t" in parsed.native_axes else None
        return PlaneSelection(z, t, 0, (id(self._source), self._source.generation))

    @property
    def dataset(self):
        self._ensure_open()
        view = getattr(self, "_dataset_view", None)
        if view is None or not view.is_open:
            view = ImageDataset(self._source, owns_source=False).open()
            self._dataset_view = view
        return view

    def plane(self, *, z=None, t=None, native_level=0):
        return self.dataset.plane(z=z, t=t, native_level=native_level)

    def axis_info(self, name, *, native_level=0):
        return self.dataset.axis_info(name, native_level=native_level)

    @property
    def source_levels(self):
        return self.dataset.levels

    def cache_info(self):
        return self.dataset.cache_info()

    def clear_cache(self):
        view = getattr(self, "_dataset_view", None)
        if view is not None and view.is_open:
            view.clear_cache()
        else:
            super().clear_cache()

    def close(self):
        view = getattr(self, "_dataset_view", None)
        if view is not None:
            view._stop_prefetch(shared=True)
            view.close()
            self._dataset_view = None
        super().close()
