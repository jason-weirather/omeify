"""Regional OME-Zarr image readers over the existing ImageSource contract."""
from __future__ import annotations

from ..dataset import PlaneReaderMixin

import logging
import itertools
import threading
from pathlib import Path

import numpy as np

from ..base import Image, LabelImage
from ..image_metadata import integer
from ..image_source import ImageSource
from ..read_cache import DEFAULT_CACHE_BYTES, ReadCache
from ..dataset_metadata import selected_index
from .metadata import ArrayInfo, ome_attributes, parse_image, relative_path
from .store import is_remote, location, read_store

LOGGER = logging.getLogger(__name__)


def open_group(store, path=""):
    import zarr

    return zarr.open_group(store=store, path=path, mode="r", use_consolidated=False)


def array_info(array) -> ArrayInfo:
    meta = array.metadata.to_dict()
    names = meta.get("dimension_names")
    return ArrayInfo(tuple(array.shape), np.dtype(array.dtype), meta["zarr_format"],
                     None if names is None else tuple(names))


def group_attributes(group):
    attributes = group.attrs.asdict()
    version, ome = ome_attributes(attributes, group.metadata.zarr_format)
    return attributes, version, ome


def discover_images(store, group_path="", *, metadata_nodes=None) -> tuple[tuple[str, int, str | None], ...]:
    """Discover declared images, optionally retaining the group metadata consulted.

    This records collection roots/manifests as well as image attributes without
    recursive listing or reading chunks. It is not a whole-store metadata audit.
    """
    import zarr

    def describe(path):
        group = open_group(store, path)
        attributes = group.attrs.asdict()
        if metadata_nodes is not None:
            metadata_nodes[path] = attributes
        return ome_attributes(attributes, group.metadata.zarr_format)

    def image_name(item):
        if not isinstance(item, dict):
            raise ValueError("A multiscale image entry must be an object")
        name = item.get("name")
        if name is not None and not isinstance(name, str):
            raise ValueError("An image name must be a string or absent")
        return name

    version, ome = describe(group_path)
    if "multiscales" in ome:
        ms = ome["multiscales"]
        if not isinstance(ms, list) or not ms or len(ms) > 4096:
            raise ValueError("Invalid or excessive multiscale image list")
        return tuple((group_path, i, image_name(item)) for i, item in enumerate(ms))
    if any(key in ome for key in ("plate", "well", "scene")):
        raise NotImplementedError("Select an image within this plate/well/scene using group= / --group")
    if ome.get("bioformats2raw.layout") != 3:
        raise ValueError("No multiscale image or supported image collection in selected group")
    prefix = group_path + "/" if group_path else ""
    try:
        manifest_version, manifest = describe(prefix + "OME")
        if manifest_version != version:
            raise ValueError("Collection metadata versions disagree")
        paths = manifest.get("series")
    except zarr.errors.GroupNotFoundError:
        paths = None
    if paths is None:
        # Standard transitional fallback: consecutively numbered groups, bounded.
        paths = []
        for i in range(4097):
            try:
                describe(prefix + str(i))
            except zarr.errors.GroupNotFoundError:
                break
            paths.append(str(i))
    if (not isinstance(paths, list) or not 1 <= len(paths) <= 4096
            or any(not isinstance(p, str) for p in paths) or len(set(paths)) != len(paths)):
        raise ValueError("Invalid or excessive collection series manifest")
    entries = []
    for path in paths:
        path = prefix + relative_path(path)
        child_version, child = describe(path)
        if child_version != version:
            raise ValueError("Collection image metadata versions disagree")
        ms = child.get("multiscales")
        if not isinstance(ms, list) or len(ms) != 1:
            raise ValueError("Each collection series must describe exactly one multiscale image")
        entries.append((path, 0, image_name(ms[0])))
    return tuple(entries)


class ZarrSource(ImageSource):
    supports_prefetch = True

    _input_format = "ome_zarr"

    def __init__(self, path: str | Path, *, series=0, group="", z=None, t=None,
                 image_type=None, intrinsic_only=False, storage_options=None,
                 cache_bytes=DEFAULT_CACHE_BYTES, _allow_default_selection=False):
        super().__init__()
        self.path = location(path)
        self.series_index = integer(series, "series")
        self.group_path = relative_path(group, allow_empty=True)
        self.z, self.t, self.image_type = z, t, image_type
        if not isinstance(intrinsic_only, bool):
            raise TypeError("intrinsic_only must be boolean")
        self.intrinsic_only = intrinsic_only
        self.storage_options = dict(storage_options or {})
        self.cache_bytes = integer(cache_bytes, "cache_bytes")
        self._allow_default_selection = _allow_default_selection
        self._block_cache = ReadCache(self.cache_bytes - self.cache_bytes // 4)
        self._read_lock = threading.RLock()
        self.store = None
        self.arrays = ()
        self.entries = ()
        self.parsed = None
        self.attributes = {}
        self._delta_t = {}
        self.discovery_metadata = {}
        self.zarr_format = None
        self.array_metadata = ()

    @property
    def backing_paths(self):
        return () if is_remote(self.path) else (Path(self.path),)

    def series_names(self):
        self._ensure_open()
        return tuple(entry[2] for entry in self.entries)

    def _open(self):
        import zarr

        self.store = read_store(self.path, storage_options=self.storage_options,
                                cache_bytes=self.cache_bytes // 4)
        self.discovery_metadata = {}
        self.entries = discover_images(self.store, self.group_path,
                                       metadata_nodes=self.discovery_metadata)
        if self.series_index >= len(self.entries):
            raise IndexError(f"Series {self.series_index} is outside {len(self.entries)} declared images")
        if len(self.entries) > 1:
            LOGGER.info("Selected image %s of %s declared images", self.series_index, len(self.entries))
        path, index, _ = self.entries[self.series_index]
        self.selected_group = path
        group = open_group(self.store, path)
        self.attributes, _, ome = group_attributes(group)
        self.zarr_format = group.metadata.zarr_format
        datasets = ome["multiscales"][index].get("datasets", [])
        if not isinstance(datasets, list) or not 1 <= len(datasets) <= 64:
            raise ValueError("Expected 1 to 64 image resolutions")
        self.arrays = tuple(zarr.open_array(
            store=self.store, path=(path + "/" if path else "") + relative_path(d["path"]),
            mode="r",
        ) for d in datasets)
        self.array_metadata = tuple(a.metadata.to_dict() for a in self.arrays)
        self.parsed = parse_image(
            self.attributes, group.metadata.zarr_format, [array_info(a) for a in self.arrays],
            series=index, z=self.z, t=self.t, image_type=self.image_type,
            intrinsic_only=self.intrinsic_only,
            allow_default_selection=self._allow_default_selection,
        )
        self._metadata = self.parsed.metadata
        from ..plane_times import validate_plane_delta_t
        extension = self.attributes.get("omeify", {})
        timing = extension.get("plane_delta_t") if isinstance(extension, dict) else None
        if timing is not None:
            if (not isinstance(timing, dict) or set(timing) != {"schema", "unit", "entries"}
                    or timing["schema"] != "omeify.plane_delta_t/1" or timing["unit"] != "second"
                    or not isinstance(timing["entries"], list)):
                raise ValueError("Malformed curated Zarr Plane DeltaT metadata")
            axes = self.parsed.dataset_levels[0]
            sz = axes.axis("Z").size if axes.axis("Z") else 1
            st = axes.axis("T").size if axes.axis("T") else 1
            sc = self._metadata.logical_channel_count
            self._delta_t = dict(((t, c, z), sec) for t, c, z, sec in
                validate_plane_delta_t(timing["entries"], size_t=st, size_c=sc, size_z=sz))
        else:
            self._delta_t = {}
        if self.parsed.additional_spatial_context and not self.intrinsic_only:
            LOGGER.warning("Reading the selected intrinsic raster, not additional coordinate systems "
                           "or scene registration; export requires explicit intrinsic_only=True")

    def _close(self):
        self._block_cache.clear()
        self.arrays = ()
        self.entries = ()
        self.parsed = None
        self.attributes = {}
        self._delta_t = {}
        self.discovery_metadata = {}
        self.zarr_format = None
        self.array_metadata = ()
        self._metadata = None
        if self.store is not None:
            self.store.close()
            self.store = None

    def clear_cache(self):
        self._ensure_open()
        self.store.clear_cache()
        self._block_cache.clear()

    @property
    def dataset_levels(self):
        self._ensure_open()
        return self.parsed.dataset_levels

    def acquisition_plane(self, *, z, t, channel=0):
        from types import MappingProxyType
        self._ensure_open()
        value = self._delta_t.get((t or 0, channel, z or 0))
        return MappingProxyType({} if value is None else {"DeltaT": (value, "s")})

    def plane_metadata(self, *, z=None, t=None, level=0):
        self._ensure_open()
        level = integer(level, "source level")
        if level >= len(self.dataset_levels):
            raise IndexError("Source level outside pyramid")
        descriptor = self.dataset_levels[level]
        selected_index(descriptor.axis("Z"), z, name="Z")
        selected_index(descriptor.axis("T"), t, name="T")
        return self.metadata if level == 0 else descriptor.plane_metadata

    def _native_region(self, array, selection, *, speculative):
        """Read/cache native chunks through public Zarr indexing, never codec internals.

        A chunk spanning several Z/T positions is decoded once and shared by all
        plane views. For sharded arrays, ``chunks`` is the inner chunk grid; Zarr
        retains responsibility for shard indices and ranged storage reads.
        """
        chunks = tuple(array.chunks)
        sliced = [i for i, value in enumerate(selection) if isinstance(value, slice)]
        shape = tuple(selection[i].stop - selection[i].start for i in sliced)
        out = np.empty(shape, dtype=array.dtype)
        if not out.size:
            return out
        ranges = []
        for i, sel in enumerate(selection):
            lo, hi = (sel.start, sel.stop) if isinstance(sel, slice) else (sel, sel + 1)
            ranges.append(range(lo // chunks[i], (hi - 1) // chunks[i] + 1))
        for coordinates in itertools.product(*ranges):
            starts = tuple(k * size for k, size in zip(coordinates, chunks))
            ends = tuple(min(lo + size, length) for lo, size, length
                         in zip(starts, chunks, array.shape))
            block = self._block_cache.load(
                (array.path, coordinates),
                lambda starts=starts, ends=ends: np.array(
                    array[tuple(slice(lo, hi) for lo, hi in zip(starts, ends, strict=True))],
                    copy=True,
                    order="C",
                ),
                speculative=speculative,
            )
            local, target = [], []
            for i, sel in enumerate(selection):
                if isinstance(sel, slice):
                    lo, hi = max(sel.start, starts[i]), min(sel.stop, ends[i])
                    local.append(slice(lo - starts[i], hi - starts[i]))
                    target.append(slice(lo - sel.start, hi - sel.start))
                else:
                    local.append(sel - starts[i])
            out[tuple(target)] = block[tuple(local)]
        return out

    def read_plane_region(self, y0, y1, x0, x1, *, z, t, level, channels, speculative=False):
        with self._read_lock:
            self._ensure_open()
            self.store.prefetching = speculative
            try:
                return self._read_selected_region(y0,y1,x0,x1,z=z,t=t,level=level,
                                                  channels=channels,speculative=speculative)
            finally:
                self.store.prefetching = False

    def _read_selected_region(self,y0,y1,x0,x1,*,z,t,level,channels,speculative):
        native = self.parsed.native_axes
        array = self.arrays[level]
        descriptor = self.dataset_levels[level]
        z = selected_index(descriptor.axis("Z"), z, name="Z")
        t = selected_index(descriptor.axis("T"), t, name="T")
        indices = {"z": z, "t": t, "y": slice(y0, y1), "x": slice(x0, x1)}
        spatial_order = [a for a in native if a in "yx"]
        wanted = (0, 1, 2) if self.metadata.image_type == "rgb" else channels
        values = []
        for c in wanted:
            indices["c"] = c
            selection = tuple(indices[a] for a in native)
            plane = self._native_region(array, selection, speculative=speculative)
            values.append(np.transpose(plane, [spatial_order.index("y"), spatial_order.index("x")]))
        if self.metadata.image_type == "rgb":
            return np.stack(values, axis=-1)
        return values[0] if self.metadata.axes == "YX" else np.stack(values)

    def _read_region(self, y0, y1, x0, x1, *, level, channels):
        native = self.parsed.native_axes
        selections = self.parsed.selections
        z = selections[native.index("z")] if "z" in native else None
        t = selections[native.index("t")] if "t" in native else None
        return self.read_plane_region(y0, y1, x0, x1, z=z, t=t,
                    level=self.parsed.level_indices[level], channels=channels)

    def cache_info(self):
        info = self._block_cache.info()
        encoded = 0 if self.store is None else self.store.cache_size
        stats = {} if self.store is None else self.store.stats
        return {**info, **stats, "decoded_bytes": info["resident_bytes"], "encoded_bytes": encoded,
                "resident_bytes": info["resident_bytes"] + encoded, "max_bytes": self.cache_bytes}


class OMEZarrReader(PlaneReaderMixin, Image):
    """Open a local/HTTP NGFF 0.4, 0.5 or 0.6 image as a regional 2D observation.

    Non-singleton Z/T axes require explicit z=/t=. A group selects an image within
    a plate/scene; series selects a declared collection image or multiscale entry.
    Unannotated three-channel arrays remain multichannel, never inferred RGB.
    """
    input_format_description = "OME-Zarr"

    def __init__(self, path: str | Path, *, series=0, group="", z=None, t=None,
                 image_type=None, intrinsic_only=False, storage_options=None,
                 cache_bytes=DEFAULT_CACHE_BYTES):
        super().__init__(ZarrSource(
            path, series=series, group=group, z=z, t=t, image_type=image_type,
            intrinsic_only=intrinsic_only, storage_options=storage_options, cache_bytes=cache_bytes,
        ))

    @property
    def path(self):
        return self._source.path

    @property
    def series_index(self):
        return self._source.series_index

    @property
    def series_names(self):
        self._ensure_open()
        return self._source.series_names()

    @property
    def series_name(self):
        return self.series_names[self.series_index]

    @property
    def native_axes(self):
        self._ensure_open()
        return "".join(self._source.parsed.native_axes).upper()

    @property
    def native_shape(self):
        self._ensure_open()
        return tuple(self._source.arrays[0].shape)

    @property
    def source_byte_order(self):
        return "not_applicable"  # No single TIFF-style container byte order.

    @property
    def ngff_version(self):
        self._ensure_open()
        return self._source.parsed.version

    def inspect(self):
        from omeify.zarr_inspection import ZarrInspector
        self._ensure_open()
        return ZarrInspector.from_source(self._source)


class OMEZarrLabelReader(OMEZarrReader, LabelImage):
    def __init__(self, path: str | Path, **kwargs):
        super().__init__(path, image_type="label", **kwargs)
