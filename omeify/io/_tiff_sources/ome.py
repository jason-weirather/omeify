"""OME metadata interpretation over the shared TIFF pixel backend."""
from __future__ import annotations

import logging
import math
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from ..image_metadata import ImageLevel, ImageMetadata
from ..dataset_metadata import (
    AxisInfo, DatasetLevel, image_dataset_levels, level_metadata, selected_index,
)
from .ome_index import OMEPlaneIndex
from ..pixel_size import PixelSize, consistent_tiff_resolution_pixel_size, pixel_size_from_xy_units
from ..read_cache import DEFAULT_CACHE_BYTES
from ..pyramid import PyramidIssue
from .bioformats import is_bioformats_creator, recover_bioformats_levels
from .base import TiffSource

LOGGER = logging.getLogger(__name__)


class OMESource(TiffSource):
    supports_prefetch = True

    _input_format = "ome_tiff"

    def __init__(
        self, path: str | Path, *, series: int = 0, labels: bool = False,
        background_label: int = 0, z=None, t=None,
        cache_bytes=DEFAULT_CACHE_BYTES, _allow_default_selection=False,
    ) -> None:
        super().__init__(path, series=series, cache_bytes=cache_bytes)
        self._labels = labels
        self._background_label = background_label
        # Implicit singleton indices apply only to the current open session.
        self._requested_z, self._requested_t = z, t
        self._allow_default_selection = _allow_default_selection
        self._plane_index = None
        self._plane_map = None

    def _load_file(
        self, tiff: tifffile.TiffFile, *, plane_index: OMEPlaneIndex | None = None,
    ) -> None:
        if not tiff.is_ome:
            raise ValueError(f"TIFF does not contain recognized OME metadata: {self.path}")
        if self.series_index >= len(tiff.series):
            raise IndexError(
                f"Series {self.series_index} does not exist ({len(tiff.series)} series)",
            )
        self._series = tiff.series[self.series_index]
        self._plane_index = plane_index if plane_index is not None else OMEPlaneIndex(tiff)
        self._plane_map = self._plane_index.map_series(self.series_index)
        self.z = selected_index(self._axis_info("Z"), self._requested_z, name="Z",
                                default=self._allow_default_selection)
        self.t = selected_index(self._axis_info("T"), self._requested_t, name="T",
                                default=self._allow_default_selection)

    def _mapped_ome_image(self, series_index: int) -> dict[str, Any]:
        if self._plane_index is None:
            raise RuntimeError("TIFF source is not open")
        return self._plane_index.summary(series_index)

    def _ome_image_summary(self) -> dict[str, Any]:
        return self._mapped_ome_image(self.series_index)

    def _pixel_size(self) -> PixelSize | None:
        image = self._ome_image_summary()
        physical = (image.get("physical_size") or {}) if image is not None else {}
        x = physical.get("x")
        y = physical.get("y")
        # OME-XML 2016-06 defaults omitted PhysicalSize*Unit attributes to µm.
        # The inspection summary deliberately retains the *raw* absent units;
        # use its schema-aware calibration interpreter for effective read units.
        # This does not invent missing numeric PhysicalSizeX/Y measurements.
        from omeify._calibration import ome_calibration
        effective = ome_calibration(self._plane_map.pixels)
        x_unit = effective["x"]["effective_unit"]
        y_unit = effective["y"]["effective_unit"]
        x_complete = bool(x and x.get("value") is not None and x_unit)
        y_complete = bool(y and y.get("value") is not None and y_unit)
        if x_complete and y_complete:
            assert x is not None and y is not None
            return pixel_size_from_xy_units(
                float(x["value"]), str(x_unit),
                float(y["value"]), str(y_unit),
            )

        if x is not None or y is not None:
            if not self._diagnostic:
                LOGGER.warning(
                    "OME-TIFF contains incomplete PhysicalSizeX/PhysicalSizeY metadata; "
                    "TIFF resolution fallback will not be used. Supply an explicit pixel-size "
                    "override for conversion."
                )
            return None

        fallback = consistent_tiff_resolution_pixel_size(self._level_pages(0))
        if fallback is not None and not self._diagnostic:
            LOGGER.warning(
                "OME-TIFF does not provide PhysicalSizeX/PhysicalSizeY metadata; "
                "using TIFF XResolution/YResolution/ResolutionUnit tags (%s).",
                fallback.to_tuple(),
            )
        return fallback

    def _infer_subifd_sampling(self, levels: tuple[ImageLevel, ...]) -> tuple[ImageLevel, ...]:
        """Recover exact integer OME SubIFD scales, but never guess spatial offsets.

        TIFF resolutions take precedence. Only an actual per-plane SubIFD hierarchy
        with one constant, isotropic integer step and *exact* division in both axes
        supplies enough structural evidence. Rounded shapes, extra/missing levels,
        and conflicting TIFF calibration remain unresolved.
        """
        if len(levels) < 2 or all(level.downsample_yx is not None for level in levels):
            return levels

        def unresolved(reason: str) -> tuple[ImageLevel, ...]:
            LOGGER.debug("OME SubIFD sampling inference skipped: %s", reason)
            return levels

        pages_by_level = [self._level_pages(index) for index in range(len(levels))]
        for channel, parent in enumerate(pages_by_level[0]):
            offsets = parent.subifds
            if parent.is_reduced or offsets is None or len(offsets) != len(levels) - 1:
                return unresolved("incomplete direct SubIFD linkage")
            for index, child_pages in enumerate(pages_by_level[1:]):
                child = child_pages[channel]
                if not child.is_reduced or int(child.offset) != int(offsets[index]):
                    return unresolved("reduced plane does not match its parent SubIFD")

        base_height, base_width = levels[0].spatial_shape
        first_height, first_width = levels[1].spatial_shape
        if base_height % first_height or base_width % first_width:
            return unresolved("first reduction is not an exact integer division")
        step_y, step_x = base_height // first_height, base_width // first_width
        if step_y != step_x or step_y < 2:
            return unresolved("first reduction is not isotropic and greater than one")

        base_size = levels[0].pixel_size
        for index, level in enumerate(levels[1:], start=1):
            factor = step_y ** index
            height, width = level.spatial_shape
            if height * factor != base_height or width * factor != base_width:
                return unresolved("levels do not share an exact constant integer reduction")
            if level.downsample_yx is not None and not all(
                math.isclose(scale, factor, rel_tol=1e-5, abs_tol=0)
                for scale in level.downsample_yx
            ):
                return unresolved("declared level scale conflicts with SubIFD dimensions")
            if level.pixel_size is not None:
                if base_size is None:
                    return unresolved("reduced calibration cannot be related to an unknown base")
                actual = level.pixel_size.converted_to("µm")
                expected = base_size.scaled(factor).converted_to("µm")
                if not all(
                    math.isclose(a, b, rel_tol=1e-5, abs_tol=0)
                    for a, b in ((actual.y, expected.y), (actual.x, expected.x))
                ):
                    return unresolved("declared TIFF pixel sizes conflict with SubIFD dimensions")
            if level.offset_yx not in (None, (0.0, 0.0)):
                return unresolved("declared spatial offset cannot be extended")

        resolved = tuple(
            replace(
                level,
                downsample_yx=(float(step_y ** index),) * 2,
                pixel_size=(None if base_size is None else base_size.scaled(step_y ** index)),
                offset_yx=None,  # SubIFDs specify scale, not the sampling phase.
            ) if index and level.downsample_yx is None else level
            for index, level in enumerate(levels)
        )
        # A shared source publishes this grid for every mapped C/Z/T plane.
        # Independent declarations elsewhere can veto an inferred grid without
        # making the original, unknown-geometry pixel access unsafe.
        from .pyramid_planes import validate_ome_level
        try:
            for level in resolved[1:]:
                validate_ome_level(
                    self, level, base_level=resolved[0], dtype=self.native_levels[0].dtype,
                    samples_per_pixel=3 if level.axes == "YXS" else 1,
                    require_reduced_hierarchy=True,
                )
        except (ValueError, TypeError, IndexError) as error:
            return unresolved(f"mapped plane metadata does not support inferred grid: {error}")
        if not self._diagnostic:
            LOGGER.info(
                "Recovered %d OME SubIFD sampling scales using an exact %dx hierarchy; "
                "missing spatial offsets remain unknown",
                sum(a.downsample_yx is None and b.downsample_yx is not None
                    for a, b in zip(levels, resolved, strict=True)), step_y,
            )
        return resolved

    def _describe(self) -> ImageMetadata:
        native = self.native_levels[0]
        layout = dict(zip(str(native.axes), native.shape))
        if "Y" not in layout or "X" not in layout or any(
            n != 1 for axis, n in layout.items() if axis not in "TCZSYX"
        ):
            raise NotImplementedError("OME images require Y/X and supported T/C/Z/sample axes")
        pages = self._level_pages(0)
        summaries = list(self._ome_image_summary().get("channels", []))
        count = len(summaries) or int(layout.get("C", 1))
        if count != len(pages) or count != int(layout.get("C", 1)):
            raise ValueError("OME logical channels do not match the selected TIFF planes")
        is_rgb = count == 1 and int(pages[0].samplesperpixel) == 3
        if self._labels:
            if count != 1 or "S" in layout or int(pages[0].samplesperpixel) != 1:
                raise ValueError("Label OME-TIFF requires one grayscale label plane")
            axes, kind = "YX", "label"
        elif is_rgb:
            if int(layout.get("S", 0)) != 3:
                raise ValueError("RGB OME-TIFF must store three contiguous samples")
            axes, kind = "YXS", "rgb"
        else:
            if int(layout.get("S", 1)) != 1:
                raise NotImplementedError("Non-RGB multi-sample OME-TIFF is unsupported")
            axes, kind = ("CYX" if "C" in layout else "YX"), "multichannel"
        names, ids, records = [], [], []
        for index in range(count):
            summary = summaries[index] if index < len(summaries) else {}
            samples = int(summary.get("samples_per_pixel") or pages[index].samplesperpixel or 1)
            if samples != (3 if is_rgb else 1):
                raise ValueError("OME SamplesPerPixel disagrees with the TIFF sample layout")
            source_id = summary.get("id")
            ids.append(None if source_id is None else str(source_id))
            names.append(str(summary.get("name") or ("RGB" if is_rgb else f"Channel {index + 1}")))
            records.append(summary)
        pixel_size = self._pixel_size()
        levels = self._levels(axes, count, pixel_size)
        root = self._plane_map.pixels.getroottree().getroot()
        recovered_issues = ()
        if self._pyramid_issues and is_bioformats_creator(root.get("Creator")):
            try:
                levels, recovered_issues = recover_bioformats_levels(self, levels[0], count)
            except (ValueError, TypeError, IndexError, OverflowError) as error:
                self._pyramid_issues += (PyramidIssue(
                    "bioformats_recovery_refused", None,
                    f"Bio-Formats compatibility recovery not established: {error}",
                ),)
            else:
                self._pyramid_issues = ()
        if not recovered_issues:
            levels = self._infer_subifd_sampling(levels)
        if self._labels and len(levels) > 1:
            # Spacing alone cannot identify which native IDs a reduction kept.
            # Stored labels remain accessible on their own local grids.
            levels = (levels[0], *(replace(level, offset_yx=None) for level in levels[1:]))
        levels = self._assess_levels(levels, recovered_issues=recovered_issues)
        profile = pages[0].iccprofile if kind == "rgb" else None
        if (self._plane_map.discard_channel_metadata and not self._diagnostic
                and not self._plane_index.warned_surplus):
            warnings.warn(
                f"Surplus OME Channel declarations in {self.path} "
                f"(first detected in series {self.series_index}). Using the scalar planes "
                "confirmed by SizeC and TIFF storage. Ignoring conflicting channel identities "
                "and per-plane acquisition metadata in affected series. "
                "Use omeify inspect for the original declarations.",
                UserWarning, stacklevel=3,
            )
            self._plane_index.warned_surplus = True
        return ImageMetadata(
            axes=axes, shape=levels[0].shape, dtype=native.dtype, image_type=kind,
            channel_names=names, channel_ids=ids, channel_metadata=records,
            pixel_size=pixel_size, levels=levels,
            icc_profile=None if profile is None else bytes(profile),
            background_label=self._background_label,
        )

    def _axis_info(self, name, *, size=None):
        pixels = self._plane_map.pixels
        if name in "ZT":
            count = self._plane_map.sizes[name] if size is None else size
            value = pixels.get("PhysicalSizeZ" if name == "Z" else "TimeIncrement")
            unit = pixels.get("PhysicalSizeZUnit", "µm") if name == "Z" else pixels.get("TimeIncrementUnit", "s")
            scale = None if value is None else float(value)
            if scale is not None and (not math.isfinite(scale) or scale < 0):
                raise ValueError("OME Z/T sampling interval must be nonnegative and finite")
            # A singleton Z/T axis needs no sampling interval to select its
            # only plane. Accept optional nonphysical/zero acquisition tags on
            # 2D inputs without pretending they are calibrated intervals.
            if scale == 0 and count == 1:
                LOGGER.debug("Ignoring zero %s sampling interval on singleton OME axis", name)
                scale, unit = None, None
            elif scale is not None:
                try:
                    if name == "Z":
                        scale = PixelSize(scale, scale, unit).converted_to("µm").x
                        unit = "µm"
                    else:
                        from ..dataset_metadata import time_unit_seconds
                        scale *= time_unit_seconds(unit)
                        unit = "s"
                except (ValueError, NotImplementedError):
                    if count != 1:
                        raise
                    LOGGER.debug("Ignoring nonphysical %s unit %r on singleton OME axis", name, unit)
                    scale, unit = None, None
            return AxisInfo(name, count, "space" if name == "Z" else "time",
                            unit if scale is not None else None, scale, None)
        raise ValueError("Expected Z or T")

    @property
    def dataset_levels(self) -> tuple[DatasetLevel, ...]:
        self._ensure_open()
        return image_dataset_levels(self.metadata, z=self._axis_info("Z"), t=self._axis_info("T"))

    def _pages_for(self, z, t, level):
        pages = []
        for c in range(self._plane_map.sizes["C"]):
            index = self._plane_map.ifd(z=z, t=t, c=c)
            base = self._tiff.pages[index].aspage()
            if level:
                if base.subifds is None or level > len(base.subifds):
                    raise ValueError("Selected OME plane has no matching SubIFD level")
                page = base.pages[level - 1].aspage()
                if page.offset != base.subifds[level - 1]:
                    raise ValueError("Invalid selected-plane SubIFD linkage")
            else:
                page = base
                if page.is_reduced:
                    raise ValueError("OME base plane cannot be a reduced IFD")
            pages.append(page)
        return pages

    def _level_pages(self, level):
        return self._pages_for(self.z, self.t, level)

    def _validate_level(self, level, *, base, dtype):
        from .pyramid_planes import validate_ome_level
        validate_ome_level(
            self, level, base_level=base, dtype=dtype,
            samples_per_pixel=3 if base.axes == "YXS" else 1,
        )

    def plane_metadata(self, *, z=None, t=None, level=0):
        self._ensure_open()
        z = selected_index(self._axis_info("Z"), z, name="Z")
        t = selected_index(self._axis_info("T"), t, name="T")
        descriptor = self.metadata.level(level)
        # Validate metadata for the selected planes, not just a keyframe inherited
        # by tifffile's lightweight frames. No pixel decode is performed here.
        for i in range(level, len(self.metadata.levels) if level == 0 else level + 1):
            expected = self.metadata.level(i)
            pages = self._pages_for(z, t, i)
            for page in pages:
                if ((int(page.imagelength), int(page.imagewidth)) != expected.spatial_shape or
                        np.dtype(page.dtype).newbyteorder("=") != self.metadata.dtype or
                        int(page.samplesperpixel) != self.metadata.samples_per_pixel):
                    raise ValueError("Selected OME plane geometry/dtype/samples disagree with source")
                profile = None if page.iccprofile is None else bytes(page.iccprofile)
                if self.metadata.image_type == "rgb" and profile != self.metadata.icc_profile:
                    raise ValueError("Selected RGB plane ICC profile differs from the source image")
            # A complete OME PhysicalSizeX/Y pair is authoritative; TIFF
            # resolution tags are only a fallback when both are absent. Do not
            # reject a plane for disagreeing *non-authoritative* TIFF tags.
            pixels = self._plane_map.pixels
            # The compatibility path already validated every mapped plane's
            # reduced tags, including any copied native calibration. Do not
            # re-interpret those raw tags here as independent calibration.
            recovered = self._pyramid_assessment.action == "recover_bioformats"
            if (not (i and recovered) and pixels.get("PhysicalSizeX") is None
                    and pixels.get("PhysicalSizeY") is None):
                size = consistent_tiff_resolution_pixel_size(pages)
                if size is not None and expected.pixel_size is not None:
                    a, b = size.converted_to("µm"), expected.pixel_size.converted_to("µm")
                    if not all(math.isclose(x, y, rel_tol=1e-5)
                               for x, y in ((a.x, b.x), (a.y, b.y))):
                        raise ValueError("Selected OME plane calibration differs from source")
        if level == 0:
            return self.metadata
        return level_metadata(self.metadata, descriptor)

    def read_plane_region(self, y0, y1, x0, x1, *, z, t, level, channels, speculative=False):
        self._ensure_open()
        self.metadata.level(level)  # Never bypass quarantined levels through dataset reads.
        pages = self._pages_for(z, t, level)
        values = []
        for c in channels:
            with self._read_lock:
                reader = self._page_reader(pages[c])
            values.append(reader.read_region(y0, y1, x0, x1, speculative=speculative))
        return np.stack(values) if self.metadata.axes == "CYX" else values[0]

    def _read_region(self, y0, y1, x0, x1, *, level, channels):
        return self.read_plane_region(y0, y1, x0, x1, z=self.z, t=self.t,
                                      level=level, channels=channels)

    def acquisition_plane(self, *, z, t, channel=0):
        """Declared per-plane measurements, separate from intrinsic grid coordinates."""
        from omeify._calibration import _children
        from types import MappingProxyType
        self._ensure_open()
        self._plane_map.linear(z=z, t=t, c=channel)
        if self._plane_map.discard_channel_metadata:
            return MappingProxyType({})
        records = getattr(self, "_acquisition_records", None)
        if records is None:
            records = {}
            for node in _children(self._plane_map.pixels, "Plane"):
                key = tuple(int(node.get("The" + a, "-1")) for a in "ZTC")
                self._plane_map.linear(z=key[0], t=key[1], c=key[2])
                if key in records:
                    raise ValueError("Duplicate OME acquisition plane declarations")
                fields = {}
                for name in ("DeltaT", "ExposureTime", "PositionX", "PositionY", "PositionZ"):
                    raw = node.get(name)
                    if raw is not None:
                        value = float(raw)
                        if not math.isfinite(value):
                            raise ValueError("Non-finite acquisition plane coordinate")
                        unit = node.get(name + "Unit", "s" if name in {"DeltaT", "ExposureTime"}
                                        else "reference frame")
                        fields[name] = (value, unit)
                records[key] = MappingProxyType(fields)
            self._acquisition_records = records
        return records.get((z,t,channel), MappingProxyType({}))

    def _close(self):
        super()._close()
        self._plane_map = self._plane_index = None
        self._acquisition_records = None

    def series_name(self) -> str | None:
        name = self._ome_image_summary().get("name")
        return None if name in (None, "") else str(name)

    def series_names(self) -> tuple[str | None, ...]:
        if self._tiff is None:
            raise RuntimeError("TIFF source is not open")
        images = (self._mapped_ome_image(i) for i in range(len(self._tiff.series)))
        return tuple(
            (None if item.get("name") in (None, "") else str(item["name"]) for item in images),
        )


class _DiscoverySeries(OMESource):
    """Short-lived sibling for sequential metadata discovery inside an open OME session."""

    def __init__(self, owner: OMESource, index: int):
        super().__init__(
            owner.path, series=index, labels=owner._labels, _allow_default_selection=True,
        )
        self._owner = owner

    def _open_tiff(self):
        self._owner._ensure_open()
        return self._owner._tiff

    def _load_file(self, tiff):
        super()._load_file(tiff, plane_index=self._owner._plane_index)

    def _close(self):
        self._tiff = None  # Only the outer session closes the shared handle, even on failed opens.
        super()._close()
