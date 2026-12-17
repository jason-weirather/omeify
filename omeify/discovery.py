"""Logical image discovery through the same sessions used to navigate pixels."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .io.dataset import ImageDataset, open_dataset
from .io.dataset_metadata import AxisInfo
from .io.formats import InputFormat, InputSelection, check_image_type
from .io.image_metadata import ImageLevel, integer
from .io.pixel_size import PixelSize
from .io.resolution import resolve_input_format
from .io.spec import ImageType
from .reports import complete_report, report_containers
from .terminal import escape_terminal


@dataclass(frozen=True, slots=True)
class ImageDescription:
    """Detached 2D image contract and available selectors for one logical series."""

    series: int
    name: str | None
    input_format: InputFormat
    image_type: ImageType
    axes: str
    shape: tuple[int, ...]
    dtype: np.dtype
    channel_names: tuple[str, ...]
    pixel_size: PixelSize | None
    levels: tuple[ImageLevel, ...]
    z: AxisInfo | None
    t: AxisInfo | None
    focus_offsets_nm: tuple[int, ...] | None


@dataclass(frozen=True, slots=True)
class SourceDescription:
    """Addressable series and local dependencies, with no live reader handles."""

    images: tuple[ImageDescription, ...]
    backing_paths: tuple[Path, ...]
    unavailable: tuple[tuple[int, str], ...]

    def to_dict(self) -> dict:
        """Build a detached, schema-validated JSON document."""
        images = []
        for image in self.images:
            item = asdict(image)
            item["dtype"] = image.dtype.name
            images.append(item)
        # Convert immutable tuples, including nested level geometry, to JSON arrays.
        report = {
            "images": images,
            "backing_paths": [str(path) for path in self.backing_paths],
            "unavailable": [{"series": i, "reason": reason} for i, reason in self.unavailable],
        }
        return complete_report(report_containers(report), "source_description.schema.json")

    def render_text(self) -> str:
        lines = []
        for image in self.images:
            size = image.pixel_size
            sampling = f"{size.x:g} × {size.y:g} {size.unit} (X,Y)" if size else "unknown"
            selectors = [f"{axis.name}={axis.size}" for axis in (image.z, image.t) if axis]
            if image.focus_offsets_nm:
                selectors.append(f"focus (nm)={list(image.focus_offsets_nm)}")
            lines.extend([
                f"[{image.series}] {image.name or ''} {image.input_format} {image.image_type} "
                f"{image.axes} {image.shape} {image.dtype.name}",
                f"  Channels {list(image.channel_names)}",
                f"  Pixel size {sampling}, {len(image.levels)} level(s) " + " ".join(selectors),
            ])
        lines.extend(f"[{i}] Unavailable: {reason}" for i, reason in self.unavailable)
        return "\n".join(escape_terminal(line.rstrip()) for line in lines)


def describe_source(
    path: str | Path,
    *,
    input_format: InputSelection = "auto",
    require_image_type: ImageType | None = None,
    series: int | None = None,
    group: str = "",
    image_type: str | None = None,
    channel_name_field: str | None = None,
    intrinsic_only: bool = False,
    storage_options: dict | None = None,
) -> SourceDescription:
    """Inspect reader-visible images without materializing pixels.

    By default, enumerate the series advertised by the primary reader. Later
    unsupported series are reported separately and never renumbered. Request
    a particular series to inspect only that image or diagnose a failure.
    require_image_type checks every available image in the requested scope.
    """
    resolved = resolve_input_format(path, input_format=input_format)

    def session(index: int, owner: ImageDataset | None = None) -> ImageDataset:
        if owner is not None and resolved == "ome_tiff":
            from .io._tiff_sources.ome import _DiscoverySeries
            return ImageDataset(_DiscoverySeries(owner._source, index))
        return open_dataset(
            path, input_format=resolved, series=index, group=group,
            image_type=image_type, channel_name_field=channel_name_field,
            intrinsic_only=intrinsic_only, storage_options=storage_options,
        )

    def describe(dataset: ImageDataset, index: int) -> tuple[ImageDescription, int]:
        if resolved == "ome_tiff":
            # Do not map every other series just to get one name.
            name = dataset._source.series_name()
            count = len(dataset._source._tiff.series)
        else:
            names = dataset.series_names
            name, count = names[index], len(names)
        z, t = dataset.axis_info("Z"), dataset.axis_info("T")
        # Plane zero supplies XY geometry without selecting pixels for the caller.
        with dataset.plane(z=0 if z else None, t=0 if t else None) as plane:
            image = ImageDescription(
                series=index, name=name, input_format=resolved,
                image_type=plane.image_type, axes=plane.axes, shape=plane.shape,
                dtype=plane.dtype, channel_names=plane.channel_names,
                pixel_size=plane.pixel_size, levels=plane.levels, z=z, t=t,
                focus_offsets_nm=getattr(dataset._source, "focus_offsets_nm", None),
            )
        return image, count

    first = 0 if series is None else integer(series, "series")
    with session(first) as primary:
        image, count = describe(primary, first)
        paths = primary.backing_paths
        images = [image]
        unavailable = []
        if series is None:
            for index in range(1, count):
                try:
                    with session(index, primary) as other:
                        image, _ = describe(other, index)
                except (ValueError, TypeError, IndexError, NotImplementedError) as exc:
                    unavailable.append((index, str(exc)))
                else:
                    images.append(image)
    for image in images:
        check_image_type(image.image_type, require_image_type, series=image.series)
    return SourceDescription(tuple(images), tuple(paths), tuple(unavailable))
