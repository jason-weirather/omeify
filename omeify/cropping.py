"""Named, regional crop exports through the selected OME output writer."""
from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from numbers import Integral
from pathlib import Path
from typing import Any

from .channel_selection import (
    CropChannel,
    _channel_requests,
    _resolved_channels,
)
from .io._writer.configuration import DEFAULT_JPEG_QUALITY, DEFAULT_JPEG_SUBSAMPLING
from .io.base import MultichannelImage
from .io.formats import InputSelection
from .io.image_metadata import integer
from .io.ome_multi_series_writer import OMEImageSeries
from .io.ome_tiff_writer import JPEGSubsampling
from .io.ome_zarr.store import location
from .io.output import OutputFormat, image_writer
from .io.pixel_size import PixelSize
from .io.resolution import resolve_input_format
from .io.source_reader import open_image
from .io.spec import ImageType
from .path_safety import atomic_write_text, check_output_path
from .regions import (
    MAX_GEOJSON_CHARS,
    Region,
    ShatterMode,
    geojson_paths,
    group_outputs,
    load_geojson,
    local_geojson,
    parse_regions,
    pixel_bounds,
    rectangle_feature,
)
from .progress import with_progress
from .reports import complete_report
from .roi_raster import MaskBackground, geometry_crop, mask_fill_value
from .workflow import (
    ChannelRenameMapping,
    RenameChannelsBy,
    validate_channel_rename_mapping,
)

LOGGER = logging.getLogger(__name__)


def load_crop_document(
    *, bounds: Sequence[int] | None = None,
    geojson: Mapping[str, Any] | list[Any] | str | Path | None = None,
) -> tuple[Any, tuple[Path, ...]]:
    """Load one bounded crop input and report any auxiliary file it depends on."""
    if (bounds is None) == (geojson is None):
        raise ValueError("Choose exactly one of bounds or geojson")
    protected: list[Path] = []
    if bounds is not None:
        if len(bounds) != 4:
            raise ValueError("bounds must contain X0 Y0 X1 Y1")
        # Permit negative integer bounds only for explicit clipping.
        if any(isinstance(v, bool) or not isinstance(v, Integral) for v in bounds):
            raise TypeError("Explicit bounds must be integers")
        bounds = tuple(int(v) for v in bounds)
        if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            raise ValueError("Explicit bounds must have X0 < X1 and Y0 < Y1")
        document = rectangle_feature(bounds, name="")
    elif isinstance(geojson, (str, Path)):
        path = Path(geojson)
        with path.open(encoding="utf-8-sig") as handle:
            document = load_geojson(handle.read(MAX_GEOJSON_CHARS + 1))
        protected.append(path)
    else:
        document = geojson
    return document, tuple(protected)


def check_geojson_context(
    document: Any, image_size: list[int] | None = None, series: int | None = None,
) -> dict | None:
    """Validate an optional pixel grid declaration and, if supplied, match the target."""
    context = document.get("omeify") if isinstance(document, Mapping) else None
    if context is None:
        return None
    if not isinstance(context, Mapping):
        raise ValueError("GeoJSON omeify context must be an object")
    if context.get("coordinate_system") != "level0_pixels":
        raise ValueError("GeoJSON must use level0_pixels coordinates")
    size, index = context.get("image_size"), context.get("series")
    if (not isinstance(size, list) or len(size) != 2
            or any(type(n) is not int or n <= 0 for n in size)
            or type(index) is not int or index < 0):
        raise ValueError("GeoJSON requires positive integer dimensions and a zero-based series")
    if image_size is not None and (size != image_size or index != series):
        raise ValueError("GeoJSON image dimensions or series do not match the selected image")
    return {"coordinate_system": "level0_pixels", "image_size": size, "series": index}


def crop_rectangle(
    canvas: tuple[int, int, int, int], width: int, height: int, *,
    square: bool, clip: bool, pad_outside: bool,
) -> tuple[int, int, int, int]:
    """Apply the export edge policy and pixel range limit without reading a raster."""
    # Even when padding beyond the slide, require some source overlap.
    overlap = pixel_bounds(canvas, width, height, clip=clip or pad_outside)
    rectangle = canvas if pad_outside else overlap
    dx, dy = rectangle[2] - rectangle[0], rectangle[3] - rectangle[1]
    if square and dx != dy:
        raise ValueError("Clipping would break the square crop; use --pad-outside")
    if max(dx, dy) > 2_147_483_647:
        raise ValueError("Crop output dimensions exceed the supported pixel-edge range")
    return rectangle


def crop_canvas(region: Region, square: bool, padding: int) -> tuple[int, int, int, int]:
    """Round outward first so that fractional edges cannot produce a one-pixel mismatch."""
    left, top, right, bottom = region.bounds
    x0, y0 = math.floor(left), math.floor(top)
    x1, y1 = math.ceil(right), math.ceil(bottom)
    if square:
        side = max(x1 - x0, y1 - y0)
        x0 -= (side - (x1 - x0)) // 2
        y0 -= (side - (y1 - y0)) // 2
        x1, y1 = x0 + side, y0 + side
    return x0 - padding, y0 - padding, x1 + padding, y1 + padding


def _preflight_paths(
    paths: Sequence[Path], protected: Sequence[str | Path], overwrite: bool,
) -> None:
    """Check all sibling products together, including names after series suffixing."""
    names, resolved, identities = set(), set(), set()
    for path in paths:
        check_output_path(path, protected=protected, overwrite=overwrite)
        target = path.resolve()
        if path.name.casefold() in names or target in resolved:
            raise ValueError("Crop destinations alias each other")
        names.add(path.name.casefold())
        resolved.add(target)
        if path.exists():
            stat = path.stat()
            identity = stat.st_dev, stat.st_ino
            if identity in identities:
                raise ValueError("Crop destinations alias each other")
            identities.add(identity)
    if any(parent in resolved for target in resolved for parent in target.parents):
        raise ValueError("Crop destinations alias each other")


@with_progress
def crop(
    input_path: str | Path, output_path: str | Path, *,
    bounds: Sequence[int] | None = None,
    geojson: Mapping[str, Any] | list[Any] | str | Path | None = None,
    input_format: InputSelection = "auto", series: int = 0,
    require_image_type: ImageType | None = None,
    output_format: OutputFormat = "ome_tiff", group: str = "",
    z: int | None = None, t: int | None = None, image_type: str | None = None,
    intrinsic_only: bool = False, storage_options: dict | None = None,
    shatter: ShatterMode | None = None, clip: bool = False,
    mask_background: MaskBackground = "auto", padding: int = 0,
    pad_outside: bool = False, square: bool = False, output_geojson: bool = False,
    pixel_size: PixelSize | None = None, channel_name_field: str | None = None,
    channels: Sequence[CropChannel] | None = None,
    rename_channels: ChannelRenameMapping | None = None,
    rename_channels_by: RenameChannelsBy | None = None,
    compression: str | None = None, tile_size: int | None = None,
    pyramid_levels: int | None = None, max_workers: int | None = None,
    overwrite: bool = True, cache_directory: str | Path | None = None,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    jpeg_subsampling: JPEGSubsampling = DEFAULT_JPEG_SUBSAMPLING,
    verbose: bool = False,
) -> dict[str, Any]:
    """Export full-resolution rectangles into one named, ordered OME image collection.

    Set verbose=True to show progress in the notebook or terminal.

    Supply exactly one of integer ``bounds=(x0,y0,x1,y1)`` or pixel-coordinate
    ``geojson`` (a dict/list or a JSON file path). Float geometry edges are rounded
    outward. GeoJSON polygons are masked at pixel centers, retaining holes and
    multipart unions; use mask_background='keep' for the legacy bounding box.
    No resampling, stitching or label renumbering occurs.
    Input coordinates are never interpreted as physical units or longitude/latitude.

    ``output_path`` is the exact destination, with one series per ROI in input
    order, even for a single ROI. Series names have a padded one-based index plus
    the supplied name (or ROI). Supplied names never choose paths by default.
    TIFF exports keep the ROI names in Image/@Name. Source coordinates, geometry
    digests and channel selections remain in the operation report. OME-Zarr
    collections also retain their crop provenance in the collection attributes.
    ``shatter='by_index'`` writes one file per ROI; ``shatter='by_name'`` groups
    equal names into files, with unnamed ROIs falling back to their input indices.
    Shattered filenames insert the name/index before the selected format's suffix.
    Bare prefixes receive .ome.tiff or .ome.zarr; no product is written at the prefix.
    All geometry and destinations are checked before writing any pixels. Products
    publish individually; a batch is NOT an all-or-nothing transaction. TIFF RGB
    defaults remain JPEG 90 / 422 / 512; Zarr defaults to lossless Zstd / 512 and
    requires a new local directory for every destination.

    ``channels`` selects logical channels by zero-based integer index or exact
    source name, in output order. ``(selector, output_name)`` renames one selected
    channel. Omitting channels exports all source channels, optionally renamed
    with the same explicit name/index mapping as ``convert``. RGB and labels each
    have one indivisible logical channel. Selection and renaming remain lazy.

    ``square=True`` expands the shorter integer dimension, putting any odd pixel
    on the right or bottom. ``padding`` then adds pixels on every side. Use
    ``mask_background="keep"`` to fill the expanded area with surrounding tissue.
    ``output_geojson=True`` writes a local FeatureCollection per output series
    beside its image, preserving annotation properties. Each region in the
    returned report then includes its ``geojson_path``.

    Out-of-image requests fail unless ``clip=True`` (trim the canvas) or
    ``pad_outside=True`` (fill areas beyond the source). The latter two are
    mutually exclusive. ``mask_background='auto'`` uses white for RGB, zero for
    intensity images and the declared background ID for labels. White on float
    channels is literal 1.0, not a normalized display value.
    """
    series = integer(series, "series")
    if any(not isinstance(v, bool) for v in (clip, overwrite, pad_outside, square, output_geojson)):
        raise TypeError("clip, overwrite, pad_outside, square and output_geojson must be booleans")
    padding = integer(padding, "padding")
    if clip and pad_outside:
        raise ValueError("clip and pad_outside are mutually exclusive")
    if mask_background not in ("auto", "black", "white", "keep"):
        raise ValueError("mask_background must be auto, black, white, or keep")
    if pixel_size is not None and not isinstance(pixel_size, PixelSize):
        raise TypeError("pixel_size must be a PixelSize")
    requests = _channel_requests(channels)
    renames, rename_by = validate_channel_rename_mapping(rename_channels, rename_channels_by)
    if renames and requests is not None and any(name is not None for _, name in requests):
        raise ValueError("Choose either named channel selections or a rename mapping, not both")
    source_path = location(input_path)
    document, auxiliary = load_crop_document(bounds=bounds, geojson=geojson)
    protected = [source_path, *auxiliary]
    regions = parse_regions(document, retain_features=output_geojson)
    outputs = group_outputs(regions, output_path, shatter=shatter, output_format=output_format)
    sidecars = geojson_paths(outputs) if output_geojson else {}
    index_width = max(2, len(str(len(regions))))
    input_format = resolve_input_format(source_path, input_format=input_format)
    reader = open_image(
        source_path, input_format=input_format, series=series,
        channel_name_field=channel_name_field, require_image_type=require_image_type,
        group=group, z=z, t=t, image_type=image_type, intrinsic_only=intrinsic_only,
        storage_options=storage_options,
    )
    with reader:
        resolved_type = reader.image_type
        # Record the actual selected plane, including implicit singleton indices.
        # Group is the caller's selected Zarr context; the series identifies its
        # declared image within that group. Other source types have no group.
        selection = {
            "source_group": group if input_format == "ome_zarr" else None,
            "source_z": (reader.plane_selection.z if reader.plane_selection is not None
                         else None),
            "source_t": (reader.plane_selection.t if reader.plane_selection is not None
                         else None),
        }
        indices, output_names, channel_mapping = _resolved_channels(
            reader.channel_names, requests, renames, rename_by,
        )
        if reader.image_type != "multichannel" and (
            len(indices) != 1 or indices[0] != 0
        ):
            raise ValueError(
                "RGB and label images have one indivisible logical channel (index 0)"
            )
        height, width = reader.levels[0].spatial_shape
        check_geojson_context(document, [width, height], series)
        effective_size = pixel_size or reader.pixel_size
        if effective_size is None:
            raise ValueError("Crop export requires pixel calibration; supply pixel_size explicitly")
        # Preflight every padded extent before opening ANY output writer.
        rectangles = {}
        clipped = set()
        mask_required = {}
        for region in regions:
            canvas = crop_canvas(region, square, padding)
            rectangle = crop_rectangle(
                canvas, width, height, square=square, clip=clip, pad_outside=pad_outside,
            )
            if rectangle != canvas:
                clipped.add(region.index)
            # An integer rectangle can skip masking only without additional margins.
            mask_required[region.index] = mask_background != "keep" and (
                not region.is_integer_rectangle or canvas != region.bounds
            )
            rectangles[region.index] = rectangle
        fill_value = mask_fill_value(reader, mask_background)
        protected.extend(reader.backing_paths)
        paths = [path for path, _ in outputs]
        _preflight_paths([*paths, *sidecars.values()], protected, overwrite)
        # Render before publishing any products. Sidecars may include identifying
        # properties, so keep both their contents and paths out of image metadata.
        annotations = {}
        if output_geojson:
            for _, members in outputs:
                for number, region in enumerate(members):
                    local = local_geojson(region, rectangles[region.index], number)
                    text = json.dumps(local, ensure_ascii=False, allow_nan=False)
                    if len(text) + 1 > MAX_GEOJSON_CHARS:
                        raise ValueError("Translated GeoJSON exceeds the 8 Mi-character limit")
                    text.encode("utf-8")  # Reject unpaired surrogates before image I/O.
                    annotations[region.index] = text
        # Masked RGB crops default to lossless TIFF storage so JPEG cannot bleed
        # boundary colors back into the black/white background. An explicit
        # compression choice is always authoritative (including lossy JPEG).
        compression_for_crop = compression
        if (compression is None and output_format == "ome_tiff"
                and reader.image_type == "rgb"
                and (any(mask_required.values()) or pad_outside)):
            compression_for_crop = "Deflate"
        writers = []
        for path, members in outputs:
            writers.append((image_writer(
                path, output_format=output_format, collection=True,
                compression=compression_for_crop, tile_size=tile_size,
                pyramid_levels=pyramid_levels,
                jpeg_quality=jpeg_quality, jpeg_subsampling=jpeg_subsampling,
                max_workers=max_workers, overwrite=overwrite, cache_directory=cache_directory,
            ), members))
        source_grid = {"coordinate_system": "level0_pixels", "source_size": [width, height]}
        crop_details = {
            "shatter": shatter, "source_series": series, **selection,
            "crop_mode": ("bounding_rectangle" if mask_background == "keep" else "polygon_mask"),
            "mask_background": mask_background, "fill_value": fill_value,
            "padding": padding, "pad_outside": pad_outside,
            "channel_mapping": channel_mapping,
        }
        results = []
        with reader.with_metadata(pixel_size=effective_size) as image:
            with ExitStack() as channel_stack:
                selected = image
                if indices != tuple(range(image.channel_count)):
                    selected = channel_stack.enter_context(MultichannelImage.from_channels(
                        [image[index] for index in indices], channel_names=output_names,
                    ))
                elif output_names != image.channel_names:
                    selected = channel_stack.enter_context(image.with_metadata(
                        channel_names=output_names,
                    ))
                for writer, members in writers:
                    LOGGER.info("Cropping %s region(s) into %s", len(members), writer.path)
                    roi_records = []
                    with ExitStack() as stack:
                        entries = []
                        for output_series, region in enumerate(members):
                            x0, y0, x1, y1 = rectangles[region.index]
                            # The polygon source reads only the overlapping pixels
                            # and masks a single writer-requested tile at a time.
                            # keep preserves bbox pixels but still supports optional
                            # padding beyond image edges.
                            if not mask_required[region.index] and not pad_outside:
                                view = stack.enter_context(selected.crop(y0, y1, x0, x1))
                            else:
                                view = stack.enter_context(geometry_crop(
                                    selected, (x0, y0, x1, y1), polygons=region.polygons,
                                    mask=mask_required[region.index], fill_value=fill_value,
                                ))
                            name = f"{region.index:0{index_width}d} - {region.name or 'ROI'}"
                            entries.append(OMEImageSeries(name, view))
                            roi_records.append({
                                "input_index": region.index, "name": region.name,
                                "output_series": output_series, "output_name": name,
                                "bounds": [x0, y0, x1, y1],
                                "requested_bounds": list(region.bounds),
                                "clipped": region.index in clipped,
                                "source_offset_xy": [x0, y0],
                                "geometry_type": region.geometry_type,
                                "geometry_sha256": region.geometry_sha256,
                                "mask_applied": mask_required[region.index],
                            })
                        if output_format == "ome_zarr":
                            provenance = complete_report(
                                {**source_grid, **crop_details, "regions": roi_records},
                                "crop_provenance.schema.json",
                            )
                            write_report = writer.write(entries, provenance=provenance)
                        else:
                            write_report = writer.write(entries)
                    if output_geojson:
                        for record in roi_records:
                            index = record["input_index"]
                            path = sidecars[index]
                            try:
                                atomic_write_text(
                                    path, annotations[index], overwrite=overwrite,
                                    protected=protected,
                                )
                            except (OSError, ValueError) as exc:
                                raise OSError(
                                    f"Image {writer.path} completed but GeoJSON "
                                    f"{path} failed: {exc}"
                                ) from exc
                        # Detach report-only fields from any retained Zarr provenance.
                        roi_records = [
                            {**record, "geojson_path": str(sidecars[record["input_index"]])}
                            for record in roi_records
                        ]
                    results.append({"path": str(writer.path), "regions": roi_records,
                                    "write_report": write_report})
    report = {
        "input_path": str(source_path), "input_format": input_format, "image_type": resolved_type,
        "output_path": str(output_path), "clip": clip, "square": square,
        "outputs": results, **crop_details,
    }
    if output_format == "ome_tiff":
        report.update(source_grid)
    return complete_report(report, "crop_report.schema.json")
