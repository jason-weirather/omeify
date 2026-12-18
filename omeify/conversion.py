from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path
from collections.abc import Sequence
from typing import Literal

from contextlib import ExitStack

from .channel_selection import (
    CropChannel,
    require_roi_channel_identity,
    resolve_channel_selection,
)
from .io.image_metadata import integer
from .io.base import MultichannelImage
from ._version import get_version_info
from .io._writer.configuration import (
    DEFAULT_JPEG_QUALITY,
    DEFAULT_JPEG_SUBSAMPLING,
    resolve_compression_name,
    resolve_downsample,
    resolve_tile_size,
)
from .io.ome_tiff_writer import JPEGSubsampling
from .io.pixel_size import PixelSize, normalize_ome_pixel_size
from .io.resolution import resolve_input_format
from .io.formats import InputSelection
from .io.source_reader import open_image
from .io.spec import ImageType
from .io.plain_tiff import PlainTiffReader
from .provenance import readable_runtime
from .progress import with_progress
from .reports import complete_report
from .io.output import OutputFormat, image_writer
from .workflow import (
    ChannelRenameMapping,
    RenameChannelsBy,
    build_input_report,
    log_channel_mapping,
    log_source_summary,
    validate_channel_rename_mapping as _validate_channel_rename_mapping,
    validate_image_paths,
)

LOGGER = logging.getLogger(__name__)

DownsampleMethod = Literal["mean", "nearest"]


@with_progress
def convert(
    input_path: str | Path,
    output_path: str | Path,
    *,
    input_format: InputSelection = "auto",
    require_image_type: ImageType | None = None,
    series: int = 0,
    output_format: OutputFormat = "ome_tiff",
    preserve_rois: bool = False,
    group: str = "", z: int | None = None, t: int | None = None,
    z_range=None, t_range=None,
    z_spacing_size: float | None = None, z_spacing_unit: str | None = None,
    z_spacing_ordinal: bool = False, time_increment_s: float | None = None,
    pyramid_axes: str = "xy", pyramid_factors=None, chunk_z: int = 1,
    max_block_bytes: int = 64 * 1024 * 1024,
    image_type: str | None = None, intrinsic_only: bool = False,
    storage_options: dict | None = None,
    channel_name_field: Literal["name", "biomarker", "auto"] | None = None,
    rename_channels: ChannelRenameMapping | None = None,
    rename_channels_by: RenameChannelsBy | None = None,
    channels: Sequence[CropChannel] | None = None,
    pixel_size: PixelSize | None = None,
    compression: str | None = None,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    jpeg_subsampling: JPEGSubsampling = DEFAULT_JPEG_SUBSAMPLING,
    tile_size: int | None = None,
    pyramid_levels: int | None = None,
    downsample: DownsampleMethod | None = None,
    max_workers: int | None = None,
    display_uuid: bool = True,
    software: str | None = None,
    overwrite: bool = True,
    cache_directory: str | Path | None = None,
    verbose: bool = False,
) -> dict[str, object]:
    """Normalize one supported image into a canonical OME-TIFF or OME-Zarr product.

    Set verbose=True to show progress in the notebook or terminal.

    This is the public Python counterpart to ``omeify convert``. Source-format
    readers live in :mod:`omeify.io`; this function only selects the reader,
    applies explicit channel-renaming policy, and delegates all output
    construction and verification to the selected output writer.

    ``output_format="ome_zarr"`` selects a new local NGFF 0.5 / Zarr v3 store.
    HTTP(S) input uses ``input_format="ome_zarr"``; group/z/t select its image plane.

    TIFF compression and tile size follow the image's type, not the input profile:
    RGB uses lossy JPEG quality 90 / 4:2:2 and 512-pixel tiles; non-RGB uses lossless
    LZW and 1024-pixel tiles. Choose lossless TIFF compression explicitly for exact
    RGB samples. Zarr defaults to lossless Zstd and 512-pixel spatial chunks for
    every supported image type, independent of those TIFF storage defaults.

    ``rename_channels`` uses native Python key types: strings in ``name`` mode
    and zero-based integers in ``index`` mode. The CLI converts JSON string keys
    into those same semantic values before calling this function.
    """

    series = integer(series, "series")
    input_format = resolve_input_format(input_path, input_format=input_format)
    if not isinstance(preserve_rois, bool):
        raise TypeError("preserve_rois must be bool")
    if preserve_rois and (input_format != "ome_tiff" or output_format != "ome_tiff"):
        raise ValueError("--preserve-rois requires OME-TIFF input and OME-TIFF output")

    from .dataset_workflow import process_dataset, stack_requested
    from .io.dataset import open_dataset

    # Preserve an entire selected image unless the Z/T selectors identify
    # one 2D observation. Borrow the same open source for dataset conversion.
    if input_format in {"ome_tiff", "ome_zarr", "czi"}:
        with open_dataset(input_path, input_format=input_format, series=series, group=group,
                          require_image_type=require_image_type,
                          image_type=image_type, intrinsic_only=intrinsic_only,
                          storage_options=storage_options) as dataset:
            if stack_requested(dataset, z=z, t=t, z_range=z_range, t_range=t_range):
                if channel_name_field is not None:
                    raise ValueError("channel_name_field does not apply to stack workflows")
                downsample = resolve_downsample(dataset.image_type, downsample)
                return process_dataset(input_path, output_path, opened_dataset=dataset, operation='convert',
                    preserve_rois=preserve_rois,
                    input_format=input_format, output_format=output_format, series=series, group=group,
                    z=z, t=t, z_range=z_range, t_range=t_range,
                    image_type=image_type, intrinsic_only=intrinsic_only, storage_options=storage_options,
                    rename_channels=rename_channels, rename_channels_by=rename_channels_by,
                    channels=channels,
                    pixel_size=pixel_size, z_spacing_size=z_spacing_size, z_spacing_unit=z_spacing_unit,
                    z_spacing_ordinal=z_spacing_ordinal, time_increment_s=time_increment_s,
                    pyramid_axes=pyramid_axes, pyramid_factors=pyramid_factors, chunk_z=chunk_z,
                    max_block_bytes=max_block_bytes, compression=compression, tile_size=tile_size,
                    pyramid_levels=pyramid_levels, downsample=downsample, max_workers=max_workers,
                    display_uuid=display_uuid, software=software, overwrite=overwrite,
                    cache_directory=cache_directory, jpeg_quality=jpeg_quality, jpeg_subsampling=jpeg_subsampling)

    elif z_range is not None or t_range is not None:
        raise ValueError("Z/T ranges require OME-TIFF, OME-Zarr or CZI input")
    if (z_spacing_size is not None or z_spacing_unit is not None or z_spacing_ordinal
            or time_increment_s is not None or pyramid_axes != "xy"
            or pyramid_factors is not None or chunk_z != 1 or max_block_bytes != 64*1024*1024):
        raise ValueError("Stack calibration/pyramid options require a non-singleton or ranged Z/T selection")

    input_file, output_file = validate_image_paths(
        input_path,
        output_path,
        overwrite=overwrite, input_format=input_format, output_format=output_format,
    )
    normalized_renames, normalized_rename_mode = _validate_channel_rename_mapping(
        rename_channels,
        rename_channels_by,
    )
    if pixel_size is not None and not isinstance(pixel_size, PixelSize):
        raise TypeError("pixel_size must be a PixelSize instance")

    start_epoch = time.time()
    LOGGER.info(
        "Convert workflow: opening %s as input type %s, series %s",
        input_file,
        input_format,
        int(series),
    )
    reader = open_image(
        input_file,
        input_format=input_format,
        series=int(series),
        require_image_type=require_image_type, channel_name_field=channel_name_field,
        group=group, z=z, t=t, image_type=image_type, intrinsic_only=intrinsic_only,
        storage_options=storage_options,
    )

    with reader:
        downsample = resolve_downsample(reader.image_type, downsample)
        preserved_rois = None
        if preserve_rois:
            from .roi_metadata import load_preserved_rois
            preserved_rois = load_preserved_rois(input_file, series=series)
        source_pixel_size = reader.pixel_size
        effective_pixel_size = pixel_size or source_pixel_size
        if effective_pixel_size is None:
            raise ValueError(
                "Input does not provide a usable physical pixel size. Supply both "
                "--pixel-size-x and --pixel-size-y (optionally --pixel-size-unit), or "
                "pixel_size=PixelSize(x, y, unit) in Python, so omeify can satisfy "
                "its output contract."
            )

        log_source_summary(
            LOGGER,
            reader,
            source_pixel_size=source_pixel_size,
            effective_pixel_size=effective_pixel_size,
            pixel_size_overridden=pixel_size is not None,
        )
        source_channels = tuple(reader.channels)
        indices, output_channel_names, channel_mapping = resolve_channel_selection(
            reader.channel_names, reader.image_type, channels,
            normalized_renames, normalized_rename_mode,
        )
        require_roi_channel_identity(indices, reader.channel_count, preserve_rois=preserve_rois)
        if channels is None:
            log_channel_mapping(
                LOGGER, source_channels, output_channel_names,
                rename_mode=normalized_rename_mode,
            )
        else:
            LOGGER.info("Selected source-to-output channels: %s", channel_mapping)
        effective_compression = (resolve_compression_name(reader.image_type, compression)
                                 if output_format == "ome_tiff" else compression or "ZSTD")
        effective_tile_size = (resolve_tile_size(reader.image_type, tile_size)
                               if output_format == "ome_tiff" else 512 if tile_size is None else tile_size)
        LOGGER.info(
            "Convert fidelity boundary: source samples retain dtype %s and intensity scale; "
            "RGB output is color-managed to sRGB before compression",
            reader.dtype,
        )
        if effective_compression.strip().lower() in {"jpeg", "jpg"}:
            LOGGER.info(
                "Output storage: JPEG quality %s, subsampling %s; RGB pixels are re-encoded",
                jpeg_quality,
                jpeg_subsampling,
            )
        else:
            LOGGER.info("Output storage: %s lossless compression", effective_compression)
        LOGGER.info(
            "Using the shared image writer directly on the source reader "
            "(tile=%s, downsample=%s)",
            effective_tile_size,
            downsample,
        )
        writer = image_writer(
            output_file, output_format=output_format,
            compression=effective_compression,
            jpeg_quality=jpeg_quality,
            jpeg_subsampling=jpeg_subsampling,
            tile_size=effective_tile_size,
            pyramid_levels=pyramid_levels,
            downsample=downsample,
            max_workers=max_workers,
            display_uuid=display_uuid,
            software=software,
            overwrite=overwrite,
            cache_directory=cache_directory,
        )
        writer_started = time.monotonic()
        with ExitStack() as views:
            selected = reader
            if indices != tuple(range(reader.channel_count)):
                selected = views.enter_context(MultichannelImage.from_channels(
                    [reader[index] for index in indices], channel_names=output_channel_names,
                ))
            with selected.with_metadata(
                channel_names=output_channel_names, pixel_size=effective_pixel_size,
            ) as output_image:
                write_report = (writer.write(output_image, preserved_rois=preserved_rois)
                                if preserve_rois else writer.write(output_image))
        LOGGER.info(
            "Shared writer path completed in %s",
            readable_runtime(time.monotonic() - writer_started),
        )

        input_report = build_input_report(reader, input_file, source_pixel_size)
        if isinstance(reader, PlainTiffReader):
            input_report["calibration"] = {
                "source": "explicit_override" if pixel_size is not None else "tiff_resolution",
                "tiff_resolution": reader.tiff_resolution_tags,
                "effective_pixel_size": list(normalize_ome_pixel_size(effective_pixel_size).to_tuple()),
            }
        if input_format in {"ome_tiff", "ome_zarr", "czi", "ndpi", "ndpis"}:
            selected_z, selected_t = reader.plane_selection.z, reader.plane_selection.t

    output_size = write_report["output_file"]["size_bytes"]
    output_report = dict(write_report["output_file"])
    image_report = dict(write_report["image"])
    pyramid_report = dict(write_report["pyramid"])
    options = dict(write_report["options"])
    options.update(
        {
            "input_format": input_format,
            "series": int(series),
            "preserve_rois": preserve_rois,
            "rename_channels": {str(key): value for key, value in normalized_renames.items()},
            "rename_channels_by": normalized_rename_mode,
            "channel_name_field": channel_name_field,
            "pixel_size_override": None if pixel_size is None else list(pixel_size.to_tuple()),
        }
    )


    if channels is not None:
        options["channel_mapping"] = channel_mapping
    if input_format in {"ome_tiff", "ome_zarr", "czi", "ndpi", "ndpis"}:
        options.update(z=selected_z, t=selected_t)
    if input_format == "ome_zarr":
        options.update(group=group, intrinsic_only=intrinsic_only)
    if image_type is not None:
        options["image_type_override"] = image_type
    stop_epoch = time.time()
    report: dict[str, object] = {
        "ome": write_report["ome"],
        "miti_header": write_report["miti_header"],
        "input_file": input_report,
        "output_file": output_report,
        "image": image_report,
        "pyramid": pyramid_report,
        "verification": write_report["verification"],
        "options": options,
        "conversion_stats": {
            "start_time": datetime.fromtimestamp(start_epoch).strftime("%Y-%m-%d %H:%M:%S"),
            "stop_time": datetime.fromtimestamp(stop_epoch).strftime("%Y-%m-%d %H:%M:%S"),
            "run_time": readable_runtime(stop_epoch - start_epoch),
            "output_to_input_size_ratio": (
                output_size / int(input_report["size_bytes"])
                if input_report["size_bytes"]
                else None
            ),
        },
        "versions": get_version_info(),
    }
    LOGGER.info(
        "Convert complete: %s (%s bytes) in %s",
        output_file,
        f"{output_size:,}",
        readable_runtime(stop_epoch - start_epoch),
    )
    return complete_report(report, "conversion_report.schema.json")
