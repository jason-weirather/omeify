from __future__ import annotations

import logging
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from collections.abc import Sequence
from typing import Literal

import numpy as np

from .channel_selection import CropChannel, resolve_channel_selection, require_roi_channel_identity
from ._version import get_version_info
from .dtype_mutation import (
    DEFAULT_AUTO_MAX_NORMALIZED_RMSE,
    DEFAULT_SAMPLE_PIXELS_PER_CHANNEL,
    DTYPE_MUTATION_PROTOCOL_VERSION,
    DTypeMutationSource,
    RANGE_MODES,
    RangeMode,
    TARGET_DTYPES,
    TargetDType,
    analyze_dtype_mutation,
)
from .io._writer.configuration import normalize_float32_mantissa_bits
from .io._writer.precision import float32_significant_bits
from .io.base import MultichannelImage
from .io.ome_tiff_writer import DownsampleMethod
from .io.pixel_size import PixelSize
from .io.resolution import resolve_input_format
from .io.formats import MUTATION_INPUT_FORMATS, MutationSelection
from .io.source_reader import open_image
from .io.spec import ImageType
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
    validate_channel_rename_mapping,
    validate_image_paths,
)

LOGGER = logging.getLogger(__name__)

FLOAT32_PRECISION_MUTATION_PROTOCOL_VERSION = "1.0"


@with_progress
def mutate(
    input_path: str | Path,
    output_path: str | Path,
    *,
    input_format: MutationSelection = "auto",
    require_image_type: ImageType | None = None,
    dtype: TargetDType | None = None,
    float32_mantissa_bits: int | None = None,
    range_mode: RangeMode | None = None,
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
    sample_pixels_per_channel: int = DEFAULT_SAMPLE_PIXELS_PER_CHANNEL,
    auto_max_normalized_rmse: float = DEFAULT_AUTO_MAX_NORMALIZED_RMSE,
    compression: str | None = None,
    tile_size: int | None = None,
    pyramid_levels: int | None = None,
    downsample: DownsampleMethod = "mean",
    max_workers: int | None = None,
    display_uuid: bool = True,
    software: str | None = None,
    overwrite: bool = True,
    cache_directory: str | Path | None = None,
    verbose: bool = False,
) -> dict[str, object]:
    """Write an explicitly pixel-mutated OME image from one planar float source.

    Set verbose=True to show progress in the notebook or terminal.

    Exactly one mutation is selected:

    * ``dtype=`` converts float32/float64 pixels to uint8 or uint16 using the
      existing measured and reported dtype-mutation policy.
    * ``float32_mantissa_bits=`` keeps float32 storage and exponent range while
      rounding the stored fraction to the requested number of bits.

    Both operations use the same output writer selection as conversion and rebuild
    all pyramid levels from the mutated representation. ``output_format="ome_zarr"``
    selects a new local NGFF 0.5 / Zarr v3 store.
    """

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
                return process_dataset(input_path, output_path, opened_dataset=dataset, operation='mutate',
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
                    cache_directory=cache_directory, dtype=dtype, float32_mantissa_bits=float32_mantissa_bits,
                    range_mode=range_mode, sample_pixels_per_channel=sample_pixels_per_channel,
                    auto_max_normalized_rmse=auto_max_normalized_rmse)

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
    if input_format not in MUTATION_INPUT_FORMATS:
        raise ValueError(f"Unsupported input_format {input_format!r}")
    normalized_renames, normalized_rename_mode = validate_channel_rename_mapping(
        rename_channels,
        rename_channels_by,
    )

    dtype_requested = dtype is not None
    precision_requested = float32_mantissa_bits is not None
    if dtype_requested == precision_requested:
        raise ValueError(
            "mutate requires exactly one pixel mutation: set dtype= or "
            "float32_mantissa_bits=, but not both"
        )

    normalized_mantissa_bits: int | None = None
    effective_range_mode: RangeMode | None = None
    if dtype_requested:
        if dtype not in TARGET_DTYPES:
            raise ValueError("dtype must be 'uint8' or 'uint16'")
        effective_range_mode = "auto" if range_mode is None else range_mode
        if effective_range_mode not in RANGE_MODES:
            raise ValueError("range_mode must be 'auto', 'preserve', or 'full'")
    else:
        if range_mode is not None:
            raise ValueError("range_mode is only valid with dtype mutation")
        normalized_mantissa_bits = normalize_float32_mantissa_bits(
            float32_mantissa_bits
        )
        assert normalized_mantissa_bits is not None
        if normalized_mantissa_bits == 23:
            raise ValueError(
                "float32_mantissa_bits=23 retains full float32 precision; use convert "
                "when no pixel-value mutation is intended"
            )

    if pixel_size is not None and not isinstance(pixel_size, PixelSize):
        raise TypeError("pixel_size must be a PixelSize instance")
    if compression is not None and compression.strip().lower() in {"jpeg", "jpg"}:
        raise ValueError("quantitative mutation output requires lossless compression")

    operation = "dtype" if dtype_requested else "float32_precision"
    start_epoch = time.time()
    LOGGER.info(
        "Mutate workflow: opening %s as input type %s, series %s; operation=%s",
        input_file,
        input_format,
        int(series),
        operation,
    )
    reader = open_image(
        input_file,
        input_format=input_format,
        series=int(series),
        require_image_type=require_image_type, channel_name_field=channel_name_field,
        group=group, z=z, t=t, image_type=image_type, intrinsic_only=intrinsic_only,
        storage_options=storage_options,
    )
    with reader, ExitStack() as stack:
        preserved_rois = None
        if preserve_rois:
            from .roi_metadata import load_preserved_rois
            preserved_rois = load_preserved_rois(input_file, series=series)
        if reader._metadata.unrepresented_geometry:
            raise ValueError("Additional NGFF spatial relationships require an explicit intrinsic_only export")
        if reader.image_type == "rgb":
            raise ValueError("mutation currently supports planar grayscale channels only")
        if reader.axes not in {"YX", "CYX"}:
            raise ValueError(
                f"mutation requires planar YX or CYX output, found {reader.axes!r}"
            )
        if not np.issubdtype(reader.dtype, np.floating):
            raise TypeError(
                f"mutation requires float32 or float64 input, found {reader.dtype}"
            )
        if precision_requested and reader.dtype != np.dtype("float32"):
            raise TypeError(
                "float32 mantissa mutation requires float32 input; "
                f"found {reader.dtype}"
            )

        source_pixel_size = reader.pixel_size
        effective_pixel_size = pixel_size or source_pixel_size
        if effective_pixel_size is None:
            raise ValueError(
                "Input does not provide a usable physical pixel size; mutation will not "
                "invent one"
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
        selected = reader
        if indices != tuple(range(reader.channel_count)):
            selected = stack.enter_context(MultichannelImage.from_channels(
                [reader[index] for index in indices], channel_names=output_channel_names,
            ))

        dtype_mutation_report: dict[str, object] | None = None
        float_precision_report: dict[str, object] | None = None

        if dtype_requested:
            assert dtype is not None
            assert effective_range_mode is not None
            LOGGER.info(
                "Mutation boundary: %s -> %s using range mode %s; source metadata and "
                "geometry remain on the shared conversion path",
                reader.dtype,
                dtype,
                effective_range_mode,
            )
            LOGGER.info(
                "Scanning every full-resolution channel before writing so each channel gets "
                "one fixed, auditable mapping"
            )
            analysis_started = time.monotonic()
            plans = analyze_dtype_mutation(
                selected,
                dtype=dtype,
                range_mode=effective_range_mode,
                sample_pixels_per_channel=sample_pixels_per_channel,
                auto_max_normalized_rmse=auto_max_normalized_rmse,
            )
            LOGGER.info(
                "Mutation planning completed in %s",
                readable_runtime(time.monotonic() - analysis_started),
            )
            transformed = stack.enter_context(
                MultichannelImage(DTypeMutationSource(selected, plans))
            )
            writer_mantissa_bits = None
            dtype_mutation_report = {
                "protocol_version": DTYPE_MUTATION_PROTOCOL_VERSION,
                "source_dtype": reader.dtype.name,
                "target_dtype": dtype,
                "range_mode": effective_range_mode,
                "rounding": "nearest, ties to even",
                "clipping_policy": "none for finite source values",
                "automatic_range_policy": {
                    "near_integer_tolerance": 0.01,
                    "moderate_near_integer_fraction": 0.10,
                    "moderate_enrichment_over_uniform_fractional_parts": 5.0,
                    "strong_near_integer_fraction": 0.50,
                    "strong_enrichment_over_uniform_fractional_parts": 10.0,
                    "maximum_unit_rounding_normalized_rmse": float(
                        auto_max_normalized_rmse
                    ),
                    "decision": (
                        "Auto preserves unit scale when the nearest-integer range fits the "
                        "target dtype and either full-resolution nonzero values provide "
                        "strong integer-lattice evidence or unit-rounding RMSE is within the "
                        "configured fraction of the sampled nonzero robust intensity span; "
                        "otherwise it uses a zero-anchored linear mapping."
                    ),
                },
                "channels": [plan.report for plan in plans],
            }
        else:
            assert normalized_mantissa_bits is not None
            transformed = selected
            writer_mantissa_bits = normalized_mantissa_bits
            precision_bits = normalized_mantissa_bits + 1
            significant_bits = float32_significant_bits(normalized_mantissa_bits)
            LOGGER.info(
                "Mutation boundary: float32 storage retained with %s fraction bits "
                "(%s-bit significand precision, OME SignificantBits=%s)",
                normalized_mantissa_bits,
                precision_bits,
                significant_bits,
            )
            float_precision_report = {
                "protocol_version": FLOAT32_PRECISION_MUTATION_PROTOCOL_VERSION,
                "source_dtype": "float32",
                "target_dtype": "float32",
                "float32_mantissa_bits": normalized_mantissa_bits,
                "float_significand_precision_bits": precision_bits,
                "ome_significant_bits": significant_bits,
                "rounding": "nearest, ties to even",
                "lossy": True,
                "storage_dtype_preserved": True,
                "float32_exponent_range_preserved": True,
                "description": (
                    "The float32 storage type and exponent range are preserved while lower "
                    "fraction bits are rounded away before writing. Pyramid levels are rebuilt "
                    "from the precision-trimmed representation and rounded to the same precision."
                ),
            }

        LOGGER.info(
            "Using the shared image writer through a streaming mutation adapter "
            "(compression=%s, tile=%s, downsample=%s)",
            compression,
            tile_size,
            downsample,
        )
        writer = image_writer(
            output_file, output_format=output_format,
            compression=compression,
            tile_size=tile_size,
            pyramid_levels=pyramid_levels,
            downsample=downsample,
            max_workers=max_workers,
            display_uuid=display_uuid,
            software=software,
            float32_mantissa_bits=writer_mantissa_bits,
            overwrite=overwrite,
            cache_directory=cache_directory,
        )
        writer_started = time.monotonic()
        with transformed.with_metadata(
            channel_names=output_channel_names, pixel_size=effective_pixel_size,
        ) as output_image:
            write_report = (writer.write(output_image, preserved_rois=preserved_rois)
                            if preserve_rois else writer.write(output_image))
        LOGGER.info(
            "Shared writer path completed in %s",
            readable_runtime(time.monotonic() - writer_started),
        )

        input_report = build_input_report(
            reader,
            input_file,
            source_pixel_size,
            always_include_source_miti_header=True,
        )
        if input_format in {"ome_tiff", "ome_zarr", "czi"}:
            selected_z, selected_t = reader.plane_selection.z, reader.plane_selection.t

    output_size = write_report["output_file"]["size_bytes"]
    output_report = dict(write_report["output_file"])
    options = dict(write_report["options"])
    options.update(
        {
            "operation": operation,
            "input_format": input_format,
            "series": int(series),
            "preserve_rois": preserve_rois,
            "channel_name_field": channel_name_field,
            "rename_channels": {str(key): value for key, value in normalized_renames.items()},
            "rename_channels_by": normalized_rename_mode,
            "pixel_size_override": (
                None if pixel_size is None else list(pixel_size.to_tuple())
            ),
        }
    )
    if dtype_requested:
        options.update(
            {
                "dtype": dtype,
                "range_mode": effective_range_mode,
                "sample_pixels_per_channel": int(sample_pixels_per_channel),
                "auto_max_normalized_rmse": float(auto_max_normalized_rmse),
            }
        )
    else:
        options["float32_mantissa_bits"] = normalized_mantissa_bits

    if channels is not None:
        options["channel_mapping"] = channel_mapping
    if input_format in {"ome_tiff", "ome_zarr", "czi"}:
        options.update(z=selected_z, t=selected_t)
    if input_format == "ome_zarr":
        options.update(group=group, intrinsic_only=intrinsic_only)
    if image_type is not None:
        options["image_type_override"] = image_type
    stop_epoch = time.time()
    report: dict[str, object] = {
        "operation": operation,
        "ome": write_report["ome"],
        "miti_header": write_report["miti_header"],
        "input_file": input_report,
        "output_file": output_report,
        "image": write_report["image"],
        "pyramid": write_report["pyramid"],
        "verification": write_report["verification"],
        "options": options,
        "mutation_stats": {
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
    if dtype_mutation_report is not None:
        report["dtype_mutation"] = dtype_mutation_report
    if float_precision_report is not None:
        report["float_precision_mutation"] = float_precision_report

    LOGGER.info(
        "Mutate complete: %s (%s bytes) in %s",
        output_file,
        f"{output_size:,}",
        readable_runtime(stop_epoch - start_epoch),
    )
    return complete_report(report, "mutation_report.schema.json")
