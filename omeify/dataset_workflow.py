"""Explicit stack workflows; ordinary 2D conversion/mutation stay on their old path."""
from __future__ import annotations

from contextlib import ExitStack

from .channel_selection import resolve_channel_selection, require_roi_channel_identity
from .io.dataset import open_dataset
from .io.image_metadata import integer
from .io.pixel_size import PixelSize, canonical_length_unit
from .io.output import image_writer
from .reports import complete_report
from .workflow import validate_channel_rename_mapping, validate_image_paths


def stack_requested(dataset, *, z=None, t=None, z_range=None, t_range=None):
    """Whether the selected image needs the dataset writer, not a 2D Image.

    Conversion and mutation retain each omitted Z/T axis. An explicitly selected
    plane becomes an ordinary Image only when no non-singleton axis remains.
    Ranges use the dataset writer even when they happen to contain one section.
    """
    if z_range is not None or t_range is not None:
        return True
    return any(
        index is None and (info := dataset.axis_info(name)) is not None and info.size > 1
        for name, index in (("Z", z), ("T", t))
    )


def stack_selection(dataset, *, z=None, t=None, z_range=None, t_range=None):
    """Resolve Z/T scopes; omitted axes retain their entire available extent."""
    result, record = {}, {}
    for name, index, bounds in (("Z", z, z_range), ("T", t, t_range)):
        info = dataset.axis_info(name)
        if index is not None and bounds is not None:
            raise ValueError(f"{name} index and range are mutually exclusive")
        if bounds is not None:
            if len(bounds) != 2:
                raise ValueError(f"{name} range requires a half-open (start, stop) pair")
            lo, hi = (integer(v, name + " range") for v in bounds)
            value = slice(lo, hi)
        elif index is not None:
            value = index
        else:
            value = slice(None) if info is not None else None
        indices = dataset._indices(name, value, 0)
        result[name.lower()] = value if isinstance(value, slice) else indices[0]
        record[name.lower()] = None if info is None else [indices[0], indices[-1] + 1]
    return result, record


def resolve_z_spacing(dataset, *, z_spacing_size=None, z_spacing_unit=None,
                      z_spacing_ordinal=False):
    """Enforce deliberate physical or index-only Z semantics for Z/T operations.

    `z_spacing_size` and unit are a caller-authored physical calibration, not
    a source inference. They are normalized to µm at the writer boundary.
    ``None`` means retain the source scale, not set it to a numerical default.
    """
    if not isinstance(z_spacing_ordinal, bool):
        raise TypeError("z_spacing_ordinal must be bool")
    if z_spacing_ordinal and (z_spacing_size is not None or z_spacing_unit is not None):
        raise ValueError("--z-spacing-ordinal conflicts with --z-spacing-size/--z-spacing-unit")
    if z_spacing_size is None and z_spacing_unit is not None:
        raise ValueError("--z-spacing-unit requires --z-spacing-size")
    override = None
    if z_spacing_size is not None:
        # Match the established XY physical-length conversions, and reject
        # non-finite, nonpositive, unsupported and underflowed units.
        override = PixelSize(z_spacing_size, z_spacing_size,
                             z_spacing_unit or "µm").converted_to("µm").x
    info = dataset.axis_info("Z")
    if info is None or info.size <= 1:
        if override is not None or z_spacing_ordinal:
            raise ValueError("Z spacing options require an output with multiple Z sections")
        return None, "not_applicable"

    from .io.dataset_writer import _physical_axis
    source, _ = _physical_axis(dataset, "Z", "µm")
    if z_spacing_ordinal:
        if source is not None:
            raise ValueError("Source Z spacing is already calibrated; --z-spacing-ordinal "
                             "cannot discard known physical spacing")
        return None, "ordinal"
    if override is not None:
        return override, "override"
    if source is None:
        raise ValueError(
            f"Selected dataset contains {info.size} Z sections without physical Z spacing. "
            "If Z is intentionally index-only, use --z-spacing-ordinal "
            "(Python: z_spacing_ordinal=True). Otherwise provide --z-spacing-size "
            "VALUE [--z-spacing-unit UNIT] (Python: z_spacing_size=VALUE, "
            "z_spacing_unit='µm'); the default unit is µm."
        )
    return None, "source"


def process_dataset(input_path, output_path, *, operation, input_format, output_format="ome_tiff",
        series=0, group="", z=None, t=None, z_range=None, t_range=None,
        preserve_rois=False,
        image_type=None, intrinsic_only=False, storage_options=None,
        rename_channels=None, rename_channels_by=None, channels=None, pixel_size=None,
        z_spacing_size=None, z_spacing_unit=None, z_spacing_ordinal=False,
        time_increment_s=None, pyramid_axes="xy", pyramid_factors=None,
        chunk_z=1, max_block_bytes=64*1024*1024, dtype=None, float32_mantissa_bits=None,
        range_mode=None, sample_pixels_per_channel=262144, auto_max_normalized_rmse=.005,
        compression=None,tile_size=None,pyramid_levels=None,downsample="mean",max_workers=None,
        display_uuid=True,software=None,overwrite=True,cache_directory=None,
        jpeg_quality=90,jpeg_subsampling="422",opened_dataset=None):
    """Write the selected regular dataset, preserving fresh metadata policy."""
    if preserve_rois and (input_format != "ome_tiff" or output_format != "ome_tiff"):
        raise ValueError("--preserve-rois requires OME-TIFF input and OME-TIFF output")
    if operation not in {"convert","mutate"}:
        raise ValueError("Unsupported dataset operation")
    if input_format not in {"ome_tiff", "ome_zarr", "czi"}:
        raise ValueError("Stack workflows require OME-TIFF, OME-Zarr or CZI input")
    if output_format == "ome_tiff" and (pyramid_axes != "xy" or pyramid_factors is not None or
                                        chunk_z != 1 or max_block_bytes != 64*1024*1024):
        raise ValueError("XYZ pyramid options and chunk_z require OME-Zarr output")
    if operation == "convert" and (dtype is not None or float32_mantissa_bits is not None):
        raise ValueError("Numerical changes belong to mutate, not convert")
    if operation == "mutate":
        if (dtype is None) == (float32_mantissa_bits is None):
            raise ValueError("mutate requires exactly one of dtype or float32_mantissa_bits")
        if float32_mantissa_bits is not None:
            from .io._writer.configuration import normalize_float32_mantissa_bits
            if range_mode is not None:
                raise ValueError("range_mode requires dtype mutation")
            float32_mantissa_bits = normalize_float32_mantissa_bits(float32_mantissa_bits)
            if float32_mantissa_bits == 23:
                raise ValueError(
                    "float32_mantissa_bits=23 retains full float32 precision; use convert "
                    "when no pixel-value mutation is intended"
                )
    source,destination=validate_image_paths(input_path,output_path,input_format=input_format,
                                           output_format=output_format,overwrite=overwrite)
    renames,mode=validate_channel_rename_mapping(rename_channels,rename_channels_by)
    writer=image_writer(destination,output_format=output_format,compression=compression,
        tile_size=tile_size,pyramid_levels=pyramid_levels,downsample=downsample,max_workers=max_workers,
        float32_mantissa_bits=float32_mantissa_bits,overwrite=overwrite,cache_directory=cache_directory,
        display_uuid=display_uuid,software=software,jpeg_quality=jpeg_quality,jpeg_subsampling=jpeg_subsampling)
    with ExitStack() as stack:
        original=(opened_dataset if opened_dataset is not None else stack.enter_context(
            open_dataset(source,input_format=input_format,series=series,group=group,
            image_type=image_type,intrinsic_only=intrinsic_only,storage_options=storage_options)))
        original._ensure_open()
        resolved_type = original.image_type
        indices, names, channel_mapping = resolve_channel_selection(
            original.channel_names, original.image_type, channels, renames, mode,
        )
        require_roi_channel_identity(
            indices, len(original.channel_names), preserve_rois=preserve_rois,
        )
        selection,coordinates=stack_selection(original,z=z,t=t,
                                               z_range=z_range,t_range=t_range)
        if channels is not None:
            selection["channels"] = indices
        selected=stack.enter_context(original.select(**selection))
        z_override, z_policy = resolve_z_spacing(
            selected, z_spacing_size=z_spacing_size, z_spacing_unit=z_spacing_unit,
            z_spacing_ordinal=z_spacing_ordinal)
        prepared=stack.enter_context(selected.with_metadata(channel_names=names,pixel_size=pixel_size,
                            z_spacing_um=z_override,time_increment_s=time_increment_s))
        if prepared.levels[0].plane_metadata.pixel_size is None:
            raise ValueError(
                "Dataset output requires calibrated X/Y pixels. Supply --pixel-size-x and "
                "--pixel-size-y (optionally --pixel-size-unit) or pixel_size=PixelSize(x, y, unit)."
            )
        preserved_rois = None
        if preserve_rois:
            from .roi_metadata import load_preserved_rois
            preserved_rois = load_preserved_rois(source, series=series)
            # Fail before scanning the selected stack for an integer mutation.
            from .io.dataset_writer import DatasetPlaneSource
            preserved_rois.require_matching_geometry(DatasetPlaneSource(prepared).spec)
        mutation=None
        if operation == "mutate":
            if prepared.image_type != "multichannel" or prepared.dtype.kind != "f":
                raise TypeError("Stack mutation requires scalar floating-point intensity data")
            if dtype is not None:
                from .dataset_mutation import analyze_dataset_dtype_mutation, apply_dataset_dtype_mutation
                plans=analyze_dataset_dtype_mutation(prepared,dtype=dtype,range_mode=range_mode or "auto",
                    sample_pixels_per_channel=sample_pixels_per_channel,
                    auto_max_normalized_rmse=auto_max_normalized_rmse)
                mutation={"kind":"integer","source_dtype":prepared.dtype.name,
                    "target_dtype":plans[0].target_dtype.name,"range_mode":range_mode or "auto",
                    "scope":"one fixed mapping per channel across the selected T/Z extent",
                    "sample_layout":"deterministic row-concatenated T/Z raster; no physical interpretation",
                    "channels":[p.report for p in plans]}
                prepared=stack.enter_context(apply_dataset_dtype_mutation(prepared,plans))
            else:
                mutation={"kind":"float_precision","float32_mantissa_bits":float32_mantissa_bits}
        if output_format == "ome_zarr":
            report=writer.write_dataset(prepared,pyramid_axes=pyramid_axes,pyramid_factors=pyramid_factors,
                                        chunk_z=chunk_z,max_block_bytes=max_block_bytes)
        else:
            report=(writer.write_dataset(prepared, preserved_rois=preserved_rois)
                    if preserve_rois else writer.write_dataset(prepared))
    input_report = {"path":str(source), "input_format":input_format, "series":series,
        "image_type":resolved_type,
        "group":group, "z_range":coordinates["z"], "t_range":coordinates["t"],
        "preserve_rois":preserve_rois, "z_spacing_policy":z_policy,
        "z_spacing_override": (None if z_spacing_size is None else {
            "size":float(z_spacing_size),
            "unit":canonical_length_unit(z_spacing_unit or "µm"),
        })}
    if channels is not None:
        input_report["channel_mapping"] = channel_mapping
    return complete_report({"operation":operation, "input":input_report,
                            "writer_report":report, "mutation":mutation},
                           "dataset_operation_report.schema.json")
