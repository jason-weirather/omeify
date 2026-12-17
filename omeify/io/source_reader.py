from __future__ import annotations

from pathlib import Path

from .base import Image
from .formats import InputFormat, InputSelection
from .image_metadata import integer
from .ome_tiff_reader import OMETiffLabelReader, OMETiffReader
from .plain_tiff import PlainTiffReader
from .read_cache import DEFAULT_CACHE_BYTES
from .resolution import resolve_input_format
from .spec import ImageType
from .vendor_tiff_readers import (
    AperioSVSReader,
    IndicaMIFTiffReader,
    LeicaSCNHEReader,
    NDPIReader,
    NDPISReader,
    QPTiffReader,
)

_PLANE_READERS = {
    "tiff": PlainTiffReader,
    "svs": AperioSVSReader,
    "scn": LeicaSCNHEReader,
    "indica": IndicaMIFTiffReader,
}


def open_image(
    path: str | Path,
    *,
    input_format: InputSelection = "auto",
    series: int = 0,
    z: int | None = None,
    t: int | None = None,
    group: str = "",
    image_type: str | None = None,
    require_image_type: ImageType | None = None,
    channel_name_field: str | None = None,
    intrinsic_only: bool = False,
    storage_options: dict | None = None,
    cache_bytes: int = DEFAULT_CACHE_BYTES,
) -> Image:
    """Resolve a source and construct an unopened 2D image for use in a context.

    Supply input_format to select a decoder or let metadata decide. On opening,
    require_image_type checks the resolved interpretation before any pixels
    are read. Use open_dataset for Z/T navigation.
    """
    series = integer(series, "series")
    resolved = resolve_input_format(path, input_format=input_format)
    reader = source_reader(
        path, input_format=resolved, series=series, z=z, t=t, group=group,
        image_type=image_type, channel_name_field=channel_name_field,
        intrinsic_only=intrinsic_only, storage_options=storage_options, cache_bytes=cache_bytes,
    )
    if resolved == "tiff" and input_format == "auto":
        reader._file_source._auto_detected = True
    reader._required_image_type = require_image_type
    return reader


def source_reader(
    input_path: str | Path,
    *,
    input_format: InputFormat,
    series: int = 0,
    channel_name_field: str | None = None,
    group: str = "", z: int | None = None, t: int | None = None,
    image_type: str | None = None, intrinsic_only: bool = False,
    storage_options: dict | None = None,
    cache_bytes: int = DEFAULT_CACHE_BYTES,
):
    """Construct a reader for the resolved family without opening it.

    The caller supplies ``input_format``. Reader selection never guesses from a
    filename extension.
    """

    if channel_name_field is not None and input_format != "qptiff":
        raise ValueError("channel_name_field is only valid for qptiff input")
    if input_format == "ome_zarr":
        from .ome_zarr import OMEZarrReader
        return OMEZarrReader(input_path, series=series, group=group, z=z, t=t,
                             image_type=image_type, intrinsic_only=intrinsic_only,
                             storage_options=storage_options, cache_bytes=cache_bytes)
    if group or intrinsic_only or storage_options is not None:
        raise ValueError("group, intrinsic_only and remote options require OME-Zarr input")
    if input_format in {"ndpi", "ndpis"}:
        if t is not None:
            raise ValueError("NDPI supports focus selection (z), not time (t)")
    elif (z is not None or t is not None) and input_format not in {"ome_tiff", "czi"}:
        raise ValueError("Z/T selection requires OME-TIFF, OME-Zarr or CZI input")
    if "://" in str(input_path):
        raise ValueError("Remote input currently requires input_format='ome_zarr'")
    if image_type not in {None, "label"} or (image_type == "label" and input_format != "ome_tiff"):
        raise ValueError("For file input only OME-TIFF image_type='label' is an explicit override")
    if input_format in {"ndpi", "ndpis"}:
        reader = NDPIReader if input_format == "ndpi" else NDPISReader
        return reader(input_path, series=series, z=z, cache_bytes=cache_bytes)
    if input_format == "czi":
        from .czi import CZIReader
        return CZIReader(input_path, series=series, z=z, t=t, cache_bytes=cache_bytes)
    if input_format == "isyntax":
        from .isyntax import IsyntaxReader
        return IsyntaxReader(input_path, series=series, cache_bytes=cache_bytes)
    if input_format == "qptiff":
        return QPTiffReader(
            input_path,
            series=series,
            channel_name_field=channel_name_field,
            cache_bytes=cache_bytes,
        )
    if input_format == "ome_tiff":
        return (OMETiffLabelReader if image_type == "label" else OMETiffReader)(
            input_path, series=series, z=z, t=t, cache_bytes=cache_bytes)
    if input_format in _PLANE_READERS:
        return _PLANE_READERS[input_format](input_path, series=series, cache_bytes=cache_bytes)
    raise ValueError(f"Unsupported input_format {input_format!r}")
