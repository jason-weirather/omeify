from __future__ import annotations

from pathlib import Path
from typing import Literal, get_args

from .base import Image
from .image_metadata import integer
from .ome_tiff_reader import OMETiffLabelReader, OMETiffReader
from .plain_tiff import PlainTiffReader
from .read_cache import DEFAULT_CACHE_BYTES
from .resolution import resolve_input_type
from .tiff_rgb_reader import TiffRGBReader
from .vendor_tiff_readers import (
    AkoyaFusionQPTiffReader,
    AkoyaHEQPTiffReader,
    AkoyaMIFQPTiffReader,
    AperioSVSReader,
    IndicaMIFTiffReader,
    LeicaSCNHEReader,
    NDPIReader,
    NDPISReader,
)

MutationInputType = Literal[
    "qptiff_mif", "qptiff_fusion", "ome_tiff", "ome_zarr", "czi", "indica_mif", "tiff",
]
PlanarInputType = Literal[MutationInputType, "ndpi", "ndpis"]
InputType = Literal[PlanarInputType, "qptiff_he", "svs", "scn_he", "tiff_rgb", "isyntax"]

# Requests can express detection policies. Reports contain only resolved profiles.
InputSelection = Literal["auto", "qptiff", InputType]
MutationSelection = Literal["auto", "qptiff", MutationInputType]
PlanarSelection = Literal["auto", "qptiff", PlanarInputType]

INPUT_TYPES: tuple[str, ...] = get_args(InputType)
INPUT_SELECTIONS: tuple[str, ...] = get_args(InputSelection)
MUTATION_SELECTIONS: tuple[str, ...] = get_args(MutationSelection)
PLANAR_SELECTIONS: tuple[str, ...] = get_args(PlanarSelection)
MUTATION_INPUT_TYPES: tuple[str, ...] = get_args(MutationInputType)
PLANAR_INPUT_TYPES: tuple[str, ...] = get_args(PlanarInputType)


_PLANE_READERS = {
    "tiff": PlainTiffReader,
    "tiff_rgb": TiffRGBReader,
    "svs": AperioSVSReader,
    "scn_he": LeicaSCNHEReader,
    "indica_mif": IndicaMIFTiffReader,
    "qptiff_he": AkoyaHEQPTiffReader,
    "qptiff_mif": AkoyaMIFQPTiffReader,
}


def open_image(
    path: str | Path,
    *,
    input_type: InputSelection = "auto",
    series: int = 0,
    z: int | None = None,
    t: int | None = None,
    group: str = "",
    image_type: str | None = None,
    channel_name_field: str | None = None,
    intrinsic_only: bool = False,
    storage_options: dict | None = None,
    cache_bytes: int = DEFAULT_CACHE_BYTES,
) -> Image:
    """Resolve a source and construct an unopened 2D image for use in a context.

    Automatic selection probes metadata. Supply a concrete profile to skip the
    probe. Use open_dataset for navigation across Z/T. The opened image reports
    its logical image_type and axes independently of its reader class.
    """
    series = integer(series, "series")
    profile = resolve_input_type(path, input_type=input_type, series=series)
    return source_reader(
        path, input_type=profile, series=series, z=z, t=t, group=group,
        image_type=image_type, channel_name_field=channel_name_field,
        intrinsic_only=intrinsic_only, storage_options=storage_options, cache_bytes=cache_bytes,
    )


def source_reader(
    input_path: str | Path,
    *,
    input_type: InputType,
    series: int = 0,
    channel_name_field: str | None = None,
    group: str = "", z: int | None = None, t: int | None = None,
    image_type: str | None = None, intrinsic_only: bool = False,
    storage_options: dict | None = None,
    cache_bytes: int = DEFAULT_CACHE_BYTES,
):
    """Construct the explicitly selected source-format reader.

    The caller supplies ``input_type``. Reader selection never guesses from a
    filename extension.
    """

    if channel_name_field is not None and input_type != "qptiff_fusion":
        raise ValueError("channel_name_field is only valid for qptiff_fusion input")
    if input_type == "ome_zarr":
        from .ome_zarr import OMEZarrReader
        return OMEZarrReader(input_path, series=series, group=group, z=z, t=t,
                             image_type=image_type, intrinsic_only=intrinsic_only,
                             storage_options=storage_options, cache_bytes=cache_bytes)
    if group or intrinsic_only or storage_options is not None:
        raise ValueError("group, intrinsic_only and remote options require OME-Zarr input")
    if input_type in {"ndpi", "ndpis"}:
        if t is not None:
            raise ValueError("NDPI supports focus selection (z), not time (t)")
    elif (z is not None or t is not None) and input_type not in {"ome_tiff", "czi"}:
        raise ValueError("Z/T selection requires OME-TIFF, OME-Zarr or CZI input")
    if "://" in str(input_path):
        raise ValueError("Remote input currently requires input_type='ome_zarr'")
    if image_type not in {None, "label"} or (image_type == "label" and input_type != "ome_tiff"):
        raise ValueError("For file input only OME-TIFF image_type='label' is an explicit override")
    if input_type in {"ndpi", "ndpis"}:
        reader = NDPIReader if input_type == "ndpi" else NDPISReader
        return reader(input_path, series=series, z=z, cache_bytes=cache_bytes)
    if input_type == "czi":
        from .czi import CZIReader
        return CZIReader(input_path, series=series, z=z, t=t, cache_bytes=cache_bytes)
    if input_type == "isyntax":
        from .isyntax import IsyntaxReader
        return IsyntaxReader(input_path, series=series, cache_bytes=cache_bytes)
    if input_type == "qptiff_fusion":
        return AkoyaFusionQPTiffReader(
            input_path,
            series=series,
            channel_name_field=channel_name_field or "auto",  # type: ignore[arg-type]
            cache_bytes=cache_bytes,
        )
    if input_type == "ome_tiff":
        return (OMETiffLabelReader if image_type == "label" else OMETiffReader)(
            input_path, series=series, z=z, t=t, cache_bytes=cache_bytes)
    if input_type in _PLANE_READERS:
        return _PLANE_READERS[input_type](input_path, series=series, cache_bytes=cache_bytes)
    raise ValueError(f"Unsupported input_type {input_type!r}")
