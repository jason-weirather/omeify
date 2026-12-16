"""Shared source-format vocabulary and checks on resolved pixel semantics."""
from __future__ import annotations

from typing import Literal, get_args

from .spec import ImageType

# These restrictions describe which formats can supply a given workflow.
# The selected series must still have compatible pixels.
MutationInputFormat = Literal["tiff", "ome_tiff", "ome_zarr", "qptiff", "indica", "czi"]
PlanarInputFormat = Literal[MutationInputFormat, "ndpi", "ndpis"]
InputFormat = Literal[PlanarInputFormat, "scn", "svs", "isyntax"]
InputSelection = Literal["auto", InputFormat]
MutationSelection = Literal["auto", MutationInputFormat]
PlanarSelection = Literal["auto", PlanarInputFormat]

INPUT_FORMATS: tuple[str, ...] = get_args(InputFormat)
INPUT_SELECTIONS: tuple[str, ...] = get_args(InputSelection)
MUTATION_SELECTIONS: tuple[str, ...] = get_args(MutationSelection)
PLANAR_SELECTIONS: tuple[str, ...] = get_args(PlanarSelection)
MUTATION_INPUT_FORMATS: tuple[str, ...] = get_args(MutationInputFormat)
PLANAR_INPUT_FORMATS: tuple[str, ...] = get_args(PlanarInputFormat)


def check_image_type(
    actual: ImageType, required: ImageType | None, *, series: int | None = None,
) -> None:
    """Check a resolved observation without changing its interpretation."""
    if required is None:
        return
    if required not in get_args(ImageType):
        raise ValueError("require_image_type must be 'rgb', 'multichannel' or 'label'")
    if actual != required:
        where = "" if series is None else f" for series {series}"
        raise ValueError(f"Required image type {required!r}, resolved {actual!r}{where}")
