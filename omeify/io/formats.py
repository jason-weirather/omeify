"""Shared source-format vocabulary and checks on resolved pixel semantics."""
from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True, slots=True)
class SourceSelection:
    """Location of a 2D observation in a source, independent of its open session.

    The source file, credentials, image interpretation and working-grid changes
    are separate. A nonzero native_level refers to a stored dataset plane.
    """

    input_format: InputFormat
    series: int
    group: str
    z: int | None
    t: int | None
    native_level: int

    @classmethod
    def _from_source(cls, source, plane) -> SourceSelection | None:
        # Dataset subsets can have relative Z/T numbering and a channel map.
        # Never present those as selectors against the original file.
        family = getattr(source, "_input_format", None)
        index = getattr(source, "series_index", None)
        if family is None or index is None:
            return None
        return cls(
            input_format=family, series=index, group=getattr(source, "group_path", ""),
            z=None if plane is None else plane.z, t=None if plane is None else plane.t,
            native_level=0 if plane is None else plane.native_level,
        )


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
