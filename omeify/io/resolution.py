"""Resolve a source profile using container metadata, before opening any pixels."""
from __future__ import annotations

import re
from pathlib import Path

import tifffile

from .formats import INPUT_FORMATS, InputFormat, InputSelection
from .isyntax_header import has_isyntax_signature
from .ndpis import read_ndpis
from .tiff import open_tiff

# Recognize the vocabulary even if the rest of the description is malformed.
# The selected reader owns full XML validation, including vendor-specific units.
_XML_ROOT = re.compile(
    r"^\s*(?:<\?[^>]+\?>\s*|<!--.*?-->\s*)*+<(?:[\w.-]+:)?([\w.-]+)(?=[\s/>])",
    re.DOTALL,
)


def _tiff_format(tiff: tifffile.TiffFile) -> InputFormat:
    if not tiff.pages:
        raise ValueError("TIFF has no readable image directories")
    first = tiff.pages.first
    match = _XML_ROOT.match(first.description or "")
    root = match[1] if match else None
    signatures: dict[InputFormat, bool] = {
        "ndpi": first.is_ndpi,
        "svs": first.is_svs,
        "ome_tiff": first.is_ome or root == "OME",
        "scn": first.is_scn or root == "scn",
        "indica": root == "indica",
        "qptiff": first.is_qpi or root == "PerkinElmer-QPI-ImageDescription",
    }
    profiles = [name for name, matched in signatures.items() if matched]
    if len(profiles) > 1:
        raise ValueError(f"Conflicting TIFF profiles {profiles}. Supply an explicit input_format.")
    if not profiles:
        return "tiff"
    if profiles[0] == "qptiff" and not first.is_qpi:
        raise ValueError("QPTIFF description lacks the PerkinElmer-QPI software signature")
    return profiles[0]


def container_type(path: str | Path) -> InputFormat:
    """Dispatch structural inspection even if logical series validation would fail."""
    if "://" in str(path):
        return "ome_zarr"
    path = Path(path)
    if path.is_dir():
        if any((path / name).is_file() for name in ("zarr.json", ".zgroup")):
            return "ome_zarr"
        raise ValueError("Expected an image file or an OME-Zarr store root")
    if not path.is_file():
        raise FileNotFoundError(f"Expected a regular image file: {path}")
    with path.open("rb") as handle:
        header = handle.read(4096)
    if header.startswith((b"II", b"MM")):
        return "tiff"
    if header.startswith(b"ZISRAWFILE"):
        return "czi"
    if has_isyntax_signature(header):
        return "isyntax"
    # A manifest can be headerless, BOM-encoded or preceded by comments.
    try:
        read_ndpis(path)
    except ValueError as exc:
        raise ValueError(f"Unrecognized image source or invalid NDPIS manifest. {exc}") from exc
    return "ndpis"


def resolve_input_format(
    path: str | Path, *, input_format: InputSelection = "auto",
) -> InputFormat:
    """Identify the format family. The reader resolves the selected series separately."""
    if input_format != "auto":
        if input_format not in INPUT_FORMATS:
            raise ValueError(f"Unsupported input_format {input_format!r}")
        return input_format
    container = container_type(path)
    if container == "tiff":
        with open_tiff(path) as tiff:
            return _tiff_format(tiff)
    return container
