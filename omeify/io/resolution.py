"""Resolve a source profile using container metadata, before opening any pixels."""
from __future__ import annotations

import re
from pathlib import Path

import tifffile

from .akoya_qptiff import parse_akoya_qpi_channel_metadata
from .image_metadata import integer
from .isyntax_header import has_isyntax_signature
from .ndpis import read_ndpis
from .tiff import open_tiff, validate_rgb_page

# Recognize the vocabulary even if the rest of the description is malformed.
# The selected reader owns full XML validation, including vendor-specific units.
_XML_ROOT = re.compile(
    r"^\s*(?:<\?[^>]+\?>\s*|<!--.*?-->\s*)*+<(?:[\w.-]+:)?([\w.-]+)(?=[\s/>])",
    re.DOTALL,
)


def _qptiff_profile(tiff: tifffile.TiffFile, series: int) -> str:
    """Choose a QPI decoding and naming policy for the requested series."""
    if series >= len(tiff.series):
        raise IndexError(f"Series {series} does not exist in QPTIFF ({len(tiff.series)} series)")
    pages = [item.aspage() for item in tiff.series[series].pages]
    if len(pages) == 1 and pages[0].samplesperpixel == 3:
        validate_rgb_page(pages[0], context="QPTIFF")
        return "qptiff_he"
    if not pages or any(
        page.samplesperpixel != 1 or page.photometric != tifffile.PHOTOMETRIC.MINISBLACK
        for page in pages
    ):
        raise ValueError("QPTIFF requires one RGB page or separate MINISBLACK channel pages")
    # A direct Biomarker on *any* channel warrants the Fusion naming policy.
    # This identifies how to interpret the fields, not a specific scanner model.
    for index, page in enumerate(pages):
        metadata = parse_akoya_qpi_channel_metadata(page.description, channel_index=index)
        if metadata.biomarker is not None:
            return "qptiff_fusion"
    return "qptiff_mif"


def _tiff_profile(tiff: tifffile.TiffFile, series: int) -> str:
    if not tiff.pages:
        raise ValueError("TIFF has no readable image directories")
    first = tiff.pages.first
    match = _XML_ROOT.match(first.description or "")
    root = match[1] if match else None
    signatures = {
        "ndpi": first.is_ndpi,
        "svs": first.is_svs,
        "ome_tiff": first.is_ome or root == "OME",
        "scn_he": first.is_scn or root == "scn",
        "indica_mif": root == "indica",
        "qptiff": first.is_qpi or root == "PerkinElmer-QPI-ImageDescription",
    }
    profiles = [name for name, matched in signatures.items() if matched]
    if len(profiles) > 1:
        raise ValueError(f"Conflicting TIFF profiles {profiles}. Supply an explicit input_type.")
    if not profiles:
        return "tiff"
    if profiles[0] == "qptiff":
        if not first.is_qpi:
            raise ValueError("QPTIFF description lacks the PerkinElmer-QPI software signature")
        return _qptiff_profile(tiff, series)
    return profiles[0]


def container_type(path: str | Path) -> str:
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


def resolve_input_type(path: str | Path, *, input_type: str = "auto", series: int = 0) -> str:
    """Resolve a request into the concrete profile used for reading and provenance."""
    if input_type not in {"auto", "qptiff"}:
        return input_type
    series = integer(series, "series")
    profile = container_type(path)
    if profile == "tiff":
        with open_tiff(path) as tiff:
            profile = _tiff_profile(tiff, series)
    if input_type == "qptiff" and not profile.startswith("qptiff_"):
        raise ValueError(f"Expected QPTIFF but found {profile}")
    return profile
