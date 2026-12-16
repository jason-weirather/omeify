"""Read-only adaptation of the reader's pyramid assessment for TIFF inspection."""

from __future__ import annotations

from typing import Any

import tifffile


def inspect_tiff_pyramid(
    tiff: tifffile.TiffFile, *, series_index: int, stored_level_count: int,
) -> dict[str, Any]:
    """Assess supported OME geometry without opening a second file or reading pixels.

    The inspector borrows the existing file. It must neither close that file nor
    enter the ordinary source's warning-emitting open path. Unsupported vendor
    layouts retain their raw storage description without a guessed reader profile.
    """
    if not tiff.is_ome:
        return {
            "status": "not_assessed", "stored_level_count": stored_level_count,
            "usable_level_count": None, "usable_level_indices": [],
            "rejected_level_indices": [], "action": "not_assessed",
            "issues": [{
                "code": "reader_profile_not_selected", "level": None,
                "message": "Reader usability was not assessed: this TIFF requires an "
                           "explicit supported source profile. Stored levels remain visible.",
            }],
        }

    # The TIFF sources import TiffInspector; keep this import local to avoid a cycle.
    from omeify.io._tiff_sources.ome import OMESource

    source = OMESource(tiff.filename, series=series_index, _allow_default_selection=True)
    source._tiff = tiff
    source._diagnostic = True
    try:
        source._load_file(tiff)
        source._describe()
        return source._pyramid_assessment.to_dict()
    except Exception as exc:
        # Inspection deliberately reports unsupported/malformed metadata rather
        # than converting a reader failure into a fabricated usable native level.
        return failed_assessment(stored_level_count, exc)


def failed_assessment(stored_level_count: int, exc: Exception) -> dict[str, Any]:
    """Retain the storage inventory even when no safe logical image can be built."""
    return {
        "status": "unsafe", "stored_level_count": stored_level_count,
        "usable_level_count": 0, "usable_level_indices": [],
        "rejected_level_indices": list(range(stored_level_count)), "action": "error",
        "issues": [{
            "code": "reader_metadata_error", "level": None,
            "message": f"Normal reading fails metadata validation: "
                       f"{type(exc).__name__}: {exc}",
        }],
    }
