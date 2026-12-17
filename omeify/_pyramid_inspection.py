"""Read-only adaptation of the reader's pyramid assessment for TIFF inspection."""

from __future__ import annotations

from typing import Any

import tifffile


class TiffPyramidInspector:
    """Borrow one TIFF and its OME summary for the lifetime of one report."""

    def __init__(self, tiff: tifffile.TiffFile, summary: dict[str, Any] | None) -> None:
        self.recovered_channel_series = 0
        self._tiff = tiff
        self._index = None
        self._error = None
        if tiff.is_ome:
            from omeify.io._tiff_sources.ome_index import OMEPlaneIndex

            try:
                self._index = OMEPlaneIndex(tiff, summary=summary)
            except Exception as exc:
                # A file-level mapping error affects every series. Keep the raw inventory.
                self._error = exc.with_traceback(None)

    def assess(self, *, series_index: int, stored_level_count: int) -> dict[str, Any]:
        """Assess one series independently without opening the file again or reading pixels."""
        if not self._tiff.is_ome:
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

        if self._error is not None:
            return failed_assessment(stored_level_count, self._error)

        # The TIFF sources import TiffInspector; keep this import local to avoid a cycle.
        from omeify.io._tiff_sources.ome import OMESource

        source = OMESource(self._tiff.filename, series=series_index, _allow_default_selection=True)
        source._tiff = self._tiff
        source._diagnostic = True
        try:
            source._load_file(self._tiff, plane_index=self._index)
            source._describe()
            if source._plane_map.discard_channel_metadata:
                self.recovered_channel_series += 1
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
