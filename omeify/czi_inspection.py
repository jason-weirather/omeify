"""Metadata-only CZI diagnostics; no raster decoding or scene conversion."""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

from czifile import CziFile

from .inspection import _format_shape, _human_bytes, _render_tree, _series_tree, _TreeNode
from .io.czi import _spatial_scales
from .io.image_metadata import integer
from .reports import complete_report, report_validator


def has_czi_signature(path) -> bool:
    """Recognize the container header for structural inspection, never a suffix."""
    with Path(path).open("rb") as handle:
        return handle.read(10) == b"ZISRAWFILE"


def _numbers(values):
    """Keep invalid source calibration diagnostic without emitting JSON NaN."""
    return {str(k): float(v) if math.isfinite(float(v)) else None
            for k, v in values.items()}


class CziInspector:
    """Describe stored scenes without implying that each is convertible.

    The report includes native coordinates and acquisition metadata, separate
    from the minimized metadata written to OME. Raw XML is exposed only at
    detail 3. Inspection does not decode pixels, attachments or image masks.
    """

    def __init__(self, path, *, detail=1, max_text_length=240):
        if "://" in str(path):
            raise ValueError("CZI inspection requires a local file")
        self.path = Path(path)
        self.detail = integer(detail, "detail")
        if self.detail > 3:
            raise ValueError("detail must be between 0 and 3")
        self.max_text_length = (None if max_text_length is None else
                                integer(max_text_length, "max_text_length", minimum=1))
        self._report = None

    @classmethod
    def from_source(cls, source):
        """Detach a report from the current session, without reopening the file."""
        source._ensure_open()
        result = cls(source.path)
        result._report = result._describe(source._czi)
        return result

    def _describe(self, czi):
        diagnostics = []
        attachment_names = [entry.name for entry in czi.attachment_directory]
        if czi.header.update_pending:
            diagnostics.append("CZI header marks an incomplete update.")
        if czi.header.file_part != 0:
            diagnostics.append("This is a part of a multi-file CZI acquisition.")
        try:
            spacing = _spatial_scales(czi.xml_element, warn=False)
        except (ValueError, TypeError, OverflowError) as exc:
            diagnostics.append(f"Spatial calibration: {exc}")
            spacing = {}
        series = []
        for index, coordinate in enumerate(sorted(czi.scenes)):
            scene = czi.scenes[coordinate]
            problems = []
            levels = []
            try:
                for level_index, level in enumerate(scene.levels):
                    levels.append({
                        "index": level_index,
                        "axes": level.axes,
                        "dtype": level.dtype.name,
                        "shape": [int(v) for v in level.shape],
                        "bbox_xywh": [int(v) for v in level.bbox],
                        "subblock_count": len(level.directory_entries),
                    })
            except (ValueError, TypeError, KeyError, IndexError, NotImplementedError) as exc:
                problems.append(f"Native pyramid: {type(exc).__name__}: {exc}")
            scales, units, names = {}, {}, []
            try:
                scales = _numbers(scene.coord_scales)
                units = {str(k): str(v) for k, v in scene.coord_units.items()}
                names = list(scene.channels)
            except (ValueError, TypeError, KeyError, IndexError, NotImplementedError) as exc:
                problems.append(f"Calibration/channels: {type(exc).__name__}: {exc}")
            entries = scene.directory_entries
            series.append({
                "index": index,
                "scene_coordinate": int(coordinate),
                "axes": scene.axes,
                "shape": [int(v) for v in scene.shape],
                "dtype": scene.dtype.name,
                "pixel_types": sorted({entry.pixel_type.name for entry in entries}),
                "compressions": sorted({entry.compression.name for entry in entries}),
                "bbox_xywh": [int(v) for v in scene.bbox],
                "channel_names": names,
                "physical_size": {
                    axis.lower(): {"value": spacing[axis], "unit": "µm"}
                    if axis in spacing and axis in scene.axes else None
                    for axis in "XYZ"
                },
                "level_count": len(levels),
                "is_pyramidal": len(levels) > 1,
                "coordinate_scales": scales,
                "coordinate_units": units,
                "subblock_count": len(entries),
                "levels": levels if self.detail >= 1 else [],
                "diagnostics": problems,
            })
        return complete_report({
            "path": str(self.path),
            "format": "CZI",
            "format_version": list(czi.header.version),
            "size_bytes": self.path.stat().st_size,
            "detail": self.detail,
            "series": series,
            "attachment_names": attachment_names,
            "metadata_xml": czi.metadata() if self.detail >= 3 else None,
            "diagnostics": diagnostics,
            "raster_pixels_examined": False,
        }, "czi_inspection.schema.json")

    @property
    def report(self):
        if self._report is None:
            with CziFile(self.path, squeeze=False) as czi:
                self._report = self._describe(czi)
        return self._report

    def validation_errors(self):
        return tuple(f"{e.json_path}: {e.validator}" for e in
                     report_validator("czi_inspection.schema.json").iter_errors(self.report))

    def to_json(self, *, indent=2):
        return json.dumps(self.report, indent=indent, ensure_ascii=False, allow_nan=False)

    def render_text(self, *, show_miti=False):
        if show_miti:
            raise ValueError("--show-miti describes an OME-TIFF header; CZI stores vendor XML")
        report = self.report
        version = ".".join(str(v) for v in report["format_version"])
        root = _TreeNode(self.path.name)
        root.children.append(_TreeNode(
            f"CZI {version}, {_human_bytes(report['size_bytes'])}, {len(report['series'])} scene(s)"
        ))
        for scene in report["series"]:
            node = _series_tree(
                scene, label=f" (CZI scene {scene['scene_coordinate']})",
                max_text_length=self.max_text_length,
            )
            root.children.append(node)
            if not all(scene["physical_size"][axis] for axis in ("x", "y")):
                node.children.append(_TreeNode(
                    "XY calibration: unavailable or incomplete; "
                    "export requires a physical pixel-size override."
                ))
            if self.detail >= 1:
                if scene["physical_size"]["z"]:
                    z = scene["physical_size"]["z"]["value"]
                    node.children.append(_TreeNode(f"Z spacing: {z:g} µm"))
                node.children.append(_TreeNode(
                    f"Source bounding box (X,Y,width,height): {scene['bbox_xywh']}"
                ))
                for level in scene["levels"]:
                    node.children.append(_TreeNode(
                        f"Level {level['index']}: {level['axes']} {level['dtype']} "
                        f"({_format_shape(level['shape'])}), {level['subblock_count']} subblocks"
                    ))
            if self.detail >= 2:
                node.children.append(_TreeNode("Pixel types: " + ", ".join(scene["pixel_types"])))
                node.children.append(_TreeNode("Compression: " + ", ".join(scene["compressions"])))
                units = scene["coordinate_units"]
                parts = [
                    f"{axis}={value:g} {units.get(axis, '')}" if value is not None
                    else f"{axis}=invalid"
                    for axis, value in scene["coordinate_scales"].items()
                ]
                if parts:
                    node.children.append(_TreeNode("Native spacing: " + ", ".join(parts)))
            node.children.extend(_TreeNode("Diagnostic: " + d) for d in scene["diagnostics"])
        if report["metadata_xml"] is not None:
            root.children.append(_TreeNode("Raw XML: " + self._preview(report["metadata_xml"])))
        if self.detail >= 2 and report["attachment_names"]:
            root.children.append(_TreeNode(
                "Attachments (payloads not read): "
                + self._preview(", ".join(report["attachment_names"]))
            ))
        root.children.extend(_TreeNode("Diagnostic: " + d) for d in report["diagnostics"])
        root.children.append(_TreeNode(
            "Metadata only. Native coordinates do not establish microscope stage positions. "
            "Conversion support and pixel integrity are not certified by inspection."
        ))
        return _render_tree(root)

    def _preview(self, text):
        if self.max_text_length is not None and len(text) > self.max_text_length:
            return text[:self.max_text_length] + "…"
        return text

    def __str__(self):
        return self.render_text()

    def _repr_html_(self):
        return "<pre>" + html.escape(self.render_text()) + "</pre>"
