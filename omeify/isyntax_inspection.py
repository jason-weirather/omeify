"""Metadata-only inspection of Philips iSyntax DataObject headers."""
from __future__ import annotations

import html
import json
from pathlib import Path

from .inspection import (
    _format_physical_size,
    _format_shape,
    _human_bytes,
    _pixel_size_summary,
    _render_tree,
    _series_tree,
    _TreeNode,
    _truncate_text,
)
from .io.image_metadata import integer
from .io.isyntax_header import IsyntaxHeader, ScannedImage, read_header
from .reports import complete_report, report_containers, report_validator

_SCHEMA = "isyntax_inspection.schema.json"


def _series(header: IsyntaxHeader, detail: int) -> list[dict]:
    """Describe the WSI raster exposed by the reader, separate from its storage."""
    if not header.levels:
        return []
    levels = [{
        "index": level.index,
        "axes": level.axes,
        "shape": level.shape,
        "dtype": "uint8",
        "physical_size": _pixel_size_summary(level.pixel_size) if level.pixel_size else None,
        "downsample_yx": level.downsample_yx,
        "offset_yx": level.offset_yx,
    } for level in header.levels]
    base = levels[0]
    return [{
        "index": 0,
        "axes": base["axes"],
        "shape": base["shape"],
        "dtype": base["dtype"],
        "channel_names": ["RGB"],
        "physical_size": base["physical_size"],
        "level_count": len(levels),
        "is_pyramidal": len(levels) > 1,
        "levels": levels if detail >= 1 else [],
    }]


def _scanned_image(index: int, image: ScannedImage, detail: int) -> dict:
    result = {
        "index": index,
        "kind": image.kind,
        "icc_bytes": image.icc_bytes,
        "data_chars": image.data_chars,
    }
    if detail >= 2:
        result.update(
            dimensions=image.dimensions,
            ranges=image.ranges,
            compression_methods=image.compression_methods,
            block_count=image.block_count,
            block_shape_yx=image.block_shape_yx,
            table_kind=image.table_kind,
            table_chars=image.table_chars,
        )
    if detail >= 3:
        result["attributes"] = image.attributes
    return result


class IsyntaxInspector:
    """Inspect a local slide without initializing the native decoder.

    Detail 0 summarizes the WSI and inventories scanned images. Detail 1 adds
    level geometry and calibration, 2 adds native dimensions, ranges and block
    storage, and 3 adds selected scalar attributes. Embedded payloads and raw
    XML are excluded at every detail.
    """

    def __init__(self, path, *, detail=1, max_text_length=240):
        if "://" in str(path):
            raise ValueError("iSyntax inspection requires a local file")
        self.path = Path(path)
        self.detail = integer(detail, "detail")
        if self.detail > 3:
            raise ValueError("detail must be between 0 and 3")
        self.max_text_length = (
            None if max_text_length is None else
            integer(max_text_length, "max_text_length", minimum=1)
        )
        self._report = None

    @classmethod
    def from_source(cls, source):
        """Detach the report from a session using its already parsed header."""
        source._ensure_open()
        result = cls(source.path)
        result._report = result._describe(source.header)
        return result

    def _describe(self, header: IsyntaxHeader) -> dict:
        return complete_report(report_containers({
            "path": str(self.path),
            "format": "iSyntax",
            "format_version": header.version,
            "size_bytes": header.size_bytes,
            "xml_bytes": header.xml_bytes,
            "data_offset": header.data_offset,
            "detail": self.detail,
            "series": _series(header, self.detail),
            "scanned_images": [
                _scanned_image(i, image, self.detail) for i, image in enumerate(header.images)
            ],
            "metadata": header.metadata if self.detail >= 3 else {},
            "diagnostics": header.diagnostics,
            "raster_pixels_examined": False,
        }), _SCHEMA)

    @property
    def report(self) -> dict:
        if self._report is None:
            self._report = self._describe(read_header(self.path))
        return self._report

    def validation_errors(self):
        return tuple(f"{e.json_path}: {e.validator}" for e in
                     report_validator(_SCHEMA).iter_errors(self.report))

    def to_json(self, *, indent=2):
        return json.dumps(self.report, indent=indent, ensure_ascii=False, allow_nan=False)

    def _attributes(self, node: _TreeNode, attributes: dict) -> None:
        for key, value in attributes.items():
            preview, _ = _truncate_text(value, self.max_text_length)
            node.children.append(_TreeNode(f"{key}: {preview}"))

    def _image_tree(self, image: dict) -> _TreeNode:
        node = _TreeNode(f"Scanned image {image['index']}: {image['kind']}")
        if image["icc_bytes"]:
            node.children.append(_TreeNode(f"ICC profile: {image['icc_bytes']} bytes"))
        if image["data_chars"]:
            node.children.append(_TreeNode(f"Embedded data: {image['data_chars']} characters"))
        if self.detail >= 2:
            for index, dimension in enumerate(image["dimensions"]):
                parts = ", ".join(f"{k}={v}" for k, v in dimension.items())
                preview, _ = _truncate_text(parts, self.max_text_length)
                node.children.append(_TreeNode(f"Dimension {index}: {preview}"))
            for index, values in enumerate(image["ranges"]):
                node.children.append(_TreeNode(f"Range {index} (start, step, end): {values}"))
            if image["compression_methods"]:
                methods = ", ".join(image["compression_methods"])
                node.children.append(_TreeNode(f"Compression: {methods}"))
            if image["block_count"] is not None:
                node.children.append(_TreeNode(f"Blocks: {image['block_count']}"))
            if image["block_shape_yx"]:
                node.children.append(_TreeNode(f"Block shape (Y,X): {image['block_shape_yx']}"))
            if image["table_kind"]:
                node.children.append(_TreeNode(
                    f"{image['table_kind'].capitalize()} table: {image['table_chars']} characters"
                ))
        self._attributes(node, image.get("attributes", {}))
        return node

    def render_text(self, *, show_miti=False):
        if show_miti:
            raise ValueError("--show-miti requires an OME-TIFF header")
        report = self.report
        root = _TreeNode(self.path.name)
        version = report["format_version"] or "(unknown version)"
        root.children.append(_TreeNode(
            f"Philips iSyntax {version}, {_human_bytes(report['size_bytes'])}, "
            f"XML header {report['xml_bytes']} bytes, data offset {report['data_offset']}"
        ))
        for series in report["series"]:
            node = _series_tree(series, label=" (WSI)", max_text_length=self.max_text_length)
            root.children.append(node)
            if not series["physical_size"]:
                node.children.append(_TreeNode("XY calibration unavailable"))
            for level in series["levels"]:
                # iSyntax downsamples both axes by the same power of two.
                factor = level["downsample_yx"][0]
                label = (
                    f"Level {level['index']}: {_format_shape(level['shape'])}, "
                    f"{factor:g}× downsample"
                )
                size = _format_physical_size(level["physical_size"])
                if size:
                    label += f", {size}"
                if level["offset_yx"] != [0, 0]:
                    label += f", edge offset (Y,X) {level['offset_yx']} native px"
                node.children.append(_TreeNode(label))
        root.children.extend(self._image_tree(image) for image in report["scanned_images"])
        self._attributes(root, report["metadata"])
        root.children.extend(_TreeNode("Diagnostic: " + d) for d in report["diagnostics"])
        root.children.append(_TreeNode(
            "Metadata only. Pixel integrity and decoder compatibility are unverified."
        ))
        return _render_tree(root)

    def __str__(self):
        return self.render_text()

    def render_html(self):
        return "<pre>" + html.escape(self.render_text()) + "</pre>"

    def _repr_html_(self):
        return self.render_html()
