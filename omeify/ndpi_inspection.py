"""Metadata-only Hamamatsu diagnostics for individual TIFFs and channel sets."""

from __future__ import annotations

import html
import json
from contextlib import ExitStack
from pathlib import Path

import tifffile

from ._pyramid_inspection import failed_assessment
from .inspection import (
    TiffInspector,
    _format_shape,
    _human_bytes,
    _pixel_size_summary,
    _pyramid_tree,
    _render_tree,
    _series_tree,
    _TreeNode,
)
from .io.image_metadata import integer
from .io.ndpis import read_ndpis
from .reports import complete_report, report_validator

_SCHEMA = "ndpis_inspection.schema.json"


def _describe(path, files, *, manifest):
    """Borrow open containers. Use the reader's metadata policy without overrides."""
    from .io._tiff_sources.ndpi import NDPISource

    source = NDPISource(path, manifest=manifest)
    source._diagnostic = True
    source._tiff = files[0]
    source.files = files
    source._load_file(files[0])
    metadata = source._describe()
    details = {
        "image_type": metadata.image_type,
        "axes": metadata.axes,
        "shape": list(metadata.shape),
        "magnifications": list(source.magnifications),
        "focus_nm": source.focus_nm,
        "channels": [
            {"name": name, "capture_mode": record.get("capture_mode"),
             "emission_nm": record.get("emission_nm"),
             "sample": record.get("sample")}
            for name, record in zip(metadata.channel_names, metadata.channel_metadata, strict=True)
        ],
    }
    return source, metadata, details


def annotate_ndpi(tiff, series, warnings):
    """Retain raw TIFF geometry even for fluorescence encoded as RGB samples."""
    from .io._tiff_sources.ndpi import focus_offsets

    fields = {}
    candidates = []
    try:
        focuses = list(focus_offsets(tiff))
        fields["focus_offsets_nm"] = focuses
        for item, raw in zip(series, tiff.series if series else (), strict=True):
            if raw.pages[0].aspage().tags.valueof(65421) <= 0:
                item["pyramid"]["issues"] = [{
                    "code": "ndpi_associated_image", "level": None,
                    "message": "NDPI associated images are excluded from slide reads.",
                }]
            elif len(focuses) > 1:
                item["pyramid"]["issues"] = [{
                    "code": "ndpi_focus_selection", "level": None,
                    "message": f"NDPI focus offsets (nm): {focuses}. "
                               "Use --z-index N (zero-based, ascending) when reading one plane.",
                }]
            else:
                candidates.append((item, raw))

        if not candidates:
            return fields
        source, metadata, details = _describe(tiff.filename, (tiff,), manifest=False)
    except (ValueError, TypeError, IndexError, KeyError, NotImplementedError, OSError) as exc:
        if series:
            main = candidates[0][0] if candidates else series[0]
            main["pyramid"] = failed_assessment(main["level_count"], exc)
        else:
            warnings.append(f"NDPI metadata: {type(exc).__name__}: {exc}")
        return fields

    # Match by physical IFD, never a mutable vendor label. Tifffile may group
    # a macro into a pyramid solely because its raster happens to align.
    offsets = [level.pages[0].offset for level in source.native_levels]
    for item, raw in candidates:
        if raw.pages[0].offset != offsets[0]:
            continue
        item["channel_names"] = list(metadata.channel_names)
        if metadata.pixel_size is not None:
            item["physical_size"] = _pixel_size_summary(metadata.pixel_size)
        item["ndpi"] = details
        if offsets == [level.pages[0].offset for level in raw.levels]:
            item["pyramid"] = source._pyramid_assessment.to_dict()
        else:
            item["pyramid"]["issues"] = [{
                "code": "ndpi_storage_grouping", "level": None,
                "message": "Stored TIFF levels differ from the NDPI magnification list. "
                           "The reader excludes macro and map images.",
            }]
        return fields
    warnings.append("NDPI storage grouping differs from the reader's IFD selection.")
    return fields


def ndpi_tree(details):
    """Show which logical signal, if any, was extracted from a stored RGB page."""
    node = _TreeNode(
        f"NDPI logical image: {details['image_type']}, {details['axes']} "
        f"({_format_shape(details['shape'])})"
    )
    magnifications = ", ".join(f"{mag:g}×" for mag in details["magnifications"])
    if magnifications:
        node.children.append(_TreeNode("Source magnification: " + magnifications))
    if details["focus_nm"] is not None:
        node.children.append(_TreeNode(f"Focus offset: {details['focus_nm']} nm"))
    for index, channel in enumerate(details["channels"]):
        fields = []
        if channel["capture_mode"] is not None:
            fields.append(f"capture mode {channel['capture_mode']}")
        if channel["emission_nm"]:
            fields.append(f"emission {channel['emission_nm']:g} nm")
        if channel["sample"]:
            fields.append(f"sample {channel['sample']}")
        if fields:
            node.children.append(_TreeNode(
                f"Channel {index} {channel['name']!r}: " + ", ".join(fields)
            ))
    return node


class NdpisInspector:
    """Describe a logical channel set and its explicit, ordered NDPI members."""

    def __init__(self, path, *, detail=1, max_text_length=240):
        if "://" in str(path):
            raise ValueError("NDPIS inspection requires a local file")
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
        """Detach diagnostic metadata without closing or reopening borrowed files."""
        source._ensure_open()
        result = cls(source.path)
        result._report = result._describe(source.files)
        return result

    def _describe(self, files):
        members = [
            TiffInspector.from_tiff(
                tiff, file_path=tiff.filehandle.path, detail=self.detail,
                max_text_length=self.max_text_length,
            ).report
            for tiff in files
        ]
        focuses = members[0]["file"].get("focus_offsets_nm")
        if any(member["file"].get("focus_offsets_nm") != focuses for member in members):
            focuses = None
        diagnostics = []
        series = []
        try:
            source, metadata, details = _describe(self.path, files, manifest=True)
        except (ValueError, TypeError, IndexError, KeyError, NotImplementedError, OSError) as exc:
            diagnostics.append(f"NDPI channel set: {type(exc).__name__}: {exc}")
        else:
            levels = []
            if self.detail >= 1:
                for index in range(len(source.native_levels)):
                    # Members may disagree on a rejected level. Preserve its
                    # index and raw member data without inventing a shared grid.
                    shape = (list(metadata.levels[index].shape)
                             if index < len(metadata.levels) else None)
                    levels.append({"index": index, "axes": metadata.axes, "shape": shape,
                                   "dtype": metadata.dtype.name})
            series.append({
                "index": 0,
                "axes": metadata.axes,
                "shape": list(metadata.shape),
                "dtype": metadata.dtype.name,
                "channel_names": list(metadata.channel_names),
                "physical_size": (_pixel_size_summary(metadata.pixel_size)
                                  if metadata.pixel_size is not None else None),
                "level_count": len(source.native_levels),
                "is_pyramidal": len(source.native_levels) > 1,
                "levels": levels,
                "pyramid": source._pyramid_assessment.to_dict(),
                "ndpi": details,
            })
        return complete_report({
            "path": str(self.path),
            "format": "NDPIS",
            "focus_offsets_nm": focuses,
            "detail": self.detail,
            "size_bytes": self.path.stat().st_size + sum(f.filehandle.size for f in files),
            "series": series,
            "members": members,
            "diagnostics": diagnostics,
            "raster_pixels_examined": False,
        }, _SCHEMA)

    @property
    def report(self):
        if self._report is None:
            with ExitStack() as stack:
                files = tuple(
                    stack.enter_context(tifffile.TiffFile(path, _multifile=False))
                    for path in read_ndpis(self.path)
                )
                self._report = self._describe(files)
        return self._report

    def to_dict(self):
        return self.report

    def validation_errors(self):
        return tuple(f"{e.json_path}: {e.validator}"
                     for e in report_validator(_SCHEMA).iter_errors(self.report))

    def to_json(self, *, indent=2):
        return json.dumps(self.report, indent=indent, ensure_ascii=False, allow_nan=False)

    def render_text(self, *, show_miti=False):
        if show_miti:
            raise ValueError("--show-miti requires an OME-TIFF header")
        report = self.report
        root = _TreeNode(self.path.name)
        root.children.append(_TreeNode(
            f"Hamamatsu NDPIS, {_human_bytes(report['size_bytes'])}, "
            f"{len(report['members'])} member(s)"
        ))
        for item in report["series"]:
            node = _series_tree(item, max_text_length=self.max_text_length)
            node.children.append(ndpi_tree(item["ndpi"]))
            node.children.append(_pyramid_tree(item["pyramid"]))
            for level in item["levels"]:
                if level["shape"] is None:
                    text = "excluded from normal reads, see member inventories"
                else:
                    text = f"{level['axes']} {level['dtype']} ({_format_shape(level['shape'])})"
                node.children.append(_TreeNode(f"Level {level['index']}: {text}"))
            root.children.append(node)
        root.children.extend(_TreeNode("Diagnostic: " + d) for d in report["diagnostics"])
        for index, member in enumerate(report["members"]):
            node = _TreeNode(f"Image{index}: {member['file']['name']}")
            if self.detail >= 2 or not report["series"]:
                node.children = TiffInspector._tree(member).children
            root.children.append(node)
        return _render_tree(root)

    def __str__(self):
        return self.render_text()

    def _repr_html_(self):
        return "<pre>" + html.escape(self.render_text()) + "</pre>"
