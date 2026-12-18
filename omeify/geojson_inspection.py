"""Pixel-coordinate annotation inventory and metadata-only crop checks."""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from .cropping import check_geojson_context, crop_canvas, crop_rectangle, load_crop_document
from .inspection import _human_bytes, _render_tree, _TreeNode, _truncate_text
from .io.formats import InputSelection
from .io.image_metadata import integer
from .io.source_reader import open_image
from .io.spec import ImageType
from .regions import MAX_GEOJSON_CHARS, _geometry_polygons, _number, parse_region, region_items
from .reports import complete_report, report_validator
from .terminal import escape_terminal

_SCHEMA = "geojson_inspection.schema.json"
_GEOMETRIES = (
    "Polygon", "MultiPolygon", "GeometryCollection",
    "Point", "MultiPoint", "LineString", "MultiLineString",
)


def looks_like_geojson(path: Path) -> bool:
    """Sniff local JSON without mistaking a [NanoZoomer ...] manifest for an array."""
    if not path.is_file():
        return False
    with path.open("rb") as handle:
        budget = MAX_GEOJSON_CHARS
        array = False
        while budget > 0:
            raw = handle.read(4096)
            if not raw:
                return False
            data = raw.removeprefix(b"\xef\xbb\xbf") if budget == MAX_GEOJSON_CHARS else raw
            budget -= len(raw)
            data = data.lstrip()
            if not array and data.startswith(b"["):
                array = True
                data = data[1:].lstrip()
            if data:
                return data.startswith(b"{") or (array and data.startswith(b"]"))
    return False


def _union(boxes):
    boxes = [b for b in boxes if b is not None]
    if not boxes:
        return None
    return [op(b[i] for b in boxes) for i, op in enumerate((min, min, max, max))]


def _polygon_counts(polygons):
    return (sum(len(ring) - 1 for polygon in polygons for ring in polygon),
            sum(len(polygon) - 1 for polygon in polygons))


def _other_geometry(geometry, depth=0):
    """Inventory non-crop geometries, including mixed collections, without casting to ROIs."""
    if not isinstance(geometry, dict) or depth > 16:
        raise ValueError("Missing or nested geometry")
    kind = geometry.get("type")
    if kind == "GeometryCollection":
        children = [_other_geometry(g, depth + 1) for g in geometry["geometries"]]
        return (_union(b for b, _, _ in children),
                sum(v for _, v, _ in children), sum(h for _, _, h in children))
    coordinates = geometry["coordinates"]
    holes = 0
    if kind in ("Polygon", "MultiPolygon"):
        polygons = _geometry_polygons(geometry)
        vertices, holes = _polygon_counts(polygons)
        points = [p for polygon in polygons for ring in polygon for p in ring]
    else:
        if kind == "Point":
            coordinates = [coordinates]
        elif kind == "MultiLineString":
            coordinates = [p for line in coordinates for p in line]
        elif kind not in ("LineString", "MultiPoint"):
            raise ValueError("Unsupported geometry")
        points = [(_number(x), _number(y)) for x, y in coordinates]
        vertices = len(points)
    xs, ys = zip(*points, strict=True)
    return [min(xs), min(ys), max(xs), max(ys)], vertices, holes


def _label(value):
    return (value.strip() or None) if isinstance(value, str) else None


def _foreign(item):
    standard = {"type", "features", "geometries", "geometry", "coordinates"}
    if item.get("type") != "FeatureCollection":
        standard.update(("id", "properties"))
    return {k: v for k, v in item.items() if k not in standard}


def _location(box, width, height):
    if box is None:
        return None
    x0, y0, x1, y1 = box
    if 0 <= x0 <= x1 <= width and 0 <= y0 <= y1 <= height:
        return "inside"
    if x1 <= 0 or y1 <= 0 or x0 >= width or y0 >= height:
        return "outside"
    return "partial"


def _describe_feature(item, index, detail, against):
    if not isinstance(item, dict) or item.get("type") not in ("Feature", *_GEOMETRIES):
        raise ValueError(f"Expected GeoJSON feature or geometry at index {index}")
    props = item.get("properties")
    if props is not None and not isinstance(props, dict):
        raise ValueError(f"Feature {index} properties must be an object or null")
    geometry = item.get("geometry") if item["type"] == "Feature" else item
    kind = geometry.get("type") if isinstance(geometry, dict) else None
    classification = (props or {}).get("classification")
    if isinstance(classification, dict):
        classification = classification.get("name")

    diagnostic = region = location = exported = None
    try:
        region = parse_region(item, index)
    except ValueError as exc:
        diagnostic = str(exc)
        try:
            bounds, vertices, holes = _other_geometry(geometry)
        except (TypeError, KeyError, ValueError):
            bounds, vertices, holes = None, 0, 0
    else:
        bounds = list(region.bounds)
        vertices, holes = _polygon_counts(region.polygons)

    if against is not None:
        width, height = against["image_size"]
        canvas = (crop_canvas(region, against["square"], against["padding"])
                  if region else bounds)
        location = _location(canvas, width, height)
        against[location or "unavailable"] += 1
        if region:
            try:
                exported = list(crop_rectangle(
                    canvas, width, height, square=against["square"], clip=against["clip"],
                    pad_outside=against["pad_outside"],
                ))
            except ValueError as exc:
                diagnostic = str(exc)

    record = {
        "index": index, "name": _label((props or {}).get("name", item.get("name"))),
        "classification": _label(classification),
        "geometry_type": kind if isinstance(kind, str) else "null", "bounds": bounds,
        "width": math.ceil(bounds[2]) - math.floor(bounds[0]) if bounds else None,
        "height": math.ceil(bounds[3]) - math.floor(bounds[1]) if bounds else None,
        "vertices": vertices, "holes": holes, "crop_compatible": diagnostic is None,
        "diagnostic": diagnostic, "location": location, "crop_bounds": exported,
    }
    if detail == 3:
        record.update(properties=props, id=item.get("id"), foreign_members=_foreign(item))
    return record


def _summary(features):
    def counts(key):
        return dict(Counter(f[key] for f in features if f[key] is not None))

    return {
        "geometry_types": counts("geometry_type"), "names": counts("name"),
        "classifications": counts("classification"),
        "missing_names": sum(f["name"] is None for f in features),
        "missing_classifications": sum(f["classification"] is None for f in features),
        "vertices": sum(f["vertices"] for f in features),
        "holes": sum(f["holes"] for f in features),
    }


class GeoJSONInspector:
    """Inspect local annotations. With an image, test the selected grid and crop extents.

    The check covers geometry, calibration, and the optional Omeify coordinate guard.
    It cannot establish slide identity, registration, polygon topology, or writability.
    """

    def __init__(
        self, path: str | Path, *, detail: int = 1, max_text_length: int | None = 240,
        against: str | Path | None = None, against_format: InputSelection = "auto",
        series: int = 0, group: str = "", z: int | None = None, t: int | None = None,
        image_type: str | None = None, require_image_type: ImageType | None = None,
        channel_name_field: str | None = None, intrinsic_only: bool = False,
        storage_options: dict | None = None, square: bool = False, padding: int = 0,
        clip: bool = False, pad_outside: bool = False,
    ):
        if "://" in str(path):
            raise ValueError("GeoJSON inspection requires a local file")
        self.path = Path(path)
        self.detail = integer(detail, "detail")
        if self.detail > 3:
            raise ValueError("detail must be between 0 and 3")
        self.max_text_length = (None if max_text_length is None else
                                integer(max_text_length, "max_text_length", minimum=1))
        if any(not isinstance(v, bool) for v in (square, clip, pad_outside)):
            raise TypeError("square, clip and pad_outside must be booleans")
        if clip and pad_outside:
            raise ValueError("clip and pad_outside are mutually exclusive")
        self._policy = dict(square=square, padding=integer(padding, "padding"),
                            clip=clip, pad_outside=pad_outside)
        self._selectors = dict(
            input_format=against_format, series=integer(series, "series"), group=group, z=z, t=t,
            image_type=image_type, require_image_type=require_image_type,
            channel_name_field=channel_name_field, intrinsic_only=intrinsic_only,
            storage_options=storage_options,
        )
        if against is None and (
            against_format != "auto" or series or group or z is not None or t is not None
            or image_type or require_image_type or channel_name_field or intrinsic_only
            or storage_options is not None or any(self._policy.values())
        ):
            raise ValueError("Image selectors and crop settings require an image to check against")
        self.against = against
        self.backing_paths = (self.path,)
        self._report = None

    def _image(self, diagnostics):
        series = self._selectors["series"]
        with open_image(self.against, **self._selectors) as image:
            self.backing_paths = (self.path, *image.backing_paths)
            height, width = image.levels[0].spatial_shape
            size = image.pixel_size
            if size is None:
                diagnostics.append("Missing calibration. Crop requires a pixel-size override.")
            plane = image.plane_selection
            return {
                "path": str(self.against), "input_format": image.input_format,
                "image_type": image.image_type, "image_size": [width, height],
                "series": series, "group": self._selectors["group"],
                "z": plane.z if plane else None, "t": plane.t if plane else None,
                "pixel_size": [size.x, size.y, size.unit] if size else None,
                "inside": 0, "partial": 0, "outside": 0, "unavailable": 0, **self._policy,
            }

    def _describe(self):
        if not self.path.is_file():
            raise ValueError(f"Expected a regular GeoJSON file: {self.path}")
        document, _ = load_crop_document(geojson=self.path)
        kind = "FeatureArray" if isinstance(document, list) else document.get("type")
        valid_types = ("FeatureCollection", "Feature", *_GEOMETRIES)
        if isinstance(document, dict) and kind not in valid_types:
            raise ValueError("Expected a GeoJSON object or feature array")
        items = region_items(document)
        diagnostics = []
        if not items:
            diagnostics.append("No regions to crop")
        if isinstance(document, dict) and "crs" in document:
            diagnostics.append("Geographic CRS declarations are not supported for pixel crops")
        against = self._image(diagnostics) if self.against is not None else None
        context = None
        try:
            context = check_geojson_context(document)
            if against and context:
                check_geojson_context(document, against["image_size"], against["series"])
        except ValueError as exc:
            diagnostics.append(str(exc))
        features = [_describe_feature(item, i, self.detail, against)
                    for i, item in enumerate(items, 1)]
        problems = {}
        for f in features:
            if f["diagnostic"]:
                problems.setdefault(f["diagnostic"], []).append(f["index"])
        for reason, indices in problems.items():
            diagnostics.append(f"Feature(s) {', '.join(map(str, indices))}: {reason}")
        report = {
            "format": "GeoJSON", "document_type": kind, "path": str(self.path),
            "size_bytes": self.path.stat().st_size, "detail": self.detail,
            "feature_count": len(features), "bounds": _union(f["bounds"] for f in features),
            "crop_compatible": not diagnostics, "diagnostics": diagnostics,
            "against": against, "coordinate_context": context, "raster_pixels_examined": False,
        }
        if self.detail >= 1:
            report["summary"] = _summary(features)
        if self.detail >= 2:
            report["features"] = features
        if self.detail == 3:
            report["foreign_members"] = (
                _foreign(document) if kind in ("FeatureCollection", "GeometryCollection") else {}
            )
        return complete_report(report, _SCHEMA)

    @property
    def report(self):
        if self._report is None:
            self._report = self._describe()
        return self._report

    def validation_errors(self):
        return tuple(f"{e.json_path}: {e.validator}" for e in
                     report_validator(_SCHEMA).iter_errors(self.report))

    def to_json(self, *, indent=2):
        return json.dumps(self.report, indent=indent, ensure_ascii=False, allow_nan=False)

    def render_text(self):
        return _render(self.report, self.max_text_length)


def _render(report, limit):
    def preview(value):
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        return _truncate_text(escape_terminal(text), limit)[0]

    def box(values):
        if not values:
            return "n/a"
        return ", ".join(str(int(v)) if int(v) == v else str(v) for v in values)

    root = _TreeNode(escape_terminal(Path(report["path"]).name))
    nodes = root.children
    nodes.append(_TreeNode(
        f"GeoJSON {report['document_type']}, {_human_bytes(report['size_bytes'])}, "
        f"{report['feature_count']} feature(s)"
    ))
    nodes.append(_TreeNode(f"Bounds [X0, Y0, X1, Y1] = [{box(report['bounds'])}]"))
    context = report["coordinate_context"]
    if context:
        w, h = context["image_size"]
        nodes.append(_TreeNode(f"Declared grid: series {context['series']}, {w} × {h} px"))
    if "summary" in report:
        s = report["summary"]
        nodes.append(_TreeNode(f"Geometry ({s['vertices']} vertices, {s['holes']} holes)", [
            _TreeNode(f"{preview(key)}: {n}") for key, n in s["geometry_types"].items()
        ]))
        for key in ("classifications", "names"):
            counts = s[key]
            missing = s["missing_" + key]
            nodes.append(_TreeNode(f"{key.title()} ({len(counts)} unique, {missing} missing)", [
                _TreeNode(f"{preview(label)}: {n}") for label, n in counts.items()
            ]))
    a = report["against"]
    if a:
        w, h = a["image_size"]
        plane = "".join(f", {k.upper()}={a[k]}" for k in ("z", "t") if a[k] is not None)
        if a["group"]:
            plane += f", group={preview(a['group'])}"
        size = a["pixel_size"]
        scale = f"{size[0]:g} × {size[1]:g} {preview(size[2])}" if size else "missing"
        edge = "clip" if a["clip"] else "pad outside" if a["pad_outside"] else "strict"
        nodes.append(_TreeNode(
            f"Against {preview(a['path'])} ({a['input_format']}, {a['image_type']})", [
                _TreeNode(f"Series {a['series']}{plane}, {w} × {h} px, pixel size {scale}"),
                _TreeNode(f"Square={a['square']}, padding={a['padding']} px, edges={edge}"),
                _TreeNode(f"{a['inside']} inside, {a['partial']} partial, "
                          f"{a['outside']} outside, {a['unavailable']} unavailable"),
            ],
        ))
    status = "PASS" if report["crop_compatible"] else "FAIL"
    scope = "geometry and image" if a else "geometry only"
    nodes.append(_TreeNode(f"Crop compatibility ({scope}): {status}",
                           [_TreeNode(preview(d)) for d in report["diagnostics"]]))
    if report.get("foreign_members"):
        nodes.append(_TreeNode("Document metadata: " + preview(report["foreign_members"])))
    for f in report.get("features", []):
        label = f"#{f['index']} {preview(f['name'] or '(unnamed)')} — {preview(f['geometry_type'])}"
        if f["classification"]:
            label += " / " + preview(f["classification"])
        info = [f"Bounds [{box(f['bounds'])}]",
                f"{f['vertices']} vertices, {f['holes']} holes"]
        if f["bounds"]:
            info[0] += f", {f['width']} × {f['height']} px"
        if f["location"]:
            label += " — " + f["location"]
        if f["crop_bounds"]:
            info.append(f"Crop [{box(f['crop_bounds'])}]")
        if f["diagnostic"]:
            info.append(preview(f["diagnostic"]))
        if "properties" in f:
            info.extend([f"ID: {preview(f['id'])}", f"Properties: {preview(f['properties'])}",
                         f"Foreign members: {preview(f['foreign_members'])}"])
        nodes.append(_TreeNode(label, [_TreeNode(line) for line in info]))
    return _render_tree(root)
