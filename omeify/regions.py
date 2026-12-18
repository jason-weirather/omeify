"""Pixel-coordinate GeoJSON, ROI geometry, and crop output planning."""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from numbers import Real
from pathlib import Path
from typing import Any, Literal

MAX_GEOJSON_CHARS = 8_388_608
MAX_REGIONS = 4096
ShatterMode = Literal["by_index", "by_name"]


def _constant(value: str) -> None:
    raise ValueError("Non-finite JSON numbers are not supported")


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON keys are not supported")
        result[key] = value
    return result


def load_geojson(text: str) -> dict[str, Any] | list[Any]:
    """Read a bounded JSON document, rejecting duplicate keys and non-finite constants."""
    if not isinstance(text, str) or len(text) > MAX_GEOJSON_CHARS:
        raise ValueError("GeoJSON exceeds the 8 Mi-character input limit")
    try:
        value = json.loads(text, parse_constant=_constant, object_pairs_hook=_object)
    except (ValueError, RecursionError) as exc:
        raise ValueError("GeoJSON is not valid, finite, duplicate-free JSON") from exc
    if not isinstance(value, (dict, list)):
        raise ValueError("Expected a GeoJSON object or a list of Features")
    return value


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Coordinates must be finite numbers, not booleans or strings")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("Coordinate is too large") from exc
    if not math.isfinite(result):
        raise ValueError("Coordinates must be finite")
    return result


def pixel_bounds(
    bounds: Sequence[Real], width: int, height: int, *, clip: bool = False,
) -> tuple[int, int, int, int]:
    """Round XYXY outward to integer pixel edges; out-of-bounds is an explicit policy."""
    if len(bounds) != 4:
        raise ValueError("bounds must contain X0 Y0 X1 Y1")
    x0, y0, x1, y1 = map(_number, bounds)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Region bounds must have positive width and height")
    if not clip and (x0 < 0 or y0 < 0 or x1 > width or y1 > height):
        raise ValueError(
            "Region is outside the image. Use --pad-outside to keep the canvas or --clip to trim."
        )
    x0, y0 = max(0, math.floor(x0)), max(0, math.floor(y0))
    x1, y1 = min(width, math.ceil(x1)), min(height, math.ceil(y1))
    if x0 >= x1 or y0 >= y1:
        raise ValueError("Region does not intersect the image")
    return x0, y0, x1, y1


def rectangle_feature(bounds: Sequence[Real], *, name: str, **properties: Any) -> dict[str, Any]:
    """Construct a closed rectangle; coordinates are XY level-zero pixel edges."""
    x0, y0, x1, y1 = bounds
    return {
        "type": "Feature", "properties": {"name": name, **properties},
        "geometry": {"type": "Polygon", "coordinates": [[
            [x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0],
        ]]},
    }


# A region contains a union of polygons, each with one exterior and zero or more
# holes. Immutable rings keep the validated geometry independent of caller changes.
PolygonGeometry = tuple[tuple[tuple[tuple[float, float], ...], ...], ...]


def _geometry_polygons(geometry: Any, *, depth: int = 0) -> PolygonGeometry:
    if depth > 16 or not isinstance(geometry, dict) or "crs" in geometry:
        raise ValueError("Expected bounded pixel-coordinate geometry without a CRS")
    kind = geometry.get("type")
    if kind in ("GeometryCollection", "MultiPolygon"):
        children = geometry.get("geometries" if kind == "GeometryCollection" else "coordinates")
        if not isinstance(children, list) or not children:
            raise ValueError("Empty or invalid geometry collection")
        if kind == "MultiPolygon":
            children = [{"type": "Polygon", "coordinates": item} for item in children]
        return tuple(
            polygon for child in children
            for polygon in _geometry_polygons(child, depth=depth + 1)
        )
    if kind != "Polygon":
        raise ValueError("Cropping supports Polygon, MultiPolygon, and polygon GeometryCollection")
    rings = geometry.get("coordinates")
    if not isinstance(rings, list) or not rings:
        raise ValueError("Polygon requires at least one ring")
    prepared = []
    for ring in rings:
        if not isinstance(ring, list) or len(ring) < 4:
            raise ValueError("Polygon rings require at least four positions, including closure")
        positions = []
        for point in ring:
            if not isinstance(point, list) or len(point) != 2:
                raise ValueError("Positions must be two-dimensional [x, y] pixel coordinates")
            positions.append((_number(point[0]), _number(point[1])))
        if positions[0] != positions[-1]:
            raise ValueError("Polygon rings must be closed")
        prepared.append(tuple(positions))
    return (tuple(prepared),)


@dataclass(frozen=True)
class Region:
    index: int  # One-based input order, independent of feature identifiers.
    name: str | None
    bounds: tuple[float, float, float, float]
    polygons: PolygonGeometry
    geometry_type: str
    geometry_sha256: str
    # Keep feature metadata and collection nesting separate from the flattened mask.
    _item_json: str | None = field(default=None, repr=False, compare=False)

    @property
    def is_integer_rectangle(self) -> bool:
        """Whether masking is provably a no-op for the unpadded pixel envelope."""
        if len(self.polygons) != 1 or len(self.polygons[0]) != 1:
            return False
        ring = self.polygons[0][0]
        if len(ring) != 5 or ring[0] != ring[-1]:
            return False
        x0, y0, x1, y1 = self.bounds
        if any(not value.is_integer() for value in self.bounds):
            return False
        return (set(ring[:-1]) == {
            (x0, y0), (x1, y0), (x1, y1), (x0, y1),
        } and all(a[0] == b[0] or a[1] == b[1]
                  for a, b in zip(ring, ring[1:])))


def parse_regions(
    value: Mapping[str, Any] | list[Any], *, retain_features: bool = False,
) -> tuple[Region, ...]:
    """Extract envelopes AND validated polygon rings. A multipart Feature stays one ROI.

    A top-level GeometryCollection or Feature array supplies one ROI per member.
    Retain a detached snapshot only when exporting translated annotations.
    Only properties.name (or a bare geometry's name) controls grouping, never class labels.
    """
    items = region_items(value)
    if isinstance(value, Mapping) and "crs" in value:
        raise ValueError("Geographic CRS declarations are not supported; use level-zero pixels")
    if not items:
        raise ValueError(f"Expected between 1 and {MAX_REGIONS} regions")
    return tuple(parse_region(item, index, retain_features=retain_features)
                 for index, item in enumerate(items, 1))


def region_items(value: Mapping[str, Any] | list[Any]) -> list[Any]:
    """Share document limits and top-level grouping between inspection and export."""
    # Snapshot and bound caller-owned Python data, rejecting cycles and non-JSON values.
    try:
        text = json.dumps(value, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("GeoJSON must contain finite JSON data") from exc
    value = load_geojson(text)
    if isinstance(value, list):
        items = value
    else:
        kind = value.get("type")
        items = (value.get("features") if kind == "FeatureCollection" else
                 value.get("geometries") if kind == "GeometryCollection" else [value])
    if not isinstance(items, list) or len(items) > MAX_REGIONS:
        raise ValueError(f"Expected between 1 and {MAX_REGIONS} regions")
    return items


def parse_region(item: Any, index: int, *, retain_features: bool = False) -> Region:
    """Validate one member so inspection can diagnose failures in input order."""
    if not isinstance(item, dict) or "crs" in item:
        raise ValueError(f"Region {index} is not a pixel-coordinate GeoJSON object")
    props = item.get("properties")
    if props is None:
        props = {}
    if not isinstance(props, dict):
        raise ValueError(f"Region {index} properties must be an object or null")
    name = props.get("name", item.get("name"))
    if name is not None and not isinstance(name, str):
        raise ValueError(f"Region {index} name must be a string")
    name = name.strip() if name else None
    geometry = item.get("geometry") if item.get("type") == "Feature" else item
    polygons = _geometry_polygons(geometry)
    points = [point for polygon in polygons for ring in polygon for point in ring]
    xs, ys = zip(*points, strict=True)
    bounds = (min(xs), min(ys), max(xs), max(ys))
    if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        raise ValueError(f"Region {index} has an empty bounding rectangle")
    digest = sha256(json.dumps(polygons, separators=(",", ":"),
                                allow_nan=False).encode("utf-8")).hexdigest()
    snapshot = json.dumps(item, ensure_ascii=False) if retain_features else None
    return Region(index, name or None, bounds, polygons, geometry["type"], digest, snapshot)


def local_geojson(
    region: Region, rectangle: tuple[int, int, int, int], series: int,
) -> dict[str, Any]:
    """Translate one original annotation to the exported series, without clipping it."""
    x0, y0, x1, y1 = rectangle

    def translate(geometry: dict[str, Any]) -> dict[str, Any]:
        # Rebuild geometry to avoid carrying over source-space bounding boxes.
        kind = geometry["type"]
        if kind == "GeometryCollection":
            return {"type": kind, "geometries": [translate(g) for g in geometry["geometries"]]}
        coordinates = geometry["coordinates"]
        polygons = [coordinates] if kind == "Polygon" else coordinates
        for polygon in polygons:
            for ring in polygon:
                for point in ring:
                    point[0] -= x0
                    point[1] -= y0
        return {"type": kind, "coordinates": coordinates}

    if region._item_json is None:
        raise ValueError("Translated GeoJSON requires parse_regions(..., retain_features=True)")
    item = json.loads(region._item_json)
    is_feature = item["type"] == "Feature"
    properties = item.get("properties", {})
    if not is_feature and "name" in item:
        properties = {"name": item["name"], **(properties or {})}
    feature = {
        "type": "Feature", "geometry": translate(item["geometry"] if is_feature else item),
        "properties": properties,
    }
    if "id" in item:
        feature["id"] = item["id"]
    if is_feature and "name" in item:
        feature["name"] = item["name"]
    return {
        "type": "FeatureCollection", "features": [feature],
        "omeify": {"coordinate_system": "level0_pixels", "image_size": [x1 - x0, y1 - y0],
                   "series": series},
    }


def group_outputs(
    regions: Sequence[Region], output_path: str | Path, *, shatter: ShatterMode | None = None,
    output_format: str = "ome_tiff",
) -> list[tuple[Path, tuple[Region, ...]]]:
    """Keep all ROIs in one file unless explicitly shattered by input index or name.

    Without shatter, output_path is the exact filename, even without an extension.
    Shattered outputs insert a suffix before the supplied TIFF extension, or append
    .ome.tiff when no TIFF extension was supplied. Input order is retained within
    every file; name groups follow their first occurrence, never alphabetical order.
    """
    if output_format not in {"ome_tiff", "ome_zarr"}:
        raise ValueError("output_format must be ome_tiff or ome_zarr")
    if "://" in str(output_path):
        raise ValueError("Crop output must be local")
    if shatter not in (None, "by_index", "by_name"):
        raise ValueError("shatter must be None, 'by_index', or 'by_name'")
    if not regions:
        raise ValueError("At least one region is required")
    base = Path(output_path)
    if not base.name or base.name in {".", ".."}:
        raise ValueError("output_path must include a filename")
    if base.is_dir():
        raise IsADirectoryError(base)
    if shatter is None:
        return [(base, tuple(regions))]

    extension = ".ome.zarr" if output_format == "ome_zarr" else ".ome.tiff"
    suffixes = ((".ome.zarr", ".zarr") if output_format == "ome_zarr" else
                (".ome.tiff", ".ome.tif", ".tiff", ".tif"))
    for suffix in suffixes:
        if base.name.lower().endswith(suffix):
            stem, extension = base.name[:-len(suffix)], base.name[-len(suffix):]
            if not stem or stem in {".", ".."}:
                raise ValueError("Shattered output requires a filename prefix before the TIFF suffix")
            base = base.with_name(stem)
            break
    width = max(2, len(str(len(regions))))
    groups: dict[tuple[str, str | int], list[Region]] = {}
    for region in regions:
        key = ("name", region.name) if shatter == "by_name" and region.name else ("index", region.index)
        groups.setdefault(key, []).append(region)
    used = set()
    outputs = []
    for (kind, key), members in groups.items():
        if kind == "name":
            stem = re.sub(r"[^\w.-]+", "-", unicodedata.normalize("NFKC", str(key))).strip("._-")
            if not stem or len(stem.encode("utf-8")) > 120:
                raise ValueError(
                    "A region name cannot form a safe filename; use --shatter by_index "
                    "or omit shatter"
                )
        else:
            stem = f"{int(key):0{width}d}"
        if stem.casefold() in used:
            raise ValueError(
                "Distinct region names collide as filenames; use --shatter by_index "
                "or omit shatter"
            )
        used.add(stem.casefold())
        outputs.append((base.with_name(f"{base.name}-{stem}{extension}"), tuple(members)))
    return outputs


def geojson_paths(outputs: Sequence[tuple[Path, tuple[Region, ...]]]) -> dict[int, Path]:
    """Map each input index to a sibling of its final (possibly shattered) image."""
    paths = {}
    for image, members in outputs:
        stem = image.name
        for suffix in (".ome.tiff", ".ome.tif", ".ome.zarr", ".tiff", ".tif", ".zarr"):
            if stem.lower().endswith(suffix) and len(stem) > len(suffix):
                stem = stem[:-len(suffix)]
                break
        width = max(2, len(str(len(members) - 1)))
        for series, region in enumerate(members):
            tag = f"-series-{series:0{width}d}" if len(members) > 1 else ""
            paths[region.index] = image.with_name(f"{stem}{tag}.geojson")
    return paths
