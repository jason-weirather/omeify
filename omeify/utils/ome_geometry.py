"""A small, linked OME annotation for derived image coordinates, not stage positions.

OME-XML has no general intrinsic-raster transform. This supplemental annotation
preserves the phase of a rebuilt pyramid even when the physical origin is
unknown. A distinct namespace for sampling alone keeps the existing geometry
contract strict. Neither record asserts an acquisition-stage measurement.
"""
from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import replace

from lxml import etree

from omeify.reports import validate_report

NAMESPACE = "https://github.com/jason-weirather/omeify/ns/geometry/1"
RECORD_SCHEMA = "omeify.geometry/1"
SAMPLING_SCHEMA = "omeify.sampling/1"
_NAMESPACES = {
    RECORD_SCHEMA: NAMESPACE,
    SAMPLING_SCHEMA: "https://github.com/jason-weirather/omeify/ns/sampling/1",
}


def _tag(root, name):
    return f"{{{etree.QName(root).namespace}}}{name}"


def record_for_spec(spec, *, pyramid=False):
    if getattr(spec, "origin_yx", None) is None:
        if not pyramid:
            return None
        record = {"schema": SAMPLING_SCHEMA, "pyramid_method": spec.pyramid_method}
    else:
        record = {"schema": RECORD_SCHEMA, "origin_yx_um": list(spec.origin_yx),
                  "pyramid_method": spec.pyramid_method}
    _validate_record(record)
    return record


def _validate_record(record):
    validate_report(record, "ome_geometry.schema.json")
    try:
        finite = all(math.isfinite(v) for v in record.get("origin_yx_um", ()))
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError("Image origin must contain two finite micrometer coordinates")
    if len(json.dumps(record, allow_nan=False, ensure_ascii=False).encode("utf-8")) > 4096:
        raise ValueError("Image-coordinate annotation exceeds its bound")


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate image-coordinate JSON key")
        result[key] = value
    return result


def attach_geometry(root, images: Sequence, specs: Sequence, *, pyramids=None) -> None:
    if pyramids is None:
        pyramids = [False] * len(specs)
    for i, (image, spec, pyramid) in enumerate(zip(images, specs, pyramids, strict=True)):
        record = record_for_spec(spec, pyramid=pyramid)
        if record is None:
            continue
        structured = root.find(_tag(root, "StructuredAnnotations"))
        if structured is None:
            structured = etree.SubElement(root, _tag(root, "StructuredAnnotations"))
        identifier = f"Annotation:Geometry:{i}"
        annotation = etree.SubElement(structured, _tag(root, "MapAnnotation"),
                                      ID=identifier, Namespace=_NAMESPACES[record["schema"]])
        value = etree.SubElement(annotation, _tag(root, "Value"))
        entry = etree.SubElement(value, _tag(root, "M"), K="geometry")
        entry.text = json.dumps(record, allow_nan=False, separators=(",", ":"))
        etree.SubElement(image, _tag(root, "AnnotationRef"), ID=identifier)


def read_geometry(root, image):
    references = {n.get("ID") for n in image.findall(_tag(root, "AnnotationRef"))}
    path = f"{_tag(root, 'StructuredAnnotations')}/{_tag(root, 'MapAnnotation')}"
    annotations = root.findall(path)
    matches = [n for n in annotations
               if n.get("ID") in references and n.get("Namespace") in _NAMESPACES.values()]
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError("Multiple image-coordinate annotations are ambiguous")
    items = matches[0].findall(f"{_tag(root, 'Value')}/{_tag(root, 'M')}")
    if len(items) != 1 or items[0].get("K") != "geometry":
        raise ValueError("Malformed image-coordinate annotation")
    text = items[0].text or ""
    if len(text.encode("utf-8")) > 4096:
        raise ValueError("Image-coordinate annotation exceeds its bound")
    try:
        record = json.loads(text, object_pairs_hook=_unique_keys)
    except ValueError as exc:
        raise ValueError("Malformed image-coordinate JSON") from exc
    _validate_record(record)
    if matches[0].get("Namespace") != _NAMESPACES[record["schema"]]:
        raise ValueError("Image-coordinate annotation namespace and schema disagree")
    return record


def calibrated_levels(levels, record):
    """Recover the writer's regular sampling grid, including nearest-neighbor offsets."""
    if record is None:
        return levels
    base = levels[0]
    if base.pixel_size is None:
        raise ValueError("Image coordinates require physical calibration")
    size = base.pixel_size.converted_to("µm")
    origin = record.get("origin_yx_um")
    result = []
    for item in levels:
        if item.downsample_yx is None:
            raise ValueError("Image-coordinate annotation requires calibrated pyramid levels")
        factors = item.downsample_yx
        offset = ((0., 0.) if record["pyramid_method"] == "mean"
                  else tuple((1 - s) / 2 for s in factors))
        centers = None
        if origin is not None:
            centers = tuple(origin[j] + (offset[j] + (factors[j] - 1) / 2) * (size.y, size.x)[j]
                            for j in range(2))
        result.append(replace(item, offset_yx=offset, origin_yx=centers))
    return tuple(result)
