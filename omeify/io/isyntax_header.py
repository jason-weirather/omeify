"""Stream the XML envelope of a Philips iSyntax object, independently of its codec."""
from __future__ import annotations

import base64
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from xml.parsers import expat

from .image_metadata import ImageLevel
from .pixel_size import pixel_size_from_xy_units

_ROOT = re.compile(
    rb"""^(?:\xef\xbb\xbf)?\s*(?:<\?xml\s[^>]*>\s*)?<DataObject\s[^>]*\bObjectType\s*=\s*["']DPUfsImport["']"""
)
_VERSION = "PIM_DP_UFS_INTERFACE_VERSION"
_ICC = "DICOM_ICCPROFILE"
_TABLES = {"UFS_IMAGE_BLOCK_HEADER_TABLE": "block", "UFS_IMAGE_CLUSTER_HEADER_TABLE": "cluster"}
_SCANNER = {_VERSION, "DICOM_MANUFACTURER", "DICOM_MANUFACTURERS_MODEL_NAME",
            "DICOM_SOFTWARE_VERSIONS"}
_IMAGE = {"DICOM_LOSSY_IMAGE_COMPRESSION", "DICOM_LOSSY_IMAGE_COMPRESSION_RATIO",
          "DICOM_LOSSY_IMAGE_COMPRESSION_METHOD", "UFS_IMAGE_PIXEL_TRANSFORMATION_METHOD"}
_DIMENSION = {"UFS_IMAGE_DIMENSION_NAME": "name", "UFS_IMAGE_DIMENSION_UNIT": "unit",
              "UFS_IMAGE_DIMENSION_SCALE_FACTOR": "scale", "UFS_IMAGE_DIMENSION_TYPE": "type",
              "UFS_IMAGE_DIMENSION_DISCRETE_VALUES_STRING": "values"}
_FIELDS = _SCANNER | _IMAGE | _DIMENSION.keys() | {
    "PIM_DP_IMAGE_TYPE", "UFS_IMAGE_DIMENSION_RANGE", "UFS_IMAGE_NUMBER_OF_BLOCKS",
    "UFS_IMAGE_BLOCK_COMPRESSION_METHOD", _ICC,
}


def has_isyntax_signature(header: bytes) -> bool:
    """Recognize the import object with or without an XML declaration."""
    return _ROOT.match(header) is not None


@dataclass(slots=True)
class ScannedImage:
    """One scanned object. Encoded image and index data are counted, never retained."""
    kind: str = "UNKNOWN"
    attributes: dict[str, str] = field(default_factory=dict)
    ranges: tuple[tuple[int, int, int], ...] = ()
    dimensions: tuple[dict[str, str], ...] = ()
    block_count: int | None = None
    block_shape_yx: tuple[int, int] | None = None
    icc_profile: bytes | None = field(default=None, repr=False)
    data_chars: int = 0
    table_kind: str | None = None
    table_chars: int = 0
    compression_methods: tuple[str, ...] = ()

    def rgb_profile(self) -> bytes | None:
        """Restore only demonstrably absent end padding on otherwise complete ICC tags.

        Some Philips profiles omit up to three bytes of final 4-byte alignment.
        Keep the stored length for inspection. A missing tag payload must still
        fail the common RGB writer's strict profile validation.
        """
        data = self.icc_profile
        n = self.icc_bytes
        if not data or n < 144 or n % 4 == 0 or data[36:40] != b"acsp":
            return data
        declared = int.from_bytes(data[:4], "big")
        count = int.from_bytes(data[128:132], "big")
        end = 132 + count * 12
        if declared != ((n + 3) & ~3) or not count or end > n:
            return data
        last = 0
        for _, start, size in struct.iter_unpack(">4sII", data[132:end]):
            if start < end or start % 4 or not size or start + size > n:
                return data
            last = max(last, start + size)
        return data.ljust(declared, b"\0") if last == n else data

    @property
    def icc_bytes(self) -> int:
        return len(self.icc_profile or b"")


@dataclass(frozen=True, slots=True)
class IsyntaxHeader:
    version: str | None
    xml_bytes: int
    data_offset: int
    size_bytes: int
    images: tuple[ScannedImage, ...]
    diagnostics: tuple[str, ...]
    levels: tuple[ImageLevel, ...]
    metadata: dict[str, str]


class _Import:
    """SAX-style collector. Attribute names are scoped by their containing arrays."""

    def __init__(self) -> None:
        self.metadata: dict[str, str] = {}
        self.images: list[ScannedImage] = []
        self.image: ScannedImage | None = None
        self.stack: list[str] = []
        self.block_width: int | None = None
        self.text: list[str] = []
        self.length = 0

    def start(self, tag: str, attrs: dict[str, str]) -> None:
        name = attrs.get("Name" if tag == "Attribute" else "ObjectType", "")
        if not self.stack and (tag != "DataObject" or name != "DPUfsImport"):
            raise ValueError("Expected a Philips iSyntax DPUfsImport header")
        if len(self.stack) >= 64:
            raise ValueError("Excessive iSyntax XML nesting")
        if tag == "DataObject" and name == "DPScannedImage":
            if self.image is not None or len(self.images) >= 16:
                raise ValueError("Invalid or excessive iSyntax scanned image array")
            self.image = ScannedImage()
            self.images.append(self.image)
            self.block_width = None
        if name == "UFSImageDimension" and self.image and "UFS_IMAGE_DIMENSIONS" in self.stack:
            if len(self.image.dimensions) >= 32:
                raise ValueError("Excessive iSyntax dimensions")
            self.image.dimensions += ({},)
        self.stack.append(name)
        self.text.clear()
        self.length = 0

    def characters(self, data: str) -> None:
        if not self.stack:
            return
        name = self.stack[-1]
        self.length += len(data)
        if name in _FIELDS:
            if self.length > (8 * 1024**2 if name == _ICC else 1024):
                raise ValueError(f"Oversized iSyntax field {name}")
            self.text.append(data)

    def end(self, tag: str) -> None:
        name = self.stack.pop()
        if tag == "DataObject" and name == "DPScannedImage":
            self.image = None
        if tag != "Attribute":
            return
        image = self.image
        value = "".join(self.text).strip()
        if image is None:
            if name in _SCANNER:
                self.metadata[name] = value
        elif name in _IMAGE:
            image.attributes[name] = value
        elif name == "PIM_DP_IMAGE_TYPE":
            image.kind = value.upper() or "UNKNOWN"
        elif name in _TABLES:
            image.table_kind = _TABLES[name]
            image.table_chars = self.length
        elif name == "PIM_DP_IMAGE_DATA":
            image.data_chars = self.length
        elif name == _ICC and value:
            try:
                image.icc_profile = base64.b64decode("".join(value.split()), validate=True)
            except ValueError as exc:
                raise ValueError("Invalid iSyntax ICC profile encoding") from exc
        elif name == "UFS_IMAGE_BLOCK_COMPRESSION_METHOD":
            if value not in image.compression_methods:
                if len(image.compression_methods) >= 16:
                    raise ValueError("Excessive iSyntax compression methods")
                image.compression_methods += (value,)
        elif name == "UFS_IMAGE_NUMBER_OF_BLOCKS":
            image.block_count = int(value)
        elif name in _DIMENSION and image.dimensions and "UFS_IMAGE_DIMENSIONS" in self.stack:
            image.dimensions[-1][_DIMENSION[name]] = value
        elif name == "UFS_IMAGE_DIMENSION_RANGE":
            first, step, last = map(int, value.split())
            if "UFS_IMAGE_GENERAL_HEADERS" in self.stack:
                if len(image.ranges) >= 32:
                    raise ValueError("Excessive iSyntax dimension ranges")
                image.ranges += ((first, step, last),)
            elif "UFS_IMAGE_BLOCK_HEADER_TEMPLATES" in self.stack and image.block_shape_yx is None:
                length = (last - first) // step + 1 if step > 0 else 0
                if self.block_width is None:
                    self.block_width = length
                else:
                    image.block_shape_yx = (length, self.block_width)


def _levels(image: ScannedImage, diagnostics: list[str]) -> tuple[ImageLevel, ...]:
    names = tuple(d.get("name", "").lower() for d in image.dimensions)
    if names != ("x", "y", "component", "scale", "waveletcoef") or len(image.ranges) != 5:
        raise ValueError("Unsupported iSyntax WSI dimensions")
    encoded = image.dimensions[2].get("values")
    if encoded and encoded.replace('"', "").split() != ["Y", "Co", "Cg"]:
        raise ValueError("Unsupported iSyntax WSI color components")
    x, y, components, scale, _ = image.ranges
    if components != (0, 1, 2) or scale[:2] != (0, 1) or not 0 <= scale[2] < 16:
        raise ValueError("Expected a three-component iSyntax WSI with 1–16 scales")
    count = scale[2] + 1
    padding = 3 * ((1 << count) - 1)
    for first, step, last in (x, y):
        if step != 1 or first < 0 or last >= 2**31 or last - first < 2 * padding:
            raise ValueError("Invalid iSyntax WSI geometry after wavelet padding")
    width, height = (axis[2] - axis[0] + 1 - 2 * padding for axis in (x, y))
    if min(height, width) >> (count - 1) == 0:
        raise ValueError("Empty reduced iSyntax WSI level")
    try:
        dx, dy = image.dimensions[:2]
        size = pixel_size_from_xy_units(
            float(dx["scale"]), dx["unit"], float(dy["scale"]), dy["unit"],
        ).converted_to("µm")
    except (KeyError, ValueError, OverflowError):
        diagnostics.append("Missing or invalid iSyntax XY calibration. Physical size is unknown.")
        size = None

    result = []
    for i in range(count):
        d = 1 << i
        # pyisyntax 0.1.7 reconstructs each low-pass sample at 2*j+2 in
        # its padded parent. read_region removes floor(padding/d) pixels.
        # Compose the center displacement, then convert centers to edges.
        offset = 2 * (d - 1) - padding % d - (d - 1) / 2
        result.append(ImageLevel(i, "YXS", (height >> i, width >> i, 3),
                                 size.scaled(d) if size else None, (d, d), (offset, offset)))
    return tuple(result)


def _reject_doctype(*args) -> None:
    raise ValueError("DOCTYPE is not supported in iSyntax XML")


def read_header(path: str | Path) -> IsyntaxHeader:
    """Read through EOT only. Diagnose unsupported storage without opening a decoder."""
    path = Path(path)
    size = path.stat().st_size
    obj = _Import()
    parser = expat.ParserCreate()
    parser.StartElementHandler = obj.start
    parser.EndElementHandler = obj.end
    parser.CharacterDataHandler = obj.characters
    parser.StartDoctypeDeclHandler = _reject_doctype
    length = 0
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(64 * 1024)
            if not chunk:
                raise ValueError("Truncated iSyntax file, missing XML terminator")
            xml, end, _ = chunk.partition(b"\x04")
            length += len(xml)
            try:
                parser.Parse(xml, bool(end))
            except expat.ExpatError as exc:
                raise ValueError(f"Invalid iSyntax XML at line {exc.lineno}") from exc
            if end:
                break

    diagnostics: list[str] = []
    version = obj.metadata.get(_VERSION)
    levels = ()
    try:
        if not obj.images or obj.images[0].kind != "WSI" or any(
            image.kind == "WSI" for image in obj.images[1:]
        ):
            raise ValueError("iSyntax requires a single WSI as the first scanned image")
        wsi = obj.images[0]
        if not version or not re.fullmatch(r"\d+(?:\.\d+)?", version):
            raise ValueError("Missing or invalid iSyntax interface version")
        expected = "cluster" if int(version.split(".")[0]) >= 100 else "block"
        if (wsi.table_kind != expected or not wsi.table_chars
                or not wsi.block_count or wsi.block_count < 0):
            raise ValueError(f"Missing or invalid iSyntax {expected} table")
        if (not wsi.block_shape_yx or wsi.block_shape_yx[0] != wsi.block_shape_yx[1]
                or not 0 < wsi.block_shape_yx[0] <= 512):
            raise ValueError("Invalid iSyntax WSI block dimensions")
        if wsi.compression_methods not in (("16",), ("19",)):
            raise ValueError("Unsupported iSyntax WSI compression method")
        if size <= length + 1:
            raise ValueError("Truncated iSyntax file, no binary payload")
        levels = _levels(wsi, diagnostics)
        if wsi.rgb_profile() != wsi.icc_profile:
            diagnostics.append("Restored omitted alignment padding after complete WSI ICC tags.")
    except ValueError as exc:
        diagnostics.append(str(exc))
    return IsyntaxHeader(version, length, length + 1, size, tuple(obj.images),
                         tuple(diagnostics), levels, obj.metadata)
