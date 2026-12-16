"""Hamamatsu NanoZoomer image-set membership, independent of TIFF decoding."""

from __future__ import annotations

import re
import stat
from pathlib import Path

_HEADER = "[NanoZoomer Digital Pathology Image Set]"
_MAX_BYTES = 1 << 20  # Avoid loading a mislabeled whole-slide raster as a text index.


def _read_text(path: Path) -> str:
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("NDPIS requires a regular manifest file")
    with path.open("rb") as handle:
        data = handle.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError("NDPIS manifest exceeds 1 MiB")
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    try:
        text = data.decode(encoding)
    except UnicodeDecodeError as exc:
        raise ValueError("Use UTF-8 or BOM-marked UTF-16 for the NDPIS manifest") from exc
    if "\0" in text:
        raise ValueError("Unexpected NUL in NDPIS manifest")
    return text


def _image_names(text: str) -> tuple[str, ...]:
    names: dict[int, str] = {}
    count = None
    header = False
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith((";", "#")):
            continue
        if line.startswith("["):
            if header or names or count is not None or line.casefold() != _HEADER.casefold():
                raise ValueError(f"Unexpected NDPIS section on line {number}")
            header = True
            continue
        key, separator, value = line.partition("=")
        key = key.strip().lower()
        if not separator or not key:
            raise ValueError(f"Invalid NDPIS assignment on line {number}")
        value = value.strip()
        if key == "noimages":
            if count is not None or not re.fullmatch(r"[0-9]+", value) or int(value) < 1:
                raise ValueError("NDPIS requires a single positive NoImages count")
            count = int(value)
        elif key.startswith("image"):
            if not re.fullmatch(r"image[0-9]+", key):
                raise ValueError(f"Invalid NDPIS image index on line {number}")
            index = int(key[5:])
            if index in names:
                raise ValueError(f"Duplicate NDPIS Image{index} assignment")
            names[index] = value

    # Some indexes omit the count. Never stop at a gap or infer any missing paths.
    if count is None and not header:
        raise ValueError("NDPIS needs NoImages or a NanoZoomer image set header")
    if not names or (count is not None and count != len(names)) or max(names) != len(names) - 1:
        raise ValueError("NDPIS needs contiguous Image0 through ImageN-1 matching NoImages")
    return tuple(names[i] for i in range(len(names)))


def read_ndpis(path: str | Path) -> tuple[Path, ...]:
    """Return the explicit, distinct local NDPI files in zero-based image order.

    Membership is never inferred from a directory listing or filename pattern.
    Both Windows and POSIX relative separators are accepted. Keep the original
    member paths for backing-file checks, but validate resolved containment.
    """
    if "://" in str(path):
        raise ValueError("NDPIS requires a local manifest")
    path = Path(path).absolute()
    root = path.parent.resolve()
    seen: set[tuple[int, int]] = set()
    members = []
    for index, name in enumerate(_image_names(_read_text(path))):
        relative = Path(name.replace("\\", "/"))
        if (
            relative.anchor or ":" in name or ".." in relative.parts
            or relative.suffix.lower() != ".ndpi"
        ):
            raise ValueError(f"NDPIS Image{index} requires a relative .ndpi path within the set")
        member = path.parent / relative
        if not member.resolve().is_relative_to(root):
            raise ValueError(f"NDPIS Image{index} resolves outside the set directory")
        try:
            info = member.stat()
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Missing NDPIS Image{index} member: {member}") from exc
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"NDPIS Image{index} must be a regular file")
        identity = info.st_dev, info.st_ino
        if identity in seen:
            raise ValueError(f"Duplicate NDPIS member at Image{index}")
        seen.add(identity)
        members.append(member)
    return tuple(members)
