"""Tiny NDPI-layout fixtures with real little-endian extended IFDs."""

import struct

import tifffile


def promote_ndpi(path):
    """Append NDPI IFDs to a classic TIFF, retaining the original pixel offsets."""
    data = bytearray(path.read_bytes())
    pos = struct.unpack_from("<I", data, 4)[0]
    assert pos >= 8
    # Keep the original out-of-line tag payloads; the first IFD is superseded.
    link = 4
    while pos:
        n = struct.unpack_from("<H", data, pos)[0]
        end = pos + 2 + n * 12
        entries = bytearray(data[pos:end])
        for i in range(n):
            start = 2 + i * 12
            _, kind, count = struct.unpack_from("<HHI", entries, start)
            if kind == 2 and count <= 4:  # NDPI ASCII is always indirect
                ptr = start + 8
                text = entries[ptr:ptr + count]
                struct.pack_into("<I", entries, ptr, len(data))
                data.extend(text)
        pos = struct.unpack_from("<I", data, end)[0]
        struct.pack_into("<Q", data, link, len(data))
        data.extend(entries)
        link = len(data)
        data.extend(bytes(8 + 4 * n))
    path.write_bytes(data)


def write_ndpi(path, array, *, name=None, emission=None, levels=(), resolution=(20000, 20000),
               extra=(), focus=0, mode=None):
    with tifffile.TiffWriter(path, byteorder="<") as writer:
        for pixels, mag in [(array, 20), *levels]:
            tags = [(271, "s", 0, "Hamamatsu", False), (65420, "I", 1, 1, False),
                    (65421, "f", 1, mag, False), (65424, "i", 1, focus, False), *extra]
            if name is not None:
                tags.append((65434, "s", 0, name, False))
            if emission is not None:
                tags.append((65451, "f", 1, emission, False))
            if mode is not None:
                tags.append((65441, "I", 1, mode, False))
            writer.write(
                pixels, photometric="rgb" if pixels.ndim == 3 else "minisblack",
                metadata=None, extratags=tags, rowsperstrip=8,
                resolutionunit="CENTIMETER" if resolution else "NONE",
                resolution=tuple(v * abs(mag) / 20 for v in resolution) if resolution else None,
            )
    promote_ndpi(path)
    return path


def write_set(path, *members):
    lines = ["[NanoZoomer Digital Pathology Image Set]", f"NoImages={len(members)}"]
    lines.extend(f"Image{i}={item.name}" for i, item in enumerate(members))
    path.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    return path
