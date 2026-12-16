"""Hamamatsu JPEG restart intervals and NDPI regional read guardrails."""

import io
import re

import imagecodecs
import numpy as np
import pytest
import tifffile
from ndpi_helpers import promote_ndpi, write_ndpi
from PIL import Image

from omeify.io.tiff import TiffPlaneReader, validate_ndpi_segments


def _write_restart_jpeg(path, *, rgb):
    # Three rows of three restart intervals, each 16 x 8 pixels.
    shape = (24, 48, 3) if rgb else (24, 48)
    data = np.random.default_rng(17).integers(0, 256, size=shape, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(data).save(
        buf, format="JPEG", subsampling=0, restart_marker_blocks=2, quality=92
    )
    stream = buf.getvalue()
    sos = stream.index(b"\xff\xda") + 2
    starts = [sos + int.from_bytes(stream[sos:sos + 2], "big")]
    starts.extend(m.end() for m in re.finditer(rb"\xff[\xd0-\xd7]", stream))
    assert len(starts) == 9
    tifffile.imwrite(
        path, iter([stream]), shape=shape, dtype="uint8", compression="jpeg",
        rowsperstrip=24, metadata=None, photometric="rgb" if rgb else "minisblack",
        byteorder="<", subsampling=(1, 1) if rgb else None,
        extratags=[
            (271, "s", 0, "Hamamatsu", False),
            (65420, "I", 1, 1, False),
            (65421, "f", 1, 20, False),
            (65426, "I", len(starts), starts, False),
        ],
    )
    promote_ndpi(path)
    # Decode the unsplit image independently of tifffile's restart geometry.
    return imagecodecs.jpeg_decode(stream)


@pytest.mark.parametrize("rgb", [False, True])
def test_ndpi_restart_regions_use_only_intersecting_segments(tmp_path, rgb, monkeypatch):
    path = tmp_path / "restart.ndpi"
    expected = _write_restart_jpeg(path, rgb=rgb)
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0]
        validate_ndpi_segments(page)
        assert (page.tilewidth, page.tilelength) == (16, 8)
        reader = TiffPlaneReader(page)
        reads = []
        load = reader._load_segment

        def tracked(index):
            reads.append(index)
            return load(index)

        monkeypatch.setattr(reader, "_load_segment", tracked)
        np.testing.assert_array_equal(reader.read_region(12, 14, 19, 22), expected[12:14, 19:22])
        assert reads == [4]
        np.testing.assert_array_equal(reader.read_region(7, 24, 15, 48), expected[7:, 15:])
        assert sorted(reads) == list(range(9))  # includes the cached central interval

        monkeypatch.setattr(page, "jpegheader", None)
        with pytest.raises(ValueError, match="restart index"):
            validate_ndpi_segments(page)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"imagewidth": 70000, "compression": 7}, "oversized JPEG"),
        ({"imagewidth": 20000, "imagelength": 20000, "rowsperstrip": 20000}, "128 MiB"),
        ({"databytecounts": (256 * 1024 * 1024,)}, "128 MiB"),
        ({"dataoffsets": (0,)}, "invalid segment offset"),
        ({"databytecounts": (-1,)}, "invalid segment offset"),
        ({"databytecounts": (1024 * 1024,)}, "invalid segment offset"),
        ({"dataoffsets": (32, 64)}, "expected 1 segments"),
    ],
)
def test_ndpi_rejects_unsafe_segments_before_decode(tmp_path, monkeypatch, change, message):
    path = write_ndpi(tmp_path / "strip.ndpi", np.ones((8, 16), np.uint16))
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0]
        validate_ndpi_segments(page)
        for name, value in change.items():
            monkeypatch.setattr(page, name, value)
        with pytest.raises(ValueError, match=message):
            validate_ndpi_segments(page)


@pytest.mark.parametrize("mono", [False, True])
def test_ndpi_jpegxr_capture_mode_with_identical_ycbcr_tags(tmp_path, mono):
    # Some fluorescence scans declare the same YCbCr tags as color scans
    # while the JPEG XR stream is a single 16-bit channel. tifffile uses
    # CaptureMode to correct logical attributes without rewriting the tags.
    path = tmp_path / "xr.ndpi"
    if mono:
        pixels = np.arange(96 * 96, dtype=np.uint16).reshape(96, 96) * 6
    else:
        pixels = np.random.default_rng(22).integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    tifffile.imwrite(
        path, iter([imagecodecs.jpegxr_encode(pixels, level=1.0)]),
        shape=(96, 96, 3), dtype="uint8", tile=(96, 96), compression=22610,
        photometric="rgb", metadata=None, byteorder="<",
        extratags=[
            (271, "s", 0, "Hamamatsu", False),
            (530, "H", 2, (1, 1), False),
            (65420, "I", 1, 1, False),
            (65421, "f", 1, 20, False),
            (65441, "I", 1, 17 if mono else 0, False),
        ],
    )
    with tifffile.TiffFile(path, mode="r+", is_ndpi=False) as tiff:
        tiff.pages[0].tags[262].overwrite(6)
    promote_ndpi(path)
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0]
        assert page.tags.valueof(277) == 3 and page.tags.valueof(262) == 6
        validate_ndpi_segments(page)
        region = TiffPlaneReader(page).read_region(37, 88, 4, 65)
        assert region.dtype == pixels.dtype
        np.testing.assert_array_equal(region, pixels[37:88, 4:65])
