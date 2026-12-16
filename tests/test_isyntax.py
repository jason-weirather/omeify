"""Reader integrity, calibration, regional caching and end-to-end iSyntax export."""
from __future__ import annotations

import base64
import struct

import numpy as np
import pytest
from isyntax_fixture import write_isyntax
from isyntax_native_fixture import write_native_isyntax

import omeify
from omeify.io import IsyntaxReader
from omeify.io.isyntax_header import read_header


@pytest.fixture
def slide(tmp_path):
    return write_native_isyntax(tmp_path / "a slide.isyntax")


@pytest.mark.parametrize("fmt,suffix", [("ome_tiff", "tif"), ("ome_zarr", "zarr")])
def test_lossless_workflow(slide, tmp_path, fmt, suffix):
    output = tmp_path / f"full.ome.{suffix}"
    options = {"compression": "Deflate"} if fmt == "ome_tiff" else {}
    report = omeify.convert(slide, output, output_format=fmt, tile_size=128,
                            pyramid_levels=1, **options)
    assert report["options"]["input_format"] == "isyntax"
    assert report["input_file"]["byte_order"] == "not_applicable"
    expected = np.zeros((482, 982, 3), dtype=np.uint8)
    expected[:, 503:] = 255
    with omeify.open_image(output) as image:
        assert len(image.levels) == 2
        assert image.pixel_size == omeify.PixelSize(0.25, 0.5, "µm")
        np.testing.assert_array_equal(image.asarray(), expected)

    region = tmp_path / f"region.ome.{suffix}"
    omeify.crop(slide, region, bounds=(477, 216, 564, 275), input_format="isyntax",
                output_format=fmt, pyramid_levels=0, **options)
    with omeify.open_image(region) as image:
        np.testing.assert_array_equal(image.asarray(), expected[216:275, 477:564])


def test_cache_lifetime_geometry_and_failed_worker(slide):
    with IsyntaxReader(slide, cache_bytes=256*256*3) as image:
        assert image._source._decoder is None
        assert image.read_region(2, 2, 3, 7).shape == (0, 4, 3)
        assert image._source._decoder is None
        with image.at_level(1) as reduced:
            assert reduced.transform.offset_yx == (0.5, 0.5)
            assert reduced.transform.native_shape_yx == (482, 982)
        with image.resample(scale=0.5) as view:
            assert view.shape == (241, 491, 3)
            assert view.read_region(0, 5, 0, 12).shape == (5, 12, 3)
        image.clear_cache()
        np.testing.assert_array_equal(image.read_region(1, 9, 1, 9), 0)
        process = image._source._decoder.process
        hits = image.cache_info()["hits"]
        np.testing.assert_array_equal(image.read_region(2, 8, 3, 7), 0)
        assert image.cache_info()["hits"] == hits + 1
        assert 0 < image.cache_info()["resident_bytes"] <= 256*256*3
        image.clear_cache()
        assert process.poll() is not None
        assert image.cache_info()["resident_bytes"] == 0
        np.testing.assert_array_equal(image.read_region(1, 9, 1, 9), 0)
        process = image._source._decoder.process
        process.kill()
        process.wait(timeout=10)
        with pytest.raises(OSError):
            image.read_region(0, 10, 600, 610)
        np.testing.assert_array_equal(image.read_region(0, 10, 600, 610), 255)
        last_process = image._source._decoder.process
    assert last_process.poll() is not None


def test_truncation_never_returns_fabricated_pixels(slide):
    # Keep the entire header and index, omit all code blocks.
    slide.write_bytes(slide.read_bytes()[:-144])
    with omeify.open_image(slide) as image:
        assert image.inspect().report["series"]
        with pytest.raises(OSError, match="truncated"):
            image.read_region(0, 2, 0, 2)
        assert image.cache_info()["entries"] == 0


def test_missing_calibration_keeps_pixel_reads(slide, tmp_path):
    # Keep the fixture's absolute seek offsets intact.
    slide.write_bytes(slide.read_bytes().replace(b">0.25<", b">0.00<"))
    with omeify.open_image(slide) as image:
        assert image.pixel_size is None
        assert all(level.pixel_size is None for level in image.levels)
        assert image.inspect().report["diagnostics"]
        np.testing.assert_array_equal(image.read_region(0, 2, 0, 2), 0)
    output = tmp_path / "out.ome.tif"
    with pytest.raises(ValueError, match="pixel|physical"):
        omeify.convert(slide, output)
    override = omeify.PixelSize(.2, .4, "µm")
    omeify.convert(slide, output, pixel_size=override, pyramid_levels=0)
    with omeify.open_image(output) as image:
        assert image.pixel_size == override


@pytest.mark.parametrize("data,match", [
    (b'<DataObject ObjectType="DPUfsImport"/>', "terminator"),
    (b'<DataObject ObjectType="DPUfsImport">\x04', "XML"),
    (b'<!DOCTYPE DataObject><DataObject ObjectType="DPUfsImport"/>\x04', "DOCTYPE"),
    (b"<Other/>\x04", "DPUfsImport"),
])
def test_invalid_xml(tmp_path, data, match):
    path = tmp_path / "broken.isyntax"
    path.write_bytes(data)
    with pytest.raises(ValueError, match=match):
        read_header(path)


@pytest.mark.parametrize("before,after", [
    (b">16<", b">22<"), (b">0 1 2<", b">0 1 3<"),
    (b">0 2 254<", b">0 0 254<"), (b">11 1 1588<", b">11 1 20<"),
    (b">MACROIMAGE<", b">WSI<"),
])
def test_unsupported_geometry_preserves_diagnostics(tmp_path, before, after):
    path = write_isyntax(tmp_path / "unsupported.isyntax")
    path.write_bytes(path.read_bytes().replace(before, after))
    report = omeify.IsyntaxInspector(path, detail=2).report
    assert report["scanned_images"] and report["diagnostics"] and not report["series"]
    with pytest.raises(ValueError), omeify.open_image(path):
        pass


def test_icc_alignment_does_not_supply_missing_tag_data(tmp_path):
    path = write_isyntax(tmp_path / "profile.isyntax")
    template = path.read_bytes()
    # One tag ending at byte 154, with declared padded profile length 156.
    profile = bytearray(154)
    profile[:4] = (156).to_bytes(4, "big")
    profile[36:40] = b"acsp"
    profile[128:144] = struct.pack(">I4sII", 1, b"test", 144, 10)
    for payload in (profile, profile[:-1]):
        field = b'<Attribute Name="DICOM_ICCPROFILE">' + base64.b64encode(payload) + b"</Attribute>"
        path.write_bytes(template.replace(b">WSI</Attribute>", b">WSI</Attribute>" + field))
        with omeify.open_image(path) as image:
            assert image.inspect().report["scanned_images"][0]["icc_bytes"] == len(payload)
            assert image.icc_profile == (profile + bytes(2) if len(payload) == 154 else payload)
