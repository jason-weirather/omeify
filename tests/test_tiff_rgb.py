"""Generic RGB TIFF calibration, regional decoding, and normalized conversion."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
import tifffile
from click.testing import CliRunner

from omeify import PixelSize, convert, open_image
from omeify.cli import main
from omeify.io import OMETiffReader, OMEZarrReader, TiffRGBReader
from omeify.io.tiff import TiffPlaneReader
from omeify.reports import validate_report

_OME_NS = "{http://www.openmicroscopy.org/Schemas/OME/2016-06}"
_VENDOR_DESCRIPTION = (
    "97x65 (32x32) JPEG/RGB Q=80|MPP = 0.178364|"
    "3dh_PixelSizeX = 0.178364|3dh_PixelSizeY = 0.178364|"
    "3dh_ScannerHardwareID = PRIVATE_SCANNER_SENTINEL"
)
_VENDOR_RESOLUTION = (4294967295, 76606)


def _pixels() -> np.ndarray:
    colors = np.array([
        [(255, 255, 255), (92, 58, 148), (219, 177, 198)],
        [(20, 20, 20), (42, 158, 204), (240, 80, 50)],
    ], dtype=np.uint8)
    return np.pad(colors.repeat(32, axis=0).repeat(32, axis=1),
                  ((0, 1), (0, 1), (0, 0)), mode="edge")


def _write_rgb(path: Path, *, pixels=None, **options) -> np.ndarray:
    data = _pixels() if pixels is None else pixels
    settings = dict(
        bigtiff=True, byteorder="<", photometric="rgb", planarconfig="contig",
        tile=(32, 32), metadata=None, resolution=(20000, 25000),
        resolutionunit="CENTIMETER",
    )
    settings.update(options)
    tifffile.imwrite(path, data, **settings)
    return data


def _remove_tag(path: Path, name: str) -> None:
    # Preserve raster bytes and the IFD layout while constructing a missing-tag fixture.
    with tifffile.TiffFile(path) as tiff:
        tag = tiff.pages[0].tags[name]
        offset, replacement = tag.offset, 65000 + tag.code
    with path.open("r+b") as stream:
        stream.seek(offset)
        stream.write(replacement.to_bytes(2, "little"))


def _xml_pixels(tiff: tifffile.TiffFile):
    return ElementTree.fromstring(tiff.ome_metadata).find(f"{_OME_NS}Image/{_OME_NS}Pixels")


@pytest.mark.parametrize("bigtiff,unit,resolution,expected", [
    (True, "CENTIMETER", (20000, 25000), (0.5, 0.4)),
    (False, "INCH", (50800, 63500), (0.5, 0.4)),
    (True, "INCH", (300, 600), (84.6667, 42.3333)),
])
def test_standard_tiff_units_and_anisotropic_pixels(tmp_path, bigtiff, unit, resolution, expected):
    source = tmp_path / "ordinary.data"  # Reader choice is explicit, not extension based.
    data = _write_rgb(source, bigtiff=bigtiff, resolutionunit=unit, resolution=resolution)
    with open_image(source, input_format="tiff", require_image_type="rgb") as image:
        assert image.input_format == "tiff"
        assert image.axes == "YXS" and image.shape == data.shape
        assert image.image_type == "rgb" and image.channel_count == 1
        assert image.sample_count == 3 and image.channel_names == ("RGB",)
        assert image.pixel_size == PixelSize(*expected, "µm")
        np.testing.assert_array_equal(image.read_region(29, 39, 27, 44), data[29:39, 27:44])


def test_jpeg_bigtiff_uses_tags_not_description_and_keeps_regional_decoding(tmp_path, monkeypatch):
    source = tmp_path / "extended.tif"
    original_colors = _write_rgb(
        source, description=_VENDOR_DESCRIPTION,
        resolution=(_VENDOR_RESOLUTION, _VENDOR_RESOLUTION), compression="jpeg",
        compressionargs={"level": 80, "outcolorspace": "YCBCR"}, subsampling=(2, 1),
    )
    with tifffile.TiffFile(source) as tiff:
        assert tiff.is_bigtiff and not tiff.is_ome
        assert int(tiff.pages[0].photometric) == 6
        expected = tiff.pages[0].asarray()
    original_file = source.read_bytes()
    decoded = []
    decode_segment = TiffPlaneReader._decode_segment

    def track_segment(plane, *args, **kwargs):
        decoded.append(plane.page.offset)
        return decode_segment(plane, *args, **kwargs)

    monkeypatch.setattr(TiffPlaneReader, "_decode_segment", track_segment)
    with open_image(source, require_image_type="rgb") as image:
        assert not decoded, "Opening and describing the image must not decode pixels"
        assert image.pixel_size == PixelSize(0.178362, 0.178362, "µm")
        patch = image.read_region(10, 20, 40, 50)
        assert len(decoded) == 1, "A rectangle inside one tile needs only that tile"
        np.testing.assert_array_equal(patch, expected[10:20, 40:50])
        np.testing.assert_allclose(patch[5, 5], original_colors[15, 45], atol=8, rtol=0)
        white = image.read_region(10, 20, 10, 20)
        np.testing.assert_allclose(white[5, 5], (255, 255, 255), atol=5, rtol=0)
    assert source.read_bytes() == original_file

    target = tmp_path / "normalized.ome.tiff"
    report = convert(source, target, require_image_type="rgb", compression="Deflate",
                     tile_size=32, pyramid_levels=1, max_workers=1)
    validate_report(report, "conversion_report.schema.json")
    assert report["input_file"]["pixel_size"] == [0.178362, 0.178362, "µm"]
    assert report["image"]["pixel_size"] == [0.178362, 0.178362, "µm"]
    assert report["input_file"]["calibration"] == {
        "source": "tiff_resolution",
        "tiff_resolution": {
            "XResolution": list(_VENDOR_RESOLUTION),
            "YResolution": list(_VENDOR_RESOLUTION),
            "ResolutionUnit": 3,
        },
        "effective_pixel_size": [0.178362, 0.178362, "µm"],
    }
    assert report["miti_header"]["is_valid"]
    with tifffile.TiffFile(target) as tiff:
        assert tiff.is_ome and tiff.is_bigtiff and len(tiff.pages) == 1
        assert len(tiff.series[0].levels) == 2
        np.testing.assert_array_equal(tiff.asarray(), expected)
        pixels = _xml_pixels(tiff)
        assert float(pixels.attrib["PhysicalSizeX"]) == 0.178362
        assert pixels.attrib["PhysicalSizeXUnit"] == pixels.attrib["PhysicalSizeYUnit"] == "µm"
        assert pixels.attrib["Interleaved"] == "true"
        assert pixels.attrib["SizeC"] == "3"
        channels = pixels.findall(f"{_OME_NS}Channel")
        assert len(channels) == 1 and channels[0].attrib["SamplesPerPixel"] == "3"
        reduced = tiff.series[0].levels[1].asarray()
        for y, x in ((0, 0), (15, 15), (16, 16), (32, 48)):
            block = expected[2*y:2*y+2, 2*x:2*x+2]
            np.testing.assert_array_equal(reduced[y, x], np.rint(block.mean(axis=(0, 1))))
        assert "PRIVATE_SCANNER_SENTINEL" not in tiff.ome_metadata
        for index, level in enumerate(tiff.series[0].levels):
            page = level.pages[0]
            assert int(page.tags["ResolutionUnit"].value) == 3
            x_num, x_den = page.tags["XResolution"].value
            y_num, y_den = page.tags["YResolution"].value
            # TIFF rational encoding uses the writer's 10-ppm tolerance; OME XML is exact above.
            assert 10000 / (x_num / x_den) == pytest.approx(0.178362 * 2**index, rel=1e-5)
            assert 10000 / (y_num / y_den) == pytest.approx(0.178362 * 2**index, rel=1e-5)
    assert source.read_bytes() == original_file


@pytest.mark.parametrize("overridden", [False, True])
def test_cli_calibration_selection_and_rgb_output_defaults(tmp_path, overridden):
    source, target, report_path = (tmp_path / name for name in (
        "input.tif", "output.ome.tif", "conversion.json",
    ))
    _write_rgb(source, resolution=(_VENDOR_RESOLUTION, _VENDOR_RESOLUTION))
    args = ["convert", str(source), "--require-image-type", "rgb", "-o", str(target),
            "--output-json", str(report_path), "--no-overwrite"]
    expected = PixelSize(0.178362, 0.178362, "µm")
    if overridden:
        args += ["--pixel-size-x", "178.364", "--pixel-size-y", "200",
                 "--pixel-size-unit", "nm", "--compression", "Deflate"]
        expected = PixelSize(0.178364, 0.2, "µm")
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    report = json.loads(report_path.read_text())
    validate_report(report, "conversion_report.schema.json")
    assert report["options"]["input_format"] == "tiff"
    assert report["image"]["pixel_size"] == list(expected.to_tuple())
    assert report["input_file"]["calibration"] == {
        "source": "explicit_override" if overridden else "tiff_resolution",
        "tiff_resolution": {
            "XResolution": list(_VENDOR_RESOLUTION),
            "YResolution": list(_VENDOR_RESOLUTION),
            "ResolutionUnit": 3,
        },
        "effective_pixel_size": list(expected.to_tuple()),
    }
    assert report["options"]["pixel_size_override"] == (
        [178.364, 200.0, "nm"] if overridden else None
    )
    with OMETiffReader(target) as image:
        assert image.pixel_size == expected
    with tifffile.TiffFile(target) as tiff:
        assert tiff.pages[0].tilewidth == 512
        if not overridden:
            assert int(tiff.pages[0].compression) == 7
            assert tuple(tiff.pages[0].tags["YCbCrSubSampling"].value) == (2, 1)


@pytest.mark.parametrize("problem", [
    "no_x", "no_y", "no_unit", "unitless", "invalid_unit", "zero_x",
    "zero_denominator", "ascii_unit", "float_unit",
])
def test_unusable_tiff_calibration_requires_an_override(tmp_path, problem):
    source = tmp_path / "uncalibrated.tif"
    data = _write_rgb(source, description=_VENDOR_DESCRIPTION)
    if problem.startswith("no_"):
        _remove_tag(source, {"no_x": "XResolution", "no_y": "YResolution",
                             "no_unit": "ResolutionUnit"}[problem])
    elif problem in {"ascii_unit", "float_unit"}:
        with tifffile.TiffFile(source) as tiff:
            offset = tiff.pages[0].tags["ResolutionUnit"].offset
        # A real malformed BigTIFF entry: ASCII/FLOAT cannot be coerced into a SHORT unit.
        dtype, count, value = ((2, 2, b"3\0") if problem == "ascii_unit"
                               else (11, 1, struct.pack("<f", 3.5)))
        with source.open("r+b") as stream:
            stream.seek(offset)
            stream.write(struct.pack("<HHQ8s", 296, dtype, count, value))
    else:
        with tifffile.TiffFile(source, mode="r+") as tiff:
            if problem in {"zero_x", "zero_denominator"}:
                value = (0, 1) if problem == "zero_x" else (1, 0)
                tiff.pages[0].tags["XResolution"].overwrite(value)
            else:
                tiff.pages[0].tags["ResolutionUnit"].overwrite(1 if problem == "unitless" else 99)
    with open_image(source) as image:
        assert image.pixel_size is None
    target = tmp_path / "existing.ome.tif"
    target.write_bytes(b"KEEP EXISTING OUTPUT")
    with pytest.raises(ValueError, match="pixel size|calibration"):
        convert(source, target, input_format="tiff")
    assert target.read_bytes() == b"KEEP EXISTING OUTPUT"
    report = convert(source, target, input_format="tiff", pixel_size=PixelSize(0.5, 0.7, "µm"),
                     compression="Deflate", tile_size=32, pyramid_levels=0, max_workers=1)
    assert report["input_file"]["pixel_size"] is None
    calibration = report["input_file"]["calibration"]
    assert calibration["source"] == "explicit_override"
    assert calibration["effective_pixel_size"] == [0.5, 0.7, "µm"]
    if problem in {"ascii_unit", "float_unit"}:
        assert calibration["tiff_resolution"]["ResolutionUnit"] is None
    assert "PRIVATE_SCANNER_SENTINEL" not in json.dumps(calibration)
    with OMETiffReader(target) as image:
        assert image.pixel_size == PixelSize(0.5, 0.7, "µm")
        np.testing.assert_array_equal(image.asarray(), data)


@pytest.mark.parametrize("flag", ["--pixel-size-x", "--pixel-size-y"])
def test_cli_requires_both_override_axes(tmp_path, flag):
    source, target = tmp_path / "source.tif", tmp_path / "output.ome.tif"
    _write_rgb(source)
    result = CliRunner().invoke(main, ["convert", str(source), "--input-format", "tiff",
                                       "-o", str(target), flag, "0.5"])
    assert result.exit_code != 0 and "must be supplied together" in result.output
    assert not target.exists()


@pytest.mark.parametrize("layout", [
    "scalar", "rgba", "uint16", "planar", "orientation", "ycbcr", "multiple",
])
def test_rgb_requirements_and_strict_reader_layouts(tmp_path, layout):
    source, target = tmp_path / "source.tif", tmp_path / "output.ome.tif"
    data = _pixels()
    if layout == "scalar":
        _write_rgb(source, pixels=data[..., 0], photometric="minisblack")
    elif layout == "rgba":
        _write_rgb(source, pixels=np.dstack((data, data[..., 0])), extrasamples="unassalpha")
    elif layout == "uint16":
        _write_rgb(source, pixels=data.astype(np.uint16))
    elif layout == "planar":
        _write_rgb(source, pixels=np.moveaxis(data, -1, 0), planarconfig="separate")
    elif layout == "orientation":
        _write_rgb(source, extratags=[(274, "H", 1, 6, False)])
    elif layout == "ycbcr":
        _write_rgb(source)
        with tifffile.TiffFile(source, mode="r+") as tiff:
            tiff.pages[0].tags["PhotometricInterpretation"].overwrite(6)
    else:
        _write_rgb(source)
        with tifffile.TiffWriter(source, append=True) as writer:
            writer.write(data, photometric="rgb", metadata=None)
    with pytest.raises((ValueError, TypeError)), TiffRGBReader(source):
        pass
    if layout == "multiple":
        # Independent pages are valid TIFF images under the general format.
        with open_image(source, series=1, require_image_type="rgb") as image:
            np.testing.assert_array_equal(image.asarray(), data)
        return
    target.write_bytes(b"KEEP")
    with pytest.raises((ValueError, TypeError), match="Plain TIFF|RGB|multichannel"):
        convert(source, target, input_format="tiff", require_image_type="rgb",
                pixel_size=PixelSize(1, 1, "µm"))
    assert target.read_bytes() == b"KEEP"


def test_generic_rgb_can_use_shared_zarr_output(tmp_path):
    source, target = tmp_path / "source.tif", tmp_path / "output.ome.zarr"
    data = _write_rgb(source)
    report = convert(source, target, input_format="tiff", output_format="ome_zarr",
                     pixel_size=PixelSize(500, 700, "nm"), tile_size=32, pyramid_levels=1)
    validate_report(report, "conversion_report.schema.json")
    assert report["options"]["input_format"] == "tiff"
    with OMEZarrReader(target) as image:
        assert image.pixel_size == PixelSize(0.5, 0.7, "µm")
        np.testing.assert_array_equal(image.asarray(), data)


def test_stripped_rgb_uses_the_same_explicit_format(tmp_path):
    source = tmp_path / "stripped.tif"
    data = _write_rgb(source, bigtiff=False, tile=None, rowsperstrip=8)
    with open_image(source, input_format="tiff") as image:
        np.testing.assert_array_equal(image.read_region(6, 12, 5, 19), data[6:12, 5:19])
        assert image.pixel_size == PixelSize(0.5, 0.4, "µm")


def test_tiff_rgb_requires_series_zero(tmp_path):
    source = tmp_path / "one-image.tif"
    _write_rgb(source)
    with (
        pytest.raises((IndexError, ValueError), match="series|Series"),
        TiffRGBReader(source, series=1),
    ):
        pass


def test_tiff_supports_linked_rgb_pyramid_while_strict_reader_rejects(tmp_path):
    source = tmp_path / "subimages.tif"
    data = _pixels()
    with tifffile.TiffWriter(source, bigtiff=True) as writer:
        writer.write(data, photometric="rgb", tile=(32, 32), metadata=None,
                     resolution=(20000, 25000), resolutionunit="CENTIMETER", subifds=1)
        writer.write(data[::2, ::2], photometric="rgb", tile=(32, 32), metadata=None,
                     subfiletype=1)
    with pytest.raises(ValueError, match="SubIFD"), TiffRGBReader(source):
        pass
    with open_image(source, input_format="tiff", require_image_type="rgb") as image:
        assert len(image.levels) == 2
        np.testing.assert_array_equal(image.asarray(level=1), data[::2, ::2])


def test_tiff_calibration_reports_the_first_usable_channel_tags(tmp_path):
    source = tmp_path / "channels.tif"
    data = np.arange(3 * 12 * 17, dtype="uint16").reshape(3, 12, 17)
    tifffile.imwrite(source, data, photometric="minisblack", metadata={"axes": "CYX"},
                     resolution=(20000, 25000), resolutionunit="CENTIMETER")
    with tifffile.TiffFile(source, mode="r+") as tiff:
        tiff.pages[0].tags["ResolutionUnit"].overwrite(1)
    report = convert(source, tmp_path / "channels.ome.tif", require_image_type="multichannel",
                     tile_size=32, pyramid_levels=0)
    assert report["input_file"]["calibration"]["tiff_resolution"] == {
        "XResolution": [20000, 1], "YResolution": [25000, 1], "ResolutionUnit": 3,
    }
    assert report["input_file"]["pixel_size"] == [0.5, 0.4, "µm"]
