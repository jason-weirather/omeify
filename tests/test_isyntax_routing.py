"""Public access, discovery and structural inspection for local Philips slides."""
import json

import pytest
import tifffile
from click.testing import CliRunner
from isyntax_fixture import write_isyntax

import omeify
from omeify.cli import main
from omeify.io.resolution import resolve_input_format


@pytest.fixture
def slide(tmp_path, monkeypatch):
    # Deliberately misleading suffix. The fixture contains no decodable wavelets.
    def unexpected_decode(*args, **kwargs):
        pytest.fail("Metadata discovery must not open the native decoder")

    monkeypatch.setattr("omeify.io.isyntax._Decoder", unexpected_decode)
    return write_isyntax(tmp_path / "slide.tif")


def test_signature_controls_detection(slide, tmp_path):
    assert resolve_input_format(slide) == "isyntax"
    # An explicit family bypasses detection. The decoder validates on open.
    with pytest.raises(tifffile.TiffFileError), omeify.open_image(slide, input_format="qptiff"):
        pass
    other = tmp_path / "slide.isyntax"
    tifffile.imwrite(other, shape=(8, 8), dtype="uint8", metadata=None)
    assert resolve_input_format(other) == "tiff"
    other.write_bytes(b"<?xml version='1.0'?><other/>")
    with pytest.raises(ValueError, match="Unrecognized image"):
        resolve_input_format(other)


def test_isyntax_discovery_matches_reader_and_dataset(slide):
    source = omeify.describe_source(slide)
    assert not source.unavailable
    assert source.backing_paths == (slide,)
    (info,) = source.images
    assert (info.series, info.input_format, info.image_type) == (0, "isyntax", "rgb")
    assert info.axes == "YXS" and info.shape == (1024, 1536, 3)
    assert info.channel_names == ("RGB",) and info.dtype.name == "uint8"
    assert info.pixel_size == omeify.PixelSize(0.25, 0.5, "µm")
    assert len(info.levels) == 3
    assert info.t is info.z is info.focus_offsets_nm is None
    with (
        omeify.open_image(slide) as image,
        omeify.open_dataset(slide, input_format="isyntax") as dataset,
        dataset.plane() as plane,
    ):
        assert image.levels == plane.levels == info.levels
        assert image.pixel_size == plane.pixel_size == info.pixel_size
        assert image.channel_names == plane.channel_names == info.channel_names
        assert image.inspect().report == omeify.IsyntaxInspector(slide).report
        with dataset.plane(native_level=1) as coarse:
            assert coarse.shape == info.levels[1].shape
        with pytest.raises(ValueError, match="no z axis"):
            dataset.plane(z=0)

    runner = CliRunner()
    for options in ([], ["--input-format", "isyntax", "--series", "0"]):
        result = runner.invoke(main, ["inspect", str(slide), "--images", "--json", *options])
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout) == source.to_dict()


def test_isyntax_diagnostics_and_output_safety(slide, tmp_path):
    runner = CliRunner()
    output = tmp_path / "slide.json"
    result = runner.invoke(main, [
        "inspect", str(slide), "--input-format", "isyntax", "--detail", "3", "--max-text-length", "0",
        "--json", "-o", str(output),
    ])
    assert result.exit_code == 0, result.output
    expected = omeify.IsyntaxInspector(slide, detail=3, max_text_length=None)
    assert json.loads(output.read_text()) == expected.report
    before = slide.read_bytes()
    for options in ([], ["--images"]):
        result = runner.invoke(main, ["inspect", str(slide), *options, "-o", str(slide)])
        assert result.exit_code != 0
        assert slide.read_bytes() == before


@pytest.mark.parametrize("options", [
    ["--show-miti"], ["--series", "0"], ["--z-index", "0"], ["--t-index", "0"],
    ["--group", "1"], ["--image-type", "multichannel"], ["--intrinsic-only"],
])
def test_isyntax_diagnostics_reject_inapplicable_options(slide, options):
    result = CliRunner().invoke(main, ["inspect", str(slide), *options])
    assert result.exit_code != 0
    assert "--show-miti" in result.output or "iSyntax inspection" in result.output


@pytest.mark.parametrize("opener", [omeify.open_image, omeify.open_dataset])
def test_isyntax_is_a_single_local_rgb_series(slide, opener):
    with pytest.raises(ValueError, match="local|Remote"):
        opener("s3://bucket/file", input_format="isyntax")
    for options in ({"group": "0"}, {"image_type": "label"}, {"channel_name_field": "name"}):
        with pytest.raises(ValueError):
            opener(slide, **options)
    with pytest.raises(IndexError), opener(slide, series=1):
        pass


def test_isyntax_rejects_plane_selectors(slide):
    for axis in ("z", "t"):
        with pytest.raises(ValueError, match="Z/T selection"):
            omeify.open_image(slide, input_format="isyntax", **{axis: 0})
