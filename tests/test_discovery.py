"""One consumer contract for logical images, plane navigation and conversion."""
import json

import numpy as np
import pytest
import tifffile
from click.testing import CliRunner
from czi_fixture import write_czi
from ndpi_helpers import write_ndpi, write_set
from zarr_fixture import fixture

import omeify
from omeify.cli import main
from omeify.io.tiff import TiffPlaneReader


def _example(path, profile, pixels):
    rgb = pixels.shape[-1] == 3
    if profile == "ndpi":
        write_ndpi(path, pixels)
    elif profile == "ndpis":
        members = [
            write_ndpi(path.with_name(f"{i}.ndpi"), channel, name=f"Marker {i}")
            for i, channel in enumerate(pixels)
        ]
        write_set(path, *members)
    elif profile == "czi":
        write_czi(path, pixels, axes="YXS" if rgb else "CYX")
    elif profile == "ome_zarr":
        fixture(path, data=pixels, levels=1)
    else:
        with tifffile.TiffWriter(path, ome=profile == "ome_tiff") as writer:
            qpi = profile == "qptiff"
            for i, page in enumerate(pixels if qpi and not rgb else [pixels]):
                description = None
                if qpi:
                    description = (
                        "<PerkinElmer-QPI-ImageDescription>"
                        f"<Name>Signal {i}</Name><PixelSizeMicrons>0.5</PixelSizeMicrons>"
                        "</PerkinElmer-QPI-ImageDescription>"
                    )
                if profile == "svs":
                    description = "Aperio Image Library v10|MPP = 0.5"
                writer.write(
                    page, tile=(16, 16), photometric="rgb" if rgb else "minisblack",
                    description=description, software="PerkinElmer-QPI" if qpi else False,
                    metadata=({"axes": "YXS" if rgb else "CYX", "PhysicalSizeX": .5,
                               "PhysicalSizeY": .5} if profile == "ome_tiff" else None),
                    resolution=(20000, 20000), resolutionunit="CENTIMETER",
                )


@pytest.mark.parametrize(("profile", "rgb"), [
    ("czi", True), ("czi", False), ("ndpi", True), ("ndpis", False),
    ("svs", True), ("qptiff", True), ("qptiff", False),
    ("ome_tiff", True), ("ome_tiff", False), ("ome_zarr", False), ("tiff", True),
])
def test_one_consumer_across_formats(tmp_path, profile, rgb):
    path = tmp_path / "sample"
    pixels = np.arange(32 * 48 * 3, dtype="uint8").reshape((32, 48, 3) if rgb else (3, 32, 48))
    _example(path, profile, pixels)
    source = omeify.describe_source(path)
    info = source.images[0]
    assert not source.unavailable
    assert info.input_format == profile
    assert info.image_type == ("rgb" if rgb else "multichannel")
    assert len(info.channel_names) == (1 if rgb else 3)
    assert info.axes == ("YXS" if rgb else "CYX")
    expected = pixels[2:9, 3:15] if rgb else pixels[:, 2:9, 3:15]
    with omeify.open_image(path) as image, omeify.open_dataset(path) as dataset:
        assert image.input_format == dataset.input_format == info.input_format
        assert image.cache_info() is not None
        assert source.backing_paths == image.backing_paths
        with dataset.plane() as plane:
            for reader in (image, plane):
                assert info.shape == reader.shape
                assert info.channel_names == reader.channel_names
                assert info.pixel_size == reader.pixel_size
                assert info.levels == reader.levels
                np.testing.assert_array_equal(reader.read_region(2, 9, 3, 15), expected)
    cli = CliRunner().invoke(main, ["inspect", str(path), "--images", "--json"])
    assert cli.exit_code == 0, cli.output
    assert json.loads(cli.stdout) == source.to_dict()

    output = tmp_path / "result.ome.tiff"
    cli = CliRunner().invoke(main, [
        "convert", str(path), "-o", str(output), "--compression", "deflate",
        "--pyramid-levels", "0", "--tile-size", "16", "--output-json", "-",
    ])
    assert cli.exit_code == 0, cli.output
    report = json.loads(cli.stdout)
    assert report["options"]["input_format"] == profile
    assert report["input_file"]["image_type"] == info.image_type
    with omeify.open_image(output) as reread:
        assert reread.image_type == info.image_type
        assert reread.channel_names == info.channel_names
        np.testing.assert_array_equal(reread.asarray(), pixels)


def test_inspection_and_cli_protect_every_member(tmp_path, monkeypatch):
    path = tmp_path / "panel"
    _example(path, "ndpis", np.zeros((3, 16, 16), dtype="uint16"))
    member = tmp_path / "1.ndpi"
    before = member.read_bytes()

    def unexpected_decode(*args, **kwargs):
        pytest.fail("Discovery read pixels")

    monkeypatch.setattr(TiffPlaneReader, "_load_segment", unexpected_decode)
    assert len(omeify.describe_source(path).backing_paths) == 4
    for command in (["inspect"], ["inspect", "--images"], ["convert"]):
        cli = CliRunner().invoke(main, [*command, str(path), "-o", str(member)])
        assert cli.exit_code != 0
        assert member.read_bytes() == before


def test_scene_ordinals_and_plane_selectors(tmp_path):
    path = tmp_path / "image.czi"
    pixels = np.arange(2 * 3 * 16 * 24, dtype="uint16").reshape(2, 3, 16, 24)
    write_czi(path, {4: pixels, 7: pixels + 9}, axes="TZYX")
    source = omeify.describe_source(path)
    assert [info.name for info in source.images] == ["Scene 4", "Scene 7"]
    info = source.images[1]
    assert info.t.size == 2 and info.z.size == 3
    cli = CliRunner().invoke(main, ["inspect", str(path), "--images", "--series", "1", "--json"])
    assert cli.exit_code == 0, cli.output
    assert json.loads(cli.stdout)["images"] == [source.to_dict()["images"][1]]
    with pytest.raises(ValueError), omeify.open_image(path, series=info.series):
        pass
    with omeify.open_image(path, series=info.series, z=2, t=1) as image:
        np.testing.assert_array_equal(image.asarray(), pixels[1, 2] + 9)


def test_mixed_layout_inventory_keeps_original_indices(tmp_path):
    path = tmp_path / "sample.tif"
    with tifffile.TiffWriter(path) as writer:
        for kind in ("minisblack", "miniswhite", "minisblack"):
            writer.write(np.zeros((16, 16), dtype="uint8"), photometric=kind, metadata=None)
    source = omeify.describe_source(path)
    assert [info.series for info in source.images] == [0, 2]
    assert source.to_dict()["unavailable"][0]["series"] == 1
    with pytest.raises(ValueError, match="MINISBLACK"):
        omeify.describe_source(path, series=1)


def test_plain_channels_crop_extract_and_mutation(tmp_path):
    path = tmp_path / "channels.tif"
    pixels = np.arange(3 * 32 * 48, dtype="uint8").reshape(3, 32, 48)
    options = dict(
        metadata={"axes": "CYX"}, photometric="minisblack",
        resolution=(20000, 20000), resolutionunit="CENTIMETER",
    )
    tifffile.imwrite(path, pixels, **options)
    rgb = tmp_path / "color.ome.tif"
    report = omeify.extract_rgb(
        path, rgb, red=2, green=1, blue=0, tile_size=16, pyramid_levels=0,
    )
    assert report["input_format"] == "tiff"
    with omeify.open_image(rgb) as image:
        np.testing.assert_array_equal(image.asarray(), pixels[::-1].transpose(1, 2, 0))

    target = tmp_path / "region.ome.tif"
    omeify.crop(path, target, bounds=(2, 3, 14, 16), tile_size=16, pyramid_levels=0)
    with omeify.open_image(target) as image:
        np.testing.assert_array_equal(image.asarray(), pixels[:, 3:16, 2:14])

    tifffile.imwrite(path, pixels.astype("float32"), **options)
    report = omeify.mutate(
        path, tmp_path / "reduced.ome.tif", float32_mantissa_bits=12, tile_size=16,
        pyramid_levels=0,
    )
    assert report["options"]["input_format"] == "tiff"
