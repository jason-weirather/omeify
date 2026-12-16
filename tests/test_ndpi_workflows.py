"""Real writer and CLI coverage for single NDPI files and ordered image sets."""

import json

import numpy as np
import pytest
import tifffile
import zarr
from click.testing import CliRunner
from ndpi_helpers import write_ndpi, write_set

from omeify import convert
from omeify.cli import main
from omeify.reports import validate_report


def _write_channels(tmp_path, pixels, names):
    # Deliberately differ from both lexical file order and source directory contents.
    members = [
        write_ndpi(tmp_path / f"plane-{len(names)-i}.ndpi", band, name=name)
        for i, (band, name) in enumerate(zip(pixels, names, strict=True))
    ]
    write_ndpi(tmp_path / "other.ndpi", pixels[0], name="Unrelated")
    return write_set(tmp_path / "set.ndpis", *members), members


def _run_set(command, path, output, schema, *args):
    result = CliRunner().invoke(main, [
        command, str(path), "--input-format", "ndpis", "-o", str(output),
        "--tile-size", "16", "--pyramid-levels", "0", "--output-json", "-", *args,
    ])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    validate_report(report, schema)
    return report


def test_convert_ndpi_rgb_rebuilds_pyramid_and_preserves_color(tmp_path):
    y, x = np.indices((34, 50))
    rgb = np.stack((x + 30, y + 80, x + y + 140), axis=-1).astype(np.uint8)
    path = write_ndpi(
        tmp_path / "color.ndpi", rgb, resolution=(40000, 20000),
        levels=[(np.zeros_like(rgb[::2, ::2]), 10)],
    )
    out = tmp_path / "color.ome.tiff"
    report = convert(path, out, input_format="ndpi", tile_size=16, pyramid_levels=1,
                     compression="Deflate")
    validate_report(report, "conversion_report.schema.json")
    assert report["image"]["logical_channel_count"] == 1
    assert report["image"]["samples_per_pixel"] == 3
    assert report["image"]["pixel_size"] == [0.25, 0.5, "µm"]
    with tifffile.TiffFile(out) as tif:
        assert tif.is_ome and tif.series[0].axes == "YXS"
        np.testing.assert_array_equal(tif.asarray(), rgb)
        reduced = tif.series[0].levels[1].asarray()
        assert reduced.shape == (17, 25, 3) and reduced.any()


def test_convert_scalar_ndpi_without_manifest_keeps_single_channel(tmp_path):
    plane = np.arange(37 * 45, dtype=np.uint16).reshape(37, 45)
    path = write_ndpi(tmp_path / "first.ndpi", plane, name="DAPI")
    write_ndpi(tmp_path / "second.ndpi", plane + 100, name="CD3")
    out = tmp_path / "scalar.ome.tiff"
    result = CliRunner().invoke(main, [
        "convert", str(path), "--input-format", "ndpi", "-o", str(out), "--tile-size", "16",
        "--pyramid-levels", "0", "--output-json", "-",
    ])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    validate_report(report, "conversion_report.schema.json")
    assert report["image"]["channel_names"] == ["DAPI"]
    assert report["image"]["samples_per_pixel"] == 1
    with tifffile.TiffFile(out) as tif:
        assert tif.series[0].axes == "YX"
        assert tif.pages[0].compression.name == "LZW"
        np.testing.assert_array_equal(tif.asarray(), plane)


def test_convert_ndpis_selection_order_names_and_footprint(tmp_path):
    planes = np.arange(3 * 29 * 35, dtype=np.uint16).reshape(3, 29, 35)
    path, members = _write_channels(tmp_path, planes, ("DAPI", "CD3", "CD8"))
    out = tmp_path / "selected.ome.tiff"
    report = _run_set(
        "convert", path, out, "conversion_report.schema.json",
        "--named-channel", "Eight", "CD8", "--channel", "0",
    )
    assert report["image"]["channel_names"] == ["Eight", "DAPI"]
    assert report["input_file"]["size_bytes"] == sum(p.stat().st_size for p in [path, *members])
    assert [item["source_index"] for item in report["options"]["channel_mapping"]] == [2, 0]
    with tifffile.TiffFile(out) as tif:
        assert tif.series[0].axes == "CYX"
        assert 'Name="Eight"' in tif.ome_metadata
        assert all(member.name not in tif.ome_metadata for member in members)
        np.testing.assert_array_equal(tif.asarray(), planes[[2, 0]])


def test_convert_ndpis_color_encoded_signals_to_scalar_ome_zarr(tmp_path):
    # Nonzero samples in every band make a wrong band or luminance conversion visible.
    y, x = np.indices((23, 35))
    rgb = np.stack((x + 30, y + 80, x + y + 140), axis=-1).astype(np.uint8)
    names = ["DAPI", "FITC", "TRITC"]
    members = [
        write_ndpi(tmp_path / f"{i}.ndpi", rgb + i, name=name, emission=wavelength)
        for i, (name, wavelength) in enumerate(zip(names, (455, 519, 622), strict=True))
    ]
    path = write_set(tmp_path / "signals.ndpis", *members)
    out = tmp_path / "signals.ome.zarr"
    report = convert(path, out, input_format="ndpis", output_format="ome_zarr",
                     tile_size=16, pyramid_levels=0)
    validate_report(report, "conversion_report.schema.json")
    assert report["image"]["image_type"] == "multichannel"
    assert report["image"]["channel_names"] == names
    group = zarr.open_group(out, mode="r")
    assert [c["label"] for c in group.attrs["ome"]["omero"]["channels"]] == names
    expected = np.stack([rgb[..., 2], rgb[..., 1] + 1, rgb[..., 0] + 2])
    np.testing.assert_array_equal(group["0"][:], expected)


def test_crop_ndpis_across_strips_and_rename_by_name(tmp_path):
    planes = np.arange(2 * 31 * 41, dtype=np.uint16).reshape(2, 31, 41)
    path, _ = _write_channels(tmp_path, planes, ("DAPI", "CD3"))
    out = tmp_path / "crop.ome.tiff"
    renames = tmp_path / "renames.json"
    renames.write_text('{"DAPI": "DNA"}')
    report = _run_set(
        "crop", path, out, "crop_report.schema.json", "--bounds", "7", "5", "40", "27",
        "--rename-channels-json", str(renames), "--rename-channels-by", "name",
    )
    assert [item["output_name"] for item in report["channel_mapping"]] == ["DNA", "CD3"]
    np.testing.assert_array_equal(tifffile.imread(out), planes[:, 5:27, 7:40])


@pytest.mark.parametrize("profile", ["ndpi", "ndpis"])
def test_mutate_rejects_integer_only_ndpi_profiles(tmp_path, profile):
    planes = np.zeros((2, 31, 41), dtype=np.uint16)
    manifest, members = _write_channels(tmp_path, planes, ("A", "B"))
    source = manifest if profile == "ndpis" else members[0]
    out = tmp_path / "mutated.ome.tiff"
    result = CliRunner().invoke(main, [
        "mutate", str(source), "--input-format", profile, "--dtype", "uint8", "-o", str(out),
    ])
    assert result.exit_code == 2 and "--input-format" in result.output, result.output
    assert not out.exists()


def test_extract_rgb_ndpis_explicit_planar_color_channels(tmp_path):
    y, x = np.indices((27, 39))
    planes = np.stack((x + 30, y + 80, x + y + 140)).astype(np.uint8)
    path, _ = _write_channels(tmp_path, planes, ("BLUE", "RED", "GREEN"))
    out = tmp_path / "rgb.ome.tiff"
    _run_set("extract-rgb", path, out, "rgb_extraction_report.schema.json")
    np.testing.assert_array_equal(tifffile.imread(out), np.moveaxis(planes[[1, 2, 0]], 0, -1))


@pytest.mark.parametrize(("command", "options"), [
    ("convert", ["--channel", "RED"]),
    ("crop", ["--bounds", "0", "0", "10", "10"]),
    ("extract-rgb", []),
    ("inspect", ["--json"]),
])
def test_cli_cannot_replace_even_an_unselected_member_or_alias(tmp_path, command, options):
    planes = np.zeros((3, 15, 17), dtype=np.uint8)
    path, members = _write_channels(tmp_path, planes, ("RED", "GREEN", "BLUE"))
    member = members[-1]
    alias = tmp_path / "alias.json"
    alias.hardlink_to(member)
    out = tmp_path / "new.ome.tiff"
    before = member.read_bytes()
    destinations = [["-o", str(member)]]
    if command != "inspect":
        destinations.append(["-o", str(out), "--output-json", str(alias)])
    for destination in destinations:
        result = CliRunner().invoke(main, [
            command, str(path), "--input-format", "ndpis", *options, *destination,
        ])
        assert result.exit_code != 0 and "protected" in result.output, result.output
        assert member.read_bytes() == before and alias.samefile(member)
        assert not out.exists()
