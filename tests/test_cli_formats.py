"""The same format and image-type contract applies across the CLI."""
from __future__ import annotations

import json

import numpy as np
import pytest
import tifffile
from click.testing import CliRunner

from omeify.cli import main


@pytest.mark.parametrize(("command", "extra"), [
    ("convert", []),
    ("crop", ["--bounds", "2", "1", "14", "11"]),
    ("mutate", ["--dtype", "uint16", "--range-mode", "full"]),
    ("extract-rgb", []),
    ("extract-rgb", ["--probe"]),
    ("inspect", ["--images", "--json"]),
])
def test_require_input_image_type_before_processing(tmp_path, command, extra):
    # Three named, separate color channels stay multichannel, even when an
    # operation will assemble the selected channels into an RGB output.
    source = tmp_path / "slide.tif"
    output = tmp_path / "out.ome.tif"
    dtype = np.float32 if command == "mutate" else np.uint8
    data = np.arange(3 * 16 * 16).reshape(3, 16, 16).astype(dtype)
    tifffile.imwrite(source, data, ome=True, photometric="minisblack", metadata={
        "axes": "CYX", "Channel": {"Name": ["RED", "GREEN", "BLUE"]},
        "PhysicalSizeX": .5, "PhysicalSizeY": .5,
    })
    args = [command, str(source), *extra]
    writing = command != "inspect" and "--probe" not in extra
    if writing:
        args += ["-o", str(output)]
    runner = CliRunner()
    failed = runner.invoke(main, [*args, "--require-image-type", "rgb"])
    assert failed.exit_code != 0
    assert "multichannel" in failed.output and "rgb" in failed.output, failed.output
    assert not output.exists()

    ok = runner.invoke(main, [
        *args, "--input-format", "ome_tiff", "--require-image-type", "multichannel",
    ])
    assert ok.exit_code == 0, ok.output
    assert output.exists() == writing
    if command == "inspect":
        image = json.loads(ok.stdout)["images"][0]
        assert (image["input_format"], image["image_type"]) == ("ome_tiff", "multichannel")


def test_explicit_label_interpretation_precedes_requirement(tmp_path):
    source = tmp_path / "mask.ome.tif"
    tifffile.imwrite(source, np.arange(256, dtype=np.uint16).reshape(16, 16), ome=True)
    args = ["inspect", str(source), "--images", "--require-image-type", "label", "--json"]
    runner = CliRunner()
    failed = runner.invoke(main, args)
    assert failed.exit_code != 0 and "multichannel" in failed.output
    labels = runner.invoke(main, [*args, "--image-type", "label"])
    assert labels.exit_code == 0, labels.output
    assert json.loads(labels.stdout)["images"][0]["image_type"] == "label"


def test_raw_inspection_rejects_image_requirement(tmp_path):
    source = tmp_path / "slide.tif"
    tifffile.imwrite(source, np.zeros((16, 16), np.uint8))
    result = CliRunner().invoke(main, ["inspect", str(source), "--require-image-type", "rgb"])
    assert result.exit_code == 2
    assert "--require-image-type requires --images" in result.output


@pytest.mark.parametrize("selector", [
    ["--type", "qptiff"],
    *[["--input-format", name] for name in (
        "qptiff_he", "qptiff_mif", "qptiff_fusion", "scn_he", "indica_mif", "tiff_rgb",
    )],
])
def test_retired_selectors_are_usage_errors(selector):
    result = CliRunner().invoke(main, ["convert", "input", "-o", "output", *selector])
    assert result.exit_code == 2
    assert selector[0] in result.output
    if selector[0] == "--type":
        assert "--input-format" in result.output and "--image-type" not in result.output


@pytest.mark.parametrize("suffix,fmt", [("tif", "ome_tiff"), ("zarr", "ome_zarr")])
def test_convert_resolves_label_reduction(tmp_path, suffix, fmt):
    from omeify import open_image

    # Averaging adjacent labels would create IDs that never appeared in the source.
    labels = np.indices((64, 64)).sum(axis=0).astype("uint16") % 2 * 80
    path = tmp_path / "segments.ome.tif"
    tifffile.imwrite(path, labels, ome=True, photometric="minisblack",
                     metadata={"axes": "YX", "PhysicalSizeX": .5, "PhysicalSizeY": .5})
    output = tmp_path / f"out.ome.{suffix}"
    args = ["convert", str(path), "-o", str(output), "--output-format", fmt,
            "--image-type", "label", "--require-image-type", "label",
            "--tile-size", "32", "--pyramid-levels", "1"]
    runner = CliRunner()
    invalid = runner.invoke(main, [*args, "--downsample", "mean"])
    assert invalid.exit_code != 0 and "nearest" in invalid.output, invalid.output
    assert not output.exists()
    result = runner.invoke(main, args)
    assert result.exit_code == 0, result.output
    with open_image(output, image_type="label") as image:
        np.testing.assert_array_equal(image.asarray(level=1), labels[::2, ::2])
