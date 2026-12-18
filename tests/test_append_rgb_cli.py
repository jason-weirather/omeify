"""Command-line round trips, independent selectors and file protection."""
import json
from unittest.mock import Mock

import numpy as np
import pytest
import tifffile
from click.testing import CliRunner

from omeify.cli import main


@pytest.fixture
def inputs(tmp_path):
    panel = tmp_path / "panel.ome.tif"
    rgb = tmp_path / "aligned.ome.tif"
    cal = dict(PhysicalSizeX=0.5, PhysicalSizeY=0.5)
    tifffile.imwrite(
        panel, np.full((2, 32, 48), 612.25, dtype="float32"), photometric="minisblack",
        metadata=dict(axes="CYX", Channel={"Name": ["DAPI", "CD8"]}, **cal),
    )
    tifffile.imwrite(
        rgb, np.arange(32 * 48 * 3, dtype="uint8").reshape(32, 48, 3), photometric="rgb",
        metadata=dict(axes="YXS", **cal),
    )
    return str(panel), str(rgb)


@pytest.mark.parametrize("encoding", [None, "uint16", "unit"])
def test_cli_append_and_extract(inputs, tmp_path, encoding):
    runner = CliRunner()
    merged = tmp_path / "combined.ome.tif"
    recovered = tmp_path / "he.ome.tif"
    options = []
    if encoding:
        options = [
            "--encoding", encoding, "--red", "HE R", "--green", "HE G", "--blue", "HE B",
        ]
    result = runner.invoke(main, [
        "append-rgb", *inputs, "-o", str(merged), "--output-json", "-", *options,
    ])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["schema"] == "omeify.append_rgb/1"
    assert report["encoding"] == (encoding or "native")
    assert [item["output_name"] for item in report["channels"]] == (
        ["HE R", "HE G", "HE B"] if encoding else ["RED", "GREEN", "BLUE"]
    )
    if not encoding:
        data = tifffile.imread(merged)
        assert data.dtype == np.float32
        np.testing.assert_array_equal(data[:2], 612.25)
        np.testing.assert_array_equal(np.moveaxis(data[2:], 0, -1), tifffile.imread(inputs[1]))
    result = runner.invoke(main, ["extract-rgb", str(merged), "-o", str(recovered), *options])
    assert result.exit_code == 0, result.output
    np.testing.assert_array_equal(tifffile.imread(recovered), tifffile.imread(inputs[1]))


def test_cli_independent_selections(inputs, tmp_path, monkeypatch):
    output = tmp_path / "out.ome.tif"
    operation = Mock(return_value={})
    monkeypatch.setattr("omeify.cli.append_rgb", operation)
    result = CliRunner().invoke(main, [
        "append-rgb", *inputs, "-o", str(output), "--series", "1", "--z-index", "2",
        "--t-index", "3", "--rgb-series", "4", "--rgb-z-index", "5", "--rgb-t-index", "6",
        "--rgb-input-format", "ome_tiff", "--workers", "2", "--pyramid-levels", "0",
    ])
    assert result.exit_code == 0, result.output
    kwargs = operation.call_args.kwargs
    assert [kwargs[key] for key in ("series", "z", "t", "rgb_series", "rgb_z", "rgb_t")] == [
        1, 2, 3, 4, 5, 6,
    ]
    assert kwargs["rgb_input_format"] == "ome_tiff"
    assert kwargs["max_workers"] == 2 and kwargs["pyramid_levels"] == 0
    assert kwargs["encoding"] == "native" and kwargs["overwrite"] is False


def test_cli_writes_zarr_and_separate_report(inputs, tmp_path):
    runner = CliRunner()
    output = tmp_path / "out.ome.zarr"
    report = tmp_path / "out.json"
    args = ["append-rgb", *inputs, "--output-format", "ome_zarr", "-o", str(output)]
    result = runner.invoke(main, [*args, "--output-json", str(output / "report.json")])
    assert result.exit_code != 0 and "protected" in result.output, result.output
    assert not output.exists()
    result = runner.invoke(main, [*args, "--output-json", str(report)])
    assert result.exit_code == 0, result.output
    assert output.is_dir()
    assert "RGB native" in result.stdout
    assert json.loads(report.read_text(encoding="utf-8"))["output_format"] == "ome_zarr"


def test_cli_preflights_image_and_json_before_append(inputs, tmp_path, monkeypatch):
    output = tmp_path / "out.ome.tif"
    operation = Mock()
    monkeypatch.setattr("omeify.cli.append_rgb", operation)
    runner = CliRunner()
    for flags in [
        ["-o", inputs[0]], ["-o", inputs[1]],
        ["-o", str(output), "--output-json", inputs[0]],
        ["-o", str(output), "--output-json", inputs[1]],
        ["-o", str(output), "--output-json", str(output)],
    ]:
        result = runner.invoke(main, ["append-rgb", *inputs, "--overwrite", *flags])
        assert result.exit_code != 0 and "protected" in result.output, result.output
    operation.assert_not_called()
    assert not output.exists()
