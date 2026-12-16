"""Channel projection shared across crop/convert/mutate and 2D/Z/T operations.

Spies stop at the writer boundary so these tests can check COMPLETE source pixels
without replacing the real TIFF/OME reader or the numerical mutation planner.
Real output-codec/XSD regressions remain part of the ordinary full test suite.
"""
from __future__ import annotations

import numpy as np
import pytest
import tifffile
from click.testing import CliRunner

from omeify import ImageDataset, PixelSize, convert, mutate
from omeify.channel_selection import resolve_channel_selection, require_roi_channel_identity
from omeify.cli import main
from omeify.io.dataset_metadata import AxisInfo


def _source(tmp_path, *, floating=False):
    path = tmp_path / "source.ome.tif"
    pixels = np.arange(3 * 32 * 48, dtype=np.float32 if floating else np.uint16)
    pixels = pixels.reshape(3, 32, 48)
    if floating:
        pixels = (pixels % 100 + 0.0).astype(np.float32)
    tifffile.imwrite(path, pixels, ome=True, photometric="minisblack", metadata={
        "axes": "CYX", "Channel": {"Name": ["DAPI", "CD3", "CD8"]},
        "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5,
    })
    return path, pixels


def _writer_spy(monkeypatch, module):
    """Read the actual selected lazy view, but avoid an unavailable output codec."""
    calls = []

    class Writer:
        def __init__(self, path, **kwargs):
            self.path, self.kwargs = path, kwargs

        def write(self, image, **kwargs):
            calls.append({"pixels": image.asarray(), "names": image.channel_names,
                          "kwargs": self.kwargs, "writer_kwargs": kwargs})
            return {"output_file": {"size_bytes": 1}, "image": {}, "pyramid": {},
                    "options": {}, "ome": None, "miti_header": None,
                    "verification": {}}

    monkeypatch.setattr(f"omeify.{module}.image_writer", lambda *args, **kw: Writer(*args, **kw))
    monkeypatch.setattr(f"omeify.{module}.complete_report", lambda r, s: r)
    return calls


def test_convert_reorders_and_renames_full_2d_channels(tmp_path, monkeypatch):
    source, pixels = _source(tmp_path)
    calls = _writer_spy(monkeypatch, "conversion")
    report = convert(source, tmp_path / "out.ome.tif", input_format="ome_tiff",
                     channels=[("CD8", "Cytotoxic"), 0, 2], compression="Uncompressed")
    assert calls[0]["names"] == ("Cytotoxic", "DAPI", "CD8")
    np.testing.assert_array_equal(calls[0]["pixels"], pixels[[2, 0, 2]])
    assert [e["source_index"] for e in report["options"]["channel_mapping"]] == [2, 0, 2]
    assert [e["output_name"] for e in report["options"]["channel_mapping"]] == [
        "Cytotoxic", "DAPI", "CD8"]


def test_mutation_only_scans_and_mutates_selected_channels(tmp_path, monkeypatch):
    source, pixels = _source(tmp_path, floating=True)
    calls = _writer_spy(monkeypatch, "mutation")
    report = mutate(source, tmp_path / "out.ome.tif", input_format="ome_tiff",
                    channels=[("CD8", "Last"), 0], dtype="uint16",
                    range_mode="preserve", compression="Uncompressed")
    assert calls[0]["names"] == ("Last", "DAPI")
    np.testing.assert_array_equal(calls[0]["pixels"], pixels[[2, 0]].astype("uint16"))
    assert len(report["dtype_mutation"]["channels"]) == 2
    assert [p["source_index"] for p in report["options"]["channel_mapping"]] == [2, 0]
    assert report["dtype_mutation"]["channels"][0]["channel_name"] == "Last"


def test_2d_legacy_path_without_selectors_keeps_original_channels(tmp_path, monkeypatch):
    source, pixels = _source(tmp_path)
    calls = _writer_spy(monkeypatch, "conversion")
    report = convert(source, tmp_path / "out.ome.tif", input_format="ome_tiff",
                     compression="Uncompressed")
    assert calls[0]["names"] == ("DAPI", "CD3", "CD8")
    np.testing.assert_array_equal(calls[0]["pixels"], pixels)
    assert "channel_mapping" not in report["options"]


def test_python_channel_selector_errors_and_roi_safety():
    for channel_names, image_type, channels, renames, mode, error in (
        (("A", "A"), "multichannel", ["A"], {}, None, "ambiguous"),
        (("A", "B"), "multichannel", [2], {}, None, "outside"),
        (("A", "B"), "multichannel", [(0, "New")], {0: "X"}, "index", "either"),
        (("RGB",), "rgb", [0, 0], {}, None, "indivisible"),
        (("label",), "label", [1], {}, None, "outside"),
        (("A", "B"), "multichannel", [], {}, None, "empty"),
    ):
        with pytest.raises((ValueError, IndexError), match=error):
            resolve_channel_selection(channel_names, image_type, channels, renames, mode)
    assert resolve_channel_selection(("A", "A"), "multichannel", [1], {}, None)[0] == (1,)
    with pytest.raises(ValueError, match="TheC"):
        require_roi_channel_identity((1, 0), 2, preserve_rois=True)
    require_roi_channel_identity((0, 1), 2, preserve_rois=True)


@pytest.mark.parametrize("command", ["convert", "mutate"])
def test_cli_mixed_channel_order_and_numeric_name(tmp_path, monkeypatch, command):
    path, _ = _source(tmp_path, floating=command == "mutate")
    calls = []
    def fake(src, dst, **kw):
        calls.append(kw)
        return {"schema": "mock"}
    monkeypatch.setattr(f"omeify.cli.{command}", fake)
    args = [command, str(path), "-o", str(tmp_path / "out.ome.tif"), "--input-format", "ome_tiff",
            "--channel", "3", "--named-channel", "New", "name:0",
            "--channel", "index:1", "--named-channel", "END", "DAPI"]
    if command == "mutate":
        args += ["--dtype", "uint16"]
    r = CliRunner().invoke(main, args)
    assert r.exit_code == 0, (r.output, r.exception)
    assert calls[0]["channels"] == [3, ("0", "New"), 1, ("DAPI", "END")]


@pytest.mark.parametrize("command", ["convert", "mutate"])
def test_cli_named_channel_conflicts_with_json_even_when_empty(tmp_path, command):
    path, _ = _source(tmp_path, floating=command == "mutate")
    renames = tmp_path / "renames.json"
    renames.write_text("{}")
    args = [command, str(path), "-o", str(tmp_path / "out.ome.tif"), "--input-format", "ome_tiff",
            "--named-channel", "A", "DAPI", "--rename-channels-json", str(renames),
            "--rename-channels-by", "index"]
    if command == "mutate":
        args += ["--dtype", "uint16"]
    r = CliRunner().invoke(main, args)
    assert r.exit_code != 0
    assert "Choose either --named-channel" in r.output


def _stack(tmp_path):
    src = tmp_path / "placeholder.ome.tif"
    src.write_bytes(b"dummy; opened_dataset supplies live pixels")
    values = np.arange(2*3*2*32*32, dtype=np.float32).reshape(2, 3, 2, 32, 32)
    ds = ImageDataset.from_array(values, axes="TCZYX", channel_names=("A", "B", "C"),
        pixel_size=PixelSize(0.5, 0.5, "µm"), axis_info=(
            AxisInfo("Z", 2, "space", "µm", 2.0), AxisInfo("T", 2, "time", "s", 30.0)))
    return src, values, ds


@pytest.mark.parametrize("operation", ["convert", "mutate"])
def test_whole_stack_channel_projection_precedes_mutation(tmp_path, monkeypatch, operation):
    from omeify.dataset_workflow import process_dataset
    source, values, dataset = _stack(tmp_path)
    calls = []

    class Writer:
        def write_dataset(self, selected, **kwargs):
            with selected.plane(t=1, z=1) as plane:
                calls.append((selected.channel_names, plane.asarray()))
            return {"schema": "mock"}

    monkeypatch.setattr("omeify.dataset_workflow.image_writer", lambda *a, **kw: Writer())
    monkeypatch.setattr("omeify.dataset_workflow.complete_report", lambda r, s: r)
    with dataset:
        result = process_dataset(source, tmp_path / "out.ome.tif", opened_dataset=dataset,
            operation=operation, input_format="ome_tiff", output_format="ome_tiff",
            channels=[("C", "M3"), 0], **(
                {"dtype": "uint16", "range_mode": "preserve"} if operation == "mutate" else {}))
    names, pixels = calls[0]
    assert names == ("M3", "A")
    target = values[1, [2, 0], 1]
    if operation == "mutate":
        target = target.astype("uint16")
        assert len(result["mutation"]["channels"]) == 2
    np.testing.assert_array_equal(pixels, target)
    assert [m["source_index"] for m in result["input"]["channel_mapping"]] == [2, 0]
    assert result["input"]["z_range"] == [0, 2]
    assert result["input"]["t_range"] == [0, 2]


@pytest.mark.parametrize("operation", ["convert", "mutate"])
def test_public_api_forwards_channel_projection_to_real_tiff_stack(
    tmp_path, monkeypatch, operation,
):
    from test_dataset_reading import write_tiff, values

    source = tmp_path / "stack.ome.tif"
    original = values().astype(np.float32)
    write_tiff(source, data=original)
    captured = []

    class Writer:
        def write_dataset(self, selected, **kwargs):
            assert selected.channel_names == ("Channel 3", "Channel 1")
            with selected.plane(t=1, z=2) as plane:
                captured.append(plane.asarray())
            return {"schema": "mock"}

    monkeypatch.setattr("omeify.dataset_workflow.image_writer", lambda *a, **kw: Writer())
    monkeypatch.setattr("omeify.dataset_workflow.complete_report", lambda r, s: r)
    function = convert if operation == "convert" else mutate
    report = function(source, tmp_path / "out.ome.tif", input_format="ome_tiff",
        channels=[2, 0], **({"dtype": "uint16", "range_mode": "preserve"}
                            if operation == "mutate" else {}))
    expected = original[1, [2, 0], 2]
    if operation == "mutate":
        expected = expected.astype("uint16")
    np.testing.assert_array_equal(captured[0], expected)
    assert [m["source_index"] for m in report["input"]["channel_mapping"]] == [2, 0]


def test_report_schema_accepts_channel_mapping_for_tiff_zarr_and_dataset():
    from jsonschema import Draft202012Validator

    from omeify.reports import _registry, load_schema

    mapping = [{"source_index": 2, "source_name": "CD8",
                "output_index": 0, "output_name": "CD8a"}]
    shared = {"metadata_minimization": True, "input_format": "ome_tiff", "series": 0,
              "rename_channels": {}, "rename_channels_by": None,
              "channel_name_field": None, "pixel_size_override": None,
              "float32_mantissa_bits": None, "max_workers": 1,
              "channel_mapping": mapping}
    for command in ("conversion", "mutation"):
        schema = load_schema(f"{command}_report.schema.json")["properties"]["options"]
        validate = Draft202012Validator(schema, registry=_registry()).validate
        tiff = {**shared, "compression": "LZW", "jpeg_quality": 90,
                "jpeg_subsampling": "422", "display_uuid": True, "software": "omeify test"}
        zarr = {**shared, "compression": "ZSTD", "output_format": "ome_zarr",
                "ngff_version": "0.5"}
        if command == "mutation":
            tiff.update(operation="dtype", dtype="uint16", range_mode="preserve",
                        sample_pixels_per_channel=1024, auto_max_normalized_rmse=0.005)
            zarr.update(operation="dtype", dtype="uint16", range_mode="preserve",
                        sample_pixels_per_channel=1024, auto_max_normalized_rmse=0.005)
        validate(tiff)
        validate(zarr)
    input_schema = load_schema("dataset_operation_report.schema.json")["properties"]["input"]
    Draft202012Validator(input_schema, registry=_registry()).validate({
        "path": "synthetic.ome.tif", "input_format": "ome_tiff", "series": 0,
        "image_type": "multichannel",
        "group": "", "z_range": [0, 2], "t_range": [0, 3], "channel_mapping": mapping})
