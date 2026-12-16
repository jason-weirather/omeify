"""Stored TIFF layout and logical reader metadata remain distinct in diagnostics."""

import json

import numpy as np
import pytest
import tifffile
from click.testing import CliRunner
from czi_fixture import write_czi
from ndpi_helpers import write_ndpi, write_set

from omeify import CziInspector, TiffInspector
from omeify.io import NDPIReader, NDPISReader
from omeify.cli import main
from omeify.io.tiff import TiffPlaneReader
from omeify.ndpi_inspection import NdpisInspector


def _fail(*args, **kwargs):
    raise AssertionError("Inspection tried to read raster data or reopen an active input")


@pytest.mark.parametrize("detail", range(4))
def test_inspect_ndpi_series_and_explicit_set_without_pixels(tmp_path, detail, monkeypatch):
    planes = np.zeros((32, 48, 3), np.uint8)
    a, b = [
        write_ndpi(tmp_path / name, planes, name=label, emission=nm, mode=1,
                   levels=[(planes[::2, ::2], 10)])
        for name, label, nm in (("b.ndpi", "Blue", 455), ("a.ndpi", "Green", 519))
    ]
    path = write_set(tmp_path / "two.ndpis", a, b)
    monkeypatch.setattr(TiffPlaneReader, "_load_segment", _fail)
    monkeypatch.setattr(tifffile.TiffPage, "asarray", _fail)
    monkeypatch.setattr(tifffile.TiffPage, "decode", property(_fail))
    inspector = NdpisInspector(path, detail=detail)
    report = inspector.report
    assert inspector.validation_errors() == ()
    assert report["raster_pixels_examined"] is False
    assert report["size_bytes"] == sum(file.stat().st_size for file in [a, b, path])
    assert [item["file"]["name"] for item in report["members"]] == [a.name, b.name]
    assert report["members"][0] == TiffInspector(a, detail=detail).report
    raw = report["members"][0]["series"][0]
    assert raw["axes"] == "YXS" and raw["shape"] == [32, 48, 3]
    assert raw["ndpi"]["axes"] == "CYX" and raw["ndpi"]["shape"] == [1, 32, 48]
    assert raw["ndpi"]["channels"] == [
        {"name": "Blue", "emission_nm": 455, "sample": "B", "capture_mode": 1}
    ]
    logical, = report["series"]
    assert logical["axes"] == "CYX" and logical["shape"] == [2, 32, 48]
    assert logical["channel_names"] == ["Blue", "Green"]
    assert logical["physical_size"]["x"] == {"value": 0.5, "unit": "µm"}
    assert logical["pyramid"]["usable_level_indices"] == [0, 1]
    assert logical["ndpi"]["magnifications"] == [20, 10]
    assert len(logical["levels"]) == (2 if detail else 0)
    text = inspector.render_text()
    assert "Channels (2): Blue, Green" in text
    assert "emission 519 nm, sample G" in text
    assert ("TIFF tags (" in text) == (detail == 3)
    for flags in ([], ["--input-format", "ndpis"]):
        result = CliRunner().invoke(main, [
            "inspect", str(path), *flags, "-d", str(detail), "--json",
        ])
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout) == report


def test_open_ndpi_readers_borrow_handles_for_inspection(tmp_path, monkeypatch):
    plane = np.arange(15 * 19, dtype=np.uint16).reshape(15, 19)
    a = write_ndpi(tmp_path / "signal.ndpi", plane, name="Signal")
    b = write_ndpi(tmp_path / "other.ndpi", plane, name="Other")
    path = write_set(tmp_path / "pair.ndpis", a, b)
    detached = NdpisInspector(path).report
    with NDPISReader(path) as image, NDPIReader(a) as member:
        monkeypatch.setattr(tifffile.TiffFile, "__init__", _fail)
        assert image.inspect().report == detached
        assert member.inspect().report == detached["members"][0]
        np.testing.assert_array_equal(image.asarray(), [plane, plane])


def test_set_rejected_level_preserves_member_inventory(tmp_path):
    plane = np.zeros((32, 48), np.uint8)
    a = write_ndpi(tmp_path / "a.ndpi", plane, levels=[(plane[::2, ::2], 10)])
    b = write_ndpi(tmp_path / "b.ndpi", plane)
    inspector = NdpisInspector(write_set(tmp_path / "pair.ndpis", a, b))
    report = inspector.report
    assert inspector.validation_errors() == ()
    assert [member["series"][0]["level_count"] for member in report["members"]] == [2, 1]
    logical, = report["series"]
    assert logical["pyramid"]["action"] == "native_only"
    assert logical["levels"][1]["shape"] is None
    assert "excluded from normal reads" in inspector.render_text()


def test_incompatible_set_exposes_diagnostic_and_member_data(tmp_path):
    a = write_ndpi(tmp_path / "a.ndpi", np.zeros((10, 12), np.uint8))
    b = write_ndpi(tmp_path / "b.ndpi", np.zeros((11, 12), np.uint8))
    path = write_set(tmp_path / "pair.ndpis", a, b)
    inspector = NdpisInspector(path)
    assert not inspector.validation_errors()
    assert not inspector.report["series"]
    assert inspector.report["diagnostics"]
    assert len(inspector.report["members"]) == 2
    assert "Diagnostic:" in inspector.render_text()


def test_ndpi_and_czi_share_tree_and_physical_size_keep_raw_units(tmp_path):
    image = np.zeros((12, 48), np.uint16)
    a = write_ndpi(tmp_path / "one.ndpi", image, name="Signal", resolution=(20000, 40000))
    b = tmp_path / "two.czi"
    write_czi(b, image, axes="YX", channel_names=("Signal",), pixel_size=(.5, .25))
    for inspector in (TiffInspector(a), CziInspector(b)):
        assert not inspector.validation_errors()
        scene, = inspector.report["series"]
        assert scene["physical_size"] == {
            "x": {"value": .5, "unit": "µm"}, "y": {"value": .25, "unit": "µm"}, "z": None
        }
        assert scene["level_count"] == 1 and scene["is_pyramidal"] is False
        text = inspector.render_text()
        assert "Physical pixel size: X=0.5 µm, Y=0.25 µm" in text
        assert "Channels (1): Signal" in text
        assert "└── Level 0:" in text
    assert scene["coordinate_scales"]["X"] == pytest.approx(.5e-6)
    assert scene["coordinate_units"]["X"] == "meter"


def test_inspection_lists_foci_in_selector_order_without_choosing_one(tmp_path):
    plane = np.zeros((32, 48), np.uint16)
    path = write_ndpi(tmp_path / "focus.ndpi", plane, levels=[(plane, 20), (plane, 20)])
    with tifffile.TiffFile(path, mode="r+") as tiff:
        for page, offset in zip(tiff.pages, [100, -100, 0], strict=True):
            page.tags[65424].overwrite(offset)
    inspector = TiffInspector(path)
    assert not inspector.validation_errors()
    assert inspector.report["file"]["focus_offsets_nm"] == [-100, 0, 100]
    assert "--z-index" in inspector.render_text()
    assert inspector.report["series"][0]["pyramid"]["status"] == "not_assessed"
    assert "ndpi" not in inspector.report["series"][0]
    group = NdpisInspector(write_set(tmp_path / "focus.ndpis", path))
    assert group.report["focus_offsets_nm"] == [-100, 0, 100]
    assert not group.report["series"]
    assert "--z-index" in group.render_text()


def test_rgb_inspection_reports_one_channel_and_separates_macro(tmp_path):
    pixels = np.ones((32, 48, 3), np.uint8)
    path = write_ndpi(tmp_path / "slide.ndpi", pixels, levels=[(pixels[::4, ::3], -1)])
    inspector = TiffInspector(path)
    assert not inspector.validation_errors()
    assert inspector.report["raster_pixels_examined"] is False
    main_image, macro = inspector.report["series"]
    assert main_image["ndpi"]["image_type"] == "rgb"
    assert main_image["channel_names"] == ["RGB"]
    assert main_image["pyramid"]["usable_level_count"] == 1
    assert "ndpi" not in macro
    assert macro["pyramid"]["issues"][0]["code"] == "ndpi_associated_image"
    result = CliRunner().invoke(main, ["inspect", str(path), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == inspector.report
