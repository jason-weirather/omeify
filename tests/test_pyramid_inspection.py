"""Stored pyramid diagnostics remain available when ordinary reads fall back."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import tifffile
from click.testing import CliRunner

from omeify import TiffInspector
from omeify.io import OMETiffReader
from omeify.cli import main


def write_pyramid(
    path: Path, *, repeated_resolution: bool = False, calibrated: bool = True,
    shapes: tuple[tuple[int, int], ...] = ((96, 160), (48, 80), (24, 40)),
) -> None:
    """Write real linked SubIFDs with independently controllable TIFF calibration."""
    metadata = {
        "axes": "CYX", "Channel": {"Name": ["C0", "C1"]},
        "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5,
        "PhysicalSizeXUnit": "µm", "PhysicalSizeYUnit": "µm",
    }
    with tifffile.TiffWriter(path, ome=True) as writer:
        for index, (height, width) in enumerate(shapes):
            options = {}
            if index == 0 or calibrated:
                factor = 1 if repeated_resolution else 2**index
                options = {"resolution": (20000 / factor,) * 2,
                           "resolutionunit": "CENTIMETER"}
            writer.write(
                np.full((2, height, width), index + 1, dtype=np.uint16),
                photometric="minisblack", tile=(16, 16),
                subifds=len(shapes) - 1 if index == 0 else None,
                subfiletype=1 if index else 0,
                metadata=metadata if index == 0 else None, **options,
            )


@pytest.mark.parametrize("detail", [0, 1, 2, 3])
def test_inspection_describes_rejected_levels_without_warning_or_raster_reads(
    tmp_path, monkeypatch, detail, caplog,
):
    source = tmp_path / "contradictory.ome.tif"
    write_pyramid(source, repeated_resolution=True)

    def no_pixels(*args, **kwargs):
        raise AssertionError("Inspection must not decode pixels")

    monkeypatch.setattr(tifffile.TiffPage, "asarray", no_pixels)
    monkeypatch.setattr(tifffile.TiffPageSeries, "asarray", no_pixels)
    with warnings.catch_warnings(record=True) as emitted:
        inspector = TiffInspector(source, detail=detail)
        report = inspector.report
        rendered = inspector.render_text()
    assert emitted == []
    assert not caplog.records
    assert inspector.validation_errors() == ()
    assert report["schema_version"] == "4.2"
    series = report["series"][0]
    assert series["level_count"] == 3
    assert series["is_pyramidal"] is True
    assessment = series["pyramid"]
    assert assessment["status"] == "unsafe"
    assert assessment["action"] == "native_only"
    assert assessment["stored_level_count"] == 3
    assert assessment["usable_level_count"] == 1
    assert assessment["usable_level_indices"] == [0]
    assert assessment["rejected_level_indices"] == [1, 2]
    assert any(issue["level"] == 1 for issue in assessment["issues"])
    issue = next(issue for issue in assessment["issues"] if issue["level"] == 1)
    assert issue["base_shape_yx"] == [96, 160]
    assert issue["shape_yx"] == [48, 80]
    assert issue["declared_downsample_yx"] == [1.0, 1.0]
    assert [level["index"] for level in series["levels"]] == ([] if detail == 0 else [0, 1, 2])
    assert "native" in rendered.lower()
    assert "convert" in rendered
    assert "level 1" in rendered.lower()
    json.dumps(report, allow_nan=False)


def test_inspect_cli_returns_valid_json_and_success_for_a_readable_broken_pyramid(tmp_path):
    source = tmp_path / "contradictory.ome.tif"
    write_pyramid(source, repeated_resolution=True)
    result = CliRunner().invoke(main, ["inspect", str(source), "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["series"][0]["level_count"] == 3
    assert len(report["series"][0]["levels"]) == 3
    assert report["series"][0]["pyramid"]["action"] == "native_only"


def test_open_reader_inspection_keeps_stored_levels_after_native_fallback(tmp_path):
    source = tmp_path / "contradictory.ome.tif"
    write_pyramid(source, repeated_resolution=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with OMETiffReader(source) as image:
            assert len(image.levels) == 1
            actual = image.inspect()
            assert actual.report["series"][0]["level_count"] == 3
            expected = TiffInspector(source)
            assert actual.report == expected.report
            assert actual.render_text() == expected.render_text()


def test_valid_pyramid_and_missing_pyramid_are_not_warnings(tmp_path):
    for name, shapes in (("pyramid", ((96, 160), (48, 80), (24, 40))),
                         ("native", ((96, 160),))):
        source = tmp_path / f"{name}.ome.tif"
        write_pyramid(source, shapes=shapes)
        with warnings.catch_warnings(record=True) as emitted:
            inspector = TiffInspector(source)
            report = inspector.report
        assert emitted == []
        assert inspector.validation_errors() == ()
        assert report["series"][0]["level_count"] == len(shapes)
        assessment = report["series"][0]["pyramid"]
        assert assessment["status"] == ("consistent" if len(shapes) > 1 else "not_pyramidal")
        assert assessment["usable_level_indices"] == list(range(len(shapes)))
        assert assessment["rejected_level_indices"] == []
        assert assessment["action"] == "none"
        assert not report["warnings"]


def test_missing_resolution_remains_distinct_from_contradictory_resolution(tmp_path):
    source = tmp_path / "missing.ome.tif"
    write_pyramid(source, calibrated=False)
    inspector = TiffInspector(source)
    assert inspector.validation_errors() == ()
    assert inspector.report["series"][0]["level_count"] == 3
    assessment = inspector.report["series"][0]["pyramid"]
    assert assessment["status"] == "unknown"
    assert assessment["usable_level_indices"] == [0, 1, 2]
    assert assessment["action"] == "none"
    assert "contradict" not in inspector.render_text().lower()


def test_inspection_reports_native_reader_failure_without_fabricating_a_fallback(tmp_path):
    source = tmp_path / "invalid-native.ome.tif"
    tifffile.imwrite(
        source, np.zeros((32, 48), dtype=np.uint16), ome=True, photometric="minisblack",
        metadata={"axes": "YX", "PhysicalSizeX": -0.5, "PhysicalSizeY": 0.5},
    )
    with pytest.raises(ValueError), OMETiffReader(source):
        pass
    inspector = TiffInspector(source)
    assert inspector.validation_errors() == ()
    assessment = inspector.report["series"][0]["pyramid"]
    assert assessment["status"] == "unsafe"
    assert assessment["action"] == "error"
    assert assessment["usable_level_indices"] == []
    assert assessment["usable_level_count"] == 0
    assert "no safe fallback" in inspector.render_text()
    result = CliRunner().invoke(main, ["inspect", str(source), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["series"][0]["pyramid"] == assessment


def test_unselected_vendor_profile_is_not_reported_as_reader_safe(tmp_path):
    source = tmp_path / "generic.tif"
    tifffile.imwrite(source, np.zeros((32, 48), dtype=np.uint8), metadata=None)
    inspector = TiffInspector(source)
    assert inspector.validation_errors() == ()
    assessment = inspector.report["series"][0]["pyramid"]
    assert assessment["status"] == "not_assessed"
    assert assessment["usable_level_count"] is None
    assert assessment["action"] == "not_assessed"
