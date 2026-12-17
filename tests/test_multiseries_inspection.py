"""File-wide OME work is performed once, even for many independent fields."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
import tifffile
from lxml import etree

from omeify import TiffInspector, inspection
from omeify.io._tiff_sources.ome_index import OMEPlaneIndex


def _fields(path, count):
    with tifffile.TiffWriter(path, ome=True) as writer:
        for i in range(count):
            writer.write(
                np.zeros((16, 16), np.uint16),
                metadata={"axes": "YX", "Name": f"Field {i}",
                          "PhysicalSizeX": 0.65, "PhysicalSizeY": 0.65},
            )


@pytest.mark.parametrize("detail", [0, 1, 3])
def test_one_header_validation_and_plane_index_per_report(tmp_path, monkeypatch, detail):
    path = tmp_path / "fields.ome.tif"
    _fields(path, 16)
    counts = {"index": 0, "validation": 0}
    original = OMEPlaneIndex.__init__
    validate = inspection.validate_miti_ome_tiff_header

    def count_index(*args, **kwargs):
        counts["index"] += 1
        original(*args, **kwargs)

    def count_validation(xml):
        counts["validation"] += 1
        return validate(xml)

    monkeypatch.setattr(OMEPlaneIndex, "__init__", count_index)
    monkeypatch.setattr(inspection, "validate_miti_ome_tiff_header", count_validation)
    for expected in (1, 2):
        inspector = TiffInspector(path, detail=detail)
        series = inspector.report["series"]
        assert [item["ome_image_index"] for item in series] == list(range(16))
        assert all(item["pyramid"]["usable_level_count"] == 1 for item in series)
        assert inspector.validation_errors() == ()
        assert "Field 15" in inspector.render_text()
        assert counts == {"index": expected, "validation": expected}


def test_index_error_is_reported_once_per_file_without_losing_series(tmp_path, monkeypatch):
    path = tmp_path / "fields.ome.tif"
    _fields(path, 4)
    attempts = []

    def fail(*args, **kwargs):
        attempts.append(True)
        raise ValueError("unusable index")

    monkeypatch.setattr(OMEPlaneIndex, "__init__", fail)
    series = TiffInspector(path).report["series"]
    assert len(series) == 4
    assert all("unusable index" in item["pyramid"]["issues"][0]["message"] for item in series)
    assert len(attempts) == 1


def test_one_recovery_warning_keeps_raw_channel_inventory(tmp_path):
    path = tmp_path / "fields.ome.tif"
    _fields(path, 3)
    root = etree.fromstring(tifffile.tiffcomment(path).encode())
    for i, pixels in enumerate(root.findall("./{*}Image/{*}Pixels")[:2]):
        channel = pixels.find("{*}Channel")
        extra = deepcopy(channel)
        extra.set("ID", f"Channel:{i}:1")
        extra.set("Name", "Surplus")
        channel.addnext(extra)
    tifffile.tiffcomment(path, etree.tostring(root, encoding="UTF-8"))
    inspector = TiffInspector(path, detail=0)
    report = inspector.report
    assert report["warnings"] and len(report["warnings"]) == 1
    assert "in 2 series" in report["warnings"][0]
    assert "discard channel identities" in inspector.render_text()
    assert [len(item["channels"]) for item in report["ome"]["images"]] == [2, 2, 1]
    assert all(item["pyramid"]["usable_level_count"] == 1 for item in report["series"])
    assert inspector.validation_errors() == ()


def test_discovery_shares_index_and_keeps_good_neighbors(tmp_path, monkeypatch):
    from omeify import describe_source

    path = tmp_path / "fields.ome.tif"
    _fields(path, 5)
    root = etree.fromstring(tifffile.tiffcomment(path).encode())
    for i, px in enumerate(root.findall("./{*}Image/{*}Pixels")):
        channel = px.find("{*}Channel")
        channel.set("Name", f"Marker {i}")
        if i == 2:
            px.append(deepcopy(px.find("{*}TiffData")))
        elif i < 4:
            extra = deepcopy(channel)
            extra.set("ID", f"Channel:{i}:1")
            channel.addnext(extra)
    tifffile.tiffcomment(path, etree.tostring(root, encoding="UTF-8"))
    loaded = []
    original = OMEPlaneIndex.__init__

    def count_index(*args, **kwargs):
        loaded.append(True)
        original(*args, **kwargs)

    monkeypatch.setattr(OMEPlaneIndex, "__init__", count_index)
    with pytest.warns(UserWarning, match="Surplus OME Channel") as caught:
        description = describe_source(path)
    assert len(caught) == len(loaded) == 1
    assert [image.series for image in description.images] == [0, 1, 3, 4]
    assert [index for index, _ in description.unavailable] == [2]
    assert description.images[0].channel_names == ("Channel 1",)
    assert description.images[-1].channel_names == ("Marker 4",)
    assert describe_source(path, series=4).images == (description.images[-1],)
