"""GeoJSON inventory, detail limits and standalone CLI behavior."""

import json

import numpy as np
import pytest
import tifffile
from click.testing import CliRunner

from omeify import GeoJSONInspector, crop
from omeify.cli import main
from omeify.io.tiff import TiffPlaneReader
from omeify.regions import rectangle_feature


def _rings(*bounds):
    return rectangle_feature(bounds, name="")["geometry"]["coordinates"]


@pytest.fixture
def annotations(tmp_path):
    first = rectangle_feature([1.5, 2.2, 10.1, 8], name="A", classification={"name": "Tumor"})
    first.update(id="α", note="feature metadata")
    first["geometry"]["coordinates"].extend(_rings(4, 3, 6, 5))
    second = {
        "type": "Feature", "properties": {"name": "A", "classification": "Tumor"},
        "geometry": {"type": "MultiPolygon",
                     "coordinates": [_rings(14, 1, 18, 3), _rings(3, 11, 5, 18)]},
    }
    doc = {"type": "FeatureCollection", "project": "collection metadata",
           "features": [first, second, rectangle_feature([0, 2, 3, 5], name="")]}
    path = tmp_path / "annotations.data"
    path.write_text("  \n" + json.dumps(doc), encoding="utf-8")
    return path


@pytest.mark.parametrize("detail", range(4))
def test_geojson_detail_and_content_detection(annotations, detail):
    inspector = GeoJSONInspector(annotations, detail=detail)
    report = inspector.report
    assert inspector.validation_errors() == ()
    assert report["schema"] == "omeify.geojson_inspect/1"
    assert report["raster_pixels_examined"] is False and report["crop_compatible"] is True
    assert report["feature_count"] == 3 and report["bounds"] == [0, 1, 18, 18]
    assert json.loads(inspector.to_json()) == report
    result = CliRunner().invoke(main, ["inspect", str(annotations), "-d", str(detail), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == report
    assert ("summary" in report) == (detail >= 1)
    assert ("features" in report) == (detail >= 2)
    assert ("foreign_members" in report) == (detail == 3)
    if detail >= 1:
        summary = report["summary"]
        assert summary["geometry_types"] == {"Polygon": 2, "MultiPolygon": 1}
        assert summary["names"] == {"A": 2} and summary["missing_names"] == 1
        assert summary["classifications"] == {"Tumor": 2}
        assert summary["holes"] == 1 and summary["vertices"] == 20
    if detail >= 2:
        first, second, third = report["features"]
        assert [f["index"] for f in (first, second, third)] == [1, 2, 3]
        assert first["bounds"] == [1.5, 2.2, 10.1, 8]
        assert (first["width"], first["height"]) == (10, 6)
        assert first["classification"] == "Tumor" and first["holes"] == 1
        assert second["geometry_type"] == "MultiPolygon" and second["vertices"] == 8
        for key in ("properties", "id", "foreign_members"):
            assert (key in first) == (detail == 3)
    if detail == 3:
        assert first["id"] == "α" and first["properties"]["classification"] == {"name": "Tumor"}
        assert first["foreign_members"]["note"] == "feature metadata"
        assert report["foreign_members"]["project"] == "collection metadata"


def test_explicit_geojson_and_output_protection(annotations, tmp_path):
    args = ["inspect", str(annotations), "--input-format", "geojson", "-o"]
    output = tmp_path / "report.txt"
    result = CliRunner().invoke(main, [*args, str(output)])
    assert result.exit_code == 0, result.output
    assert output.read_text().strip() == GeoJSONInspector(annotations).render_text().strip()
    alias = tmp_path / "alias"
    alias.hardlink_to(annotations)
    original = annotations.read_bytes()
    for target in (annotations, alias):
        assert CliRunner().invoke(main, [*args, str(target)]).exit_code != 0
        assert annotations.read_bytes() == original


def test_mixed_and_empty_geojson_can_still_be_inspected(tmp_path):
    path = tmp_path / "mixed.geojson"
    point = {"type": "Feature", "properties": None,
             "geometry": {"type": "Point", "coordinates": [-3, 12]}}
    polygon = rectangle_feature([1, 1, 3, 5], name="ROI")
    for features in ([], [point], [polygon, point]):
        path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
        report = GeoJSONInspector(path, detail=2).report
        assert report["feature_count"] == len(features)
        assert report["crop_compatible"] is False
        assert [f["crop_compatible"] for f in report["features"]] == [
            f is polygon for f in features
        ]
    assert report["bounds"] == [-3, 1, 3, 12]


@pytest.mark.parametrize("bad", [
    '{"type":', '{"type":"Point","type":"Point","coordinates":[0,1]}',
    '{"type":"Point","coordinates":[NaN,1]}', '{"type":"Point","coordinates":[1e400,1]}',
])
def test_invalid_geojson_rejected_before_output(tmp_path, bad):
    path, output = tmp_path / "invalid.geojson", tmp_path / "report.json"
    path.write_text(bad)
    result = CliRunner().invoke(main, ["inspect", str(path), "--json", "-o", str(output)])
    assert result.exit_code != 0 and not output.exists()


def test_geojson_controls_escaped_only_for_terminal(tmp_path):
    name = "μm\x1b[2J\n\u202eend"
    path = tmp_path / "safe.geojson"
    path.write_text(json.dumps(rectangle_feature([1, 2, 4, 5], name=name)))
    inspector = GeoJSONInspector(path, detail=3)
    assert json.loads(inspector.to_json())["features"][0]["name"] == name
    text = inspector.render_text()
    assert "μm" in text and "\x1b" not in text and "\u202e" not in text


@pytest.fixture
def slide(tmp_path):
    path = tmp_path / "source.ome.tif"
    tifffile.imwrite(path, np.zeros((25, 40), dtype=np.uint16), ome=True, metadata={
        "axes": "YX", "PhysicalSizeX": .25, "PhysicalSizeY": .5,
    })
    return path


def test_against_checks_every_feature_and_protects_image(tmp_path, slide, monkeypatch):
    geo = tmp_path / "positions"
    boxes = [(0, 0, 40, 25), (39.9, 4, 41, 12), (-10, 3, 0, 6)]
    geo.write_text(json.dumps([rectangle_feature(b, name="") for b in boxes]))
    args = ["inspect", str(geo), "--against", str(slide), "-d", "2", "--json"]

    def no_pixels(*args, **kwargs):
        pytest.fail("GeoJSON inspection tried to decode pixels")

    monkeypatch.setattr(TiffPlaneReader, "_load_segment", no_pixels)
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 1, result.output
    report = json.loads(result.stdout)
    assert not report["crop_compatible"] and report["diagnostics"]
    image = report["against"]
    assert image["image_size"] == [40, 25] and image["pixel_size"] == [.25, .5, "µm"]
    assert [image[k] for k in ("inside", "partial", "outside")] == [1, 1, 1]
    assert [f["location"] for f in report["features"]] == ["inside", "partial", "outside"]
    assert [f["crop_compatible"] for f in report["features"]] == [True, False, False]
    target = tmp_path / "report.json"
    padded = CliRunner().invoke(main, [*args, "--pad-outside", "-o", str(target)])
    assert padded.exit_code == 1
    assert [f["crop_compatible"] for f in json.loads(target.read_text())["features"]] == [
        True, True, False,
    ]
    original = slide.read_bytes()
    alias = tmp_path / "alias"
    alias.symlink_to(slide)
    result = CliRunner().invoke(main, [*args, "-o", str(alias)])
    assert "protected" in result.output and alias.is_symlink() and slide.read_bytes() == original


@pytest.mark.parametrize("policy, expected", [
    ({}, [1, 3, 6, 15]),
    ({"padding": 3, "clip": True}, [0, 0, 9, 18]),
    ({"square": True, "padding": 2, "pad_outside": True}, [-4, 1, 12, 17]),
    ({"square": True, "clip": True}, None),
])
def test_checked_canvas_matches_real_export(tmp_path, slide, policy, expected):
    geo = tmp_path / "roi.geojson"
    geo.write_text(json.dumps(rectangle_feature((1.2, 3, 5.6, 14.9), name="test")))
    check = GeoJSONInspector(geo, against=slide, detail=2, **policy).report
    assert check["features"][0]["crop_bounds"] == expected
    assert check["crop_compatible"] == (expected is not None)
    output = tmp_path / "out.ome.tif"
    if expected is None:
        with pytest.raises(ValueError, match="square"):
            crop(slide, output, geojson=geo, **policy)
    else:
        actual = crop(slide, output, geojson=geo, tile_size=16, **policy)
        assert expected == actual["outputs"][0]["regions"][0]["bounds"]


def test_generated_annotations_check_their_own_series(tmp_path, slide):
    features = [rectangle_feature([i, 3, i + 12, 10], name="A") for i in (4, 20)]
    product = tmp_path / "pair.ome.tif"
    crop(slide, product, geojson=features, output_geojson=True, tile_size=16)
    args = ["inspect", str(tmp_path / "pair-series-01.geojson"), "--against", str(product)]
    wrong = CliRunner().invoke(main, args)
    assert wrong.exit_code == 1 and "dimensions or series" in wrong.output
    ok = CliRunner().invoke(main, [*args, "--series", "1", "--against-format", "ome_tiff"])
    assert ok.exit_code == 0 and "PASS" in ok.output
    assert "12 × 7" in ok.output


def test_missing_calibration_requires_override(tmp_path, annotations):
    uncalibrated = tmp_path / "uncalibrated.ome.tiff"
    tifffile.imwrite(uncalibrated, np.zeros((32, 48), dtype="uint8"), ome=True)
    report = GeoJSONInspector(annotations, against=uncalibrated).report
    assert report["against"]["inside"] == 3 and not report["crop_compatible"]
    assert "calibration" in report["diagnostics"][0]


def test_against_zarr_planes_and_store_safety(tmp_path, annotations):
    from zarr_fixture import fixture

    store = tmp_path / "store"
    fixture(store, data=np.zeros((2, 3, 2, 35, 31), dtype="uint16"), axes="tczyx", levels=1)
    args = ["inspect", str(annotations), "--against", str(store), "--json",
            "--z-index", "1", "--t-index", "1", "--require-image-type", "multichannel"]
    ok = CliRunner().invoke(main, args)
    assert ok.exit_code == 0, ok.output
    target = json.loads(ok.stdout)["against"]
    assert target["input_format"] == "ome_zarr" and target["image_size"] == [31, 35]
    assert target["z"] == target["t"] == 1
    output = store / "report.json"
    assert CliRunner().invoke(main, [*args, "-o", str(output)]).exit_code != 0
    assert not output.exists()


def test_ndpis_detection_and_member_safety(tmp_path, annotations):
    from ndpi_helpers import write_ndpi, write_set

    members = [write_ndpi(tmp_path / f"{i}.ndpi", np.zeros((32, 48), dtype="uint16"),
                          name=f"Marker {i}") for i in range(2)]
    manifest = write_set(tmp_path / "panel", *members)
    result = CliRunner().invoke(main, ["inspect", str(manifest), "--json"])
    assert result.exit_code == 0 and json.loads(result.stdout)["schema"].startswith("omeify.ndpis")
    before = members[1].read_bytes()
    check = CliRunner().invoke(main, ["inspect", str(annotations), "--against", str(manifest),
                                      "-o", str(members[1])])
    assert "protected" in check.output and members[1].read_bytes() == before


def test_invalid_option_combinations(annotations, slide):
    for options in (["--images"], ["--show-miti"], ["--series", "1"], ["--padding", "1"],
                    ["--against", str(slide), "--clip", "--pad-outside"]):
        assert CliRunner().invoke(main, ["inspect", str(annotations), *options]).exit_code == 2
    assert CliRunner().invoke(main, ["inspect", str(slide), "--against", str(slide)]).exit_code == 2


@pytest.mark.parametrize("change", [
    {"coordinate_system": "µm"}, {"series": False}, {"image_size": [25, 40]},
])
def test_bad_grid_fails_even_when_roi_fits(tmp_path, slide, change):
    geo = tmp_path / "guard.geojson"
    feature = rectangle_feature([1, 1, 8, 5], name="A")
    feature["omeify"] = {"coordinate_system": "level0_pixels", "image_size": [40, 25],
                         "series": 0, **change}
    geo.write_text(json.dumps(feature))
    check = GeoJSONInspector(geo, against=slide).report
    assert check["against"]["inside"] == 1 and not check["crop_compatible"]
    with pytest.raises(ValueError, match="GeoJSON"):
        crop(slide, tmp_path / "out.ome.tif", geojson=geo)


def test_bom_array_and_mixed_collection(tmp_path):
    geo = tmp_path / "rois"
    geometry = {"type": "GeometryCollection", "geometries": [
        {"type": "LineString", "coordinates": [[1, 1], [6, 3]]},
        rectangle_feature([2, 2, 4, 12], name="")["geometry"],
    ]}
    geo.write_text("[" + " " * 4096 + json.dumps({"type": "Feature", "geometry": geometry})
                   + "]", encoding="utf-8-sig")
    result = CliRunner().invoke(main, ["inspect", str(geo), "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["summary"]["vertices"] == 6 and report["bounds"] == [1, 1, 6, 12]
    assert not report["crop_compatible"]


def test_open_ring_is_reported_alongside_valid_features(tmp_path):
    geo = tmp_path / "rois.geojson"
    broken = rectangle_feature([1, 2, 6, 7], name="unclosed")
    broken["geometry"]["coordinates"][0].pop()
    good = rectangle_feature([4, 6, 7, 16], name="good")
    geo.write_text(json.dumps([broken, good]))
    report = GeoJSONInspector(geo, detail=2).report
    assert not report["crop_compatible"]
    assert "closed" in report["features"][0]["diagnostic"]
    assert report["features"][1]["crop_compatible"]
