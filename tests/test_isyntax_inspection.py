"""Philips structural inspection from XML, independent of wavelet decoding."""

import json

import pytest
from click.testing import CliRunner
from isyntax_fixture import write_isyntax

from omeify import IsyntaxInspector, open_image
from omeify.cli import main


@pytest.fixture
def slide(tmp_path, monkeypatch):
    def forbid_decoder(*args, **kwargs):
        pytest.fail("Structural inspection must never open the native decoder")

    monkeypatch.setattr("omeify.io.isyntax._Decoder", forbid_decoder)
    path = tmp_path / "example.isyntax"
    write_isyntax(path)
    return path


def test_isyntax_structural_cli_and_level_geometry(slide):
    inspector = IsyntaxInspector(slide)
    report = inspector.report
    assert report["schema"] == "omeify.isyntax_inspect/1"
    assert report["format"] == "iSyntax" and report["format_version"] == "5.0"
    assert report["raster_pixels_examined"] is False
    assert report["data_offset"] == slide.read_bytes().index(b"\x04") + 1
    assert report["size_bytes"] == slide.stat().st_size
    assert {i["kind"] for i in report["scanned_images"]} == {"WSI", "LABELIMAGE", "MACROIMAGE"}
    (wsi,) = report["series"]
    assert wsi["level_count"] == 3 and wsi["is_pyramidal"]
    assert wsi["channel_names"] == ["RGB"] and wsi["axes"] == "YXS"
    assert wsi["physical_size"] == wsi["levels"][0]["physical_size"]
    for index, level in enumerate(wsi["levels"]):
        factor = 2 ** index
        assert level["index"] == index
        assert level["shape"] == [1024 // factor, 1536 // factor, 3]
        assert level["downsample_yx"] == [factor, factor]
        assert level["physical_size"] == {
            "x": {"value": 0.25 * factor, "unit": "µm"},
            "y": {"value": 0.5 * factor, "unit": "µm"},
            "z": None,
        }
    runner = CliRunner()
    result = runner.invoke(main, ["inspect", str(slide)])
    assert result.exit_code == 0, result.output
    assert "Series 0 (WSI): YXS uint8" in result.stdout
    assert "Level 2" in result.stdout and "X=1 µm, Y=2 µm" in result.stdout
    assert "LABELIMAGE" in result.stdout
    result = runner.invoke(main, ["inspect", str(slide), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == report


def test_isyntax_inspection_reuses_session_and_detaches(slide, monkeypatch):
    def forbid_reparse(*args, **kwargs):
        pytest.fail("An open session already holds the parsed header")

    with open_image(slide) as image:
        monkeypatch.setattr("omeify.isyntax_inspection.read_header", forbid_reparse)
        inspector = image.inspect()
        levels = inspector.report["series"][0]["levels"]
        assert [item["offset_yx"] for item in levels] == [list(lv.offset_yx) for lv in image.levels]
    slide.unlink()
    assert inspector.report["series"][0]["shape"] == [1024, 1536, 3]
    assert "Philips iSyntax" in str(inspector)


@pytest.mark.parametrize("detail", range(4))
def test_isyntax_storage_inventory_and_payload_exclusion(slide, detail):
    slide.write_bytes(slide.read_bytes().replace(
        b"PHILIPS</Attribute>",
        b'Example &lt;scanner&gt;</Attribute>'
        b'<Attribute Name="PIM_DP_UFS_BARCODE">PrivateIdentifier</Attribute>',
    ))
    inspector = IsyntaxInspector(slide, detail=detail)
    report = inspector.report
    assert not inspector.validation_errors()
    encoded = inspector.to_json()
    assert json.loads(encoded) == report
    assert "PrivateIdentifier" not in encoded
    assert "QUJDRA==" not in encoded and "YWJj" not in encoded
    assert ("Example <scanner>" in encoded) == (detail == 3)
    assert bool(report["series"][0]["levels"]) == (detail >= 1)
    wsi, macro, label = report["scanned_images"]
    assert macro["data_chars"] == label["data_chars"] == 4
    assert ("ranges" in wsi) == (detail >= 2)
    if detail >= 2:
        assert wsi["ranges"][:2] == [[11, 1, 1588], [23, 1, 1088]]
        assert wsi["dimensions"][0]["name"] == "x"
        assert wsi["table_kind"] == "block" and wsi["table_chars"] > 0
        assert wsi["block_count"] == 48 and wsi["block_shape_yx"] == [128, 128]
        assert wsi["compression_methods"] == ["16"]
        assert "Block table" in str(inspector)
    if detail == 3:
        assert "&lt;scanner&gt;" in inspector.render_html()
        assert report["metadata"]["DICOM_MANUFACTURER"] == "Example <scanner>"
        assert "Exam…" in str(IsyntaxInspector(slide, detail=3, max_text_length=5))


def test_isyntax_unavailable_wsi_keeps_native_inventory(slide):
    slide.write_bytes(slide.read_bytes().replace(b">WSI<", b">OTHER<"))
    inspector = IsyntaxInspector(slide)
    assert inspector.report["series"] == []
    assert inspector.report["diagnostics"]
    assert "Diagnostic" in str(inspector) and "LABELIMAGE" in str(inspector)
    assert not inspector.validation_errors()


def test_isyntax_unknown_calibration(slide):
    slide.write_bytes(slide.read_bytes().replace(b"MicroMeter", b"UnknownUnit"))
    inspector = IsyntaxInspector(slide)
    (wsi,) = inspector.report["series"]
    assert wsi["physical_size"] is None
    assert all(level["physical_size"] is None for level in wsi["levels"])
    assert "XY calibration unavailable" in str(inspector)


def test_isyntax_cluster_table_and_icc_payload(slide):
    xml = slide.read_bytes().replace(b">5.0<", b">100.4<")
    xml = xml.replace(b"UFS_IMAGE_BLOCK_HEADER_TABLE", b"UFS_IMAGE_CLUSTER_HEADER_TABLE")
    xml = xml.replace(b">16<", b">19<").replace(
        b">WSI</Attribute>",
        b'>WSI</Attribute><Attribute Name="DICOM_ICCPROFILE">SEVM TE8=</Attribute>',
    )
    slide.write_bytes(xml)
    inspector = IsyntaxInspector(slide, detail=3)
    assert not inspector.report["diagnostics"]
    wsi = inspector.report["scanned_images"][0]
    assert wsi["icc_bytes"] == 5 and wsi["table_kind"] == "cluster"
    assert wsi["compression_methods"] == ["19"]
    assert "Cluster table" in str(inspector)
    assert "SEVM" not in inspector.to_json()
