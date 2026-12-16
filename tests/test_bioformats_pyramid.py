"""Real TIFF regressions for ome/bioformats#4525, without a JVM dependency."""
from __future__ import annotations

import hashlib
import json
import warnings

import numpy as np
import pytest
import tifffile
from click.testing import CliRunner

from omeify import PixelSize, TiffInspector, open_dataset
from omeify.io import OMETiffLabelReader, OMETiffReader
from omeify.cli import main
from omeify.io import PyramidWarning
from omeify.io._tiff_sources.bioformats import _rounded_integer_step, is_bioformats_creator


@pytest.mark.parametrize("creator", [
    "OME Bio-Formats 6.12.0", "OME Bio-Formats 8.5.0", "OME Bio-Formats 9.0.0-rc5",
    "bioformats 7.1.0", " Bio Formats 6.0 ", "OME BIO-FORMATS", "Bio-Formats v9.0",
])
def test_creator_match(creator):
    assert is_bioformats_creator(creator)


@pytest.mark.parametrize("creator", [
    None, "", "tifffile", "not Bio-Formats 9.0.0", "Bio-Formats-compatible 1.0",
    "My exporter using Bio-Formats 9.0", "Bio-FormatsWrapper 1.0", "Bio-Formats compatible writer",
])
def test_other_creators_do_not_match(creator):
    assert not is_bioformats_creator(creator)


def write_pyramid(path, *, shapes=((97, 193), (48, 96), (24, 48)),
                  creator="OME Bio-Formats 6.12.0", axes="CYX", step=2,
                  calibration="copied", base_ome=True, flags=True,
                  byteorder="<", geometry=False):
    """Independent per-plane headers; full arrays encode plane and level identity."""
    h, w = shapes[0]
    rgb = axes == "YXS"
    prefix = {"YX": (), "CYX": (2,), "TCZYX": (2, 2, 2), "YXS": ()}[axes]
    plane_count = int(np.prod(prefix)) if prefix else 1
    shape = prefix + (h, w) + ((3,) if rgb else ())
    dtype = np.uint8 if rgb else np.uint16
    xml = tifffile.OmeXml(Creator=creator or "Other writer")
    xml.addimage(dtype, shape, (plane_count, 1, 1, h, w, 3 if rgb else 1), axes=axes,
                 **({"PhysicalSizeX": .5, "PhysicalSizeY": .75,
                     "PhysicalSizeXUnit": "µm", "PhysicalSizeYUnit": "µm"} if base_ome else {}))
    description = xml.tostring()
    if geometry:
        from lxml import etree
        from types import SimpleNamespace
        from omeify.utils.ome_geometry import attach_geometry
        root = etree.fromstring(description.encode())
        attach_geometry(root, root.findall(f"{{{etree.QName(root).namespace}}}Image"),
                        [SimpleNamespace(origin_yx=(0., 0.), pyramid_method="mean")])
        description = etree.tostring(root, encoding="unicode")
    arrays = []
    with tifffile.TiffWriter(path, byteorder=byteorder, bigtiff=True) as writer:
        for plane in range(plane_count):
            for level, (height, width) in enumerate(shapes):
                value = plane * 16 + level + 1
                arr = np.full((height, width, 3) if rgb else (height, width), value, dtype=dtype)
                if not level:
                    arrays.append(arr)
                options = {}
                if not level or calibration != "missing":
                    factor = (step**level if level and (
                        calibration == "correct" or (calibration == "mixed" and level == 2)
                        or (calibration == "mixed_planes" and plane % 2)
                    ) else 1)
                    # Exact rationals avoid writer-version-dependent float encoding noise.
                    options = dict(resolution=((20000, factor), (40000, 3 * factor)),
                                   resolutionunit="CENTIMETER")
                if calibration == "mixed_missing" and level == 2:
                    options = {}
                writer.write(arr, metadata=None, photometric="rgb" if rgb else "minisblack",
                             description=description.encode() if plane == level == 0 else None,
                             subifds=len(shapes)-1 if level == 0 else None,
                             subfiletype=int(flags) if level else 0,
                             tile=(16, 16), compression="deflate", **options)
    return np.stack(arrays).reshape(shape)


@pytest.mark.parametrize("shapes,step", [
    (((512, 1024), (256, 512), (128, 256), (64, 128)), 2),
    (((97, 193), (48, 96), (24, 48)), 2),
    (((97, 193), (49, 97), (25, 49)), 2),
    (((301, 599), (100, 199), (33, 66)), 3),
    (((301, 599), (76, 150), (19, 38)), 4),
])
@pytest.mark.parametrize("byteorder", ["<", ">"])
def test_recovery_preserves_stored_pixels_and_unknown_phase(tmp_path, shapes, step, byteorder):
    path = tmp_path / "copied.ome.tif"
    base = write_pyramid(path, shapes=shapes, step=step, byteorder=byteorder)
    digest = hashlib.sha256(path.read_bytes()).digest()
    with pytest.warns(PyramidWarning, match="Bio-Formats") as caught, OMETiffReader(path) as img:
        assert img.cache_info()["loads"] == 0
        assert len(img.levels) == len(shapes)
        assert len(img.dataset.levels) == len(shapes)
        np.testing.assert_array_equal(img.asarray(), base)
        for i, level in enumerate(img.levels):
            assert level.spatial_shape == shapes[i]
            assert level.downsample_yx == (float(step**i),) * 2
            assert level.pixel_size == PixelSize(.5 * step**i, .75 * step**i, "µm")
            if i:
                assert level.offset_yx is None and level.origin_yx is None
                np.testing.assert_array_equal(img.read_region(1, 3, 2, 5, level=i, channels=[1]),
                                              np.full((1, 2, 3), 17+i, np.uint16))
        assert img.inspect().report["series"][0]["pyramid"]["status"] == "recovered"
    assert len(caught) == 1
    assert hashlib.sha256(path.read_bytes()).digest() == digest


@pytest.mark.parametrize("calibration", ["mixed", "mixed_planes", "mixed_missing"])
@pytest.mark.parametrize("base_ome", [True, False])
def test_all_planes_share_one_recovered_grid(tmp_path, calibration, base_ome):
    path = tmp_path / "stack.ome.tif"
    base = write_pyramid(path, axes="TCZYX", calibration=calibration, base_ome=base_ome)
    with pytest.warns(PyramidWarning, match="Bio-Formats") as caught, open_dataset(path, input_format="ome_tiff") as ds:
        assert len(ds.levels) == 3
        for t in range(2):
            for z in range(2):
                with ds.plane(t=t, z=z) as img:
                    assert img.levels[2].pixel_size == PixelSize(2, 3, "µm")
                    np.testing.assert_array_equal(img.asarray(), base[t, :, z])
                with ds.plane(t=t, z=z, native_level=2) as img:
                    assert img.pixel_size == PixelSize(2, 3, "µm")
                    expected = np.array([((t*2+c)*2+z)*16+3 for c in range(2)])
                    np.testing.assert_array_equal(img.read_region(0, 1, 0, 2),
                                                  np.broadcast_to(expected[:, None, None], (2,1,2)))
    assert len(caught) == 1


@pytest.mark.parametrize("axes,reader", [("YXS", OMETiffReader), ("YX", OMETiffLabelReader)])
def test_rgb_and_label_readers_share_recovery(tmp_path, axes, reader):
    path = tmp_path / "other-layout.ome.tif"
    write_pyramid(path, axes=axes)
    with pytest.warns(PyramidWarning), reader(path) as img:
        assert img.axes == axes
        assert len(img.levels) == 3
        assert img.levels[2].offset_yx is None
        assert np.all(img.read_region(0, 2, 0, 3, level=2) == 3)


@pytest.mark.parametrize("kwargs", [
    {"creator": "Other writer"},
    {"creator": "Other writer referencing Bio-Formats 9.0"},
    {"shapes": ((4,4), (2,2))},  # Either 2x or 3x with rounding.
    {"shapes": ((97,193), (48,64))},  # Anisotropic reduction.
    {"shapes": ((96,192), (48,96), (12,24))},  # Changing factor.
    {"flags": False},
    {"geometry": True},
])
def test_unproved_or_authoritative_geometry_stays_native_only(tmp_path, kwargs):
    path = tmp_path / "no-recovery.ome.tif"
    write_pyramid(path, **kwargs)
    with pytest.warns(PyramidWarning, match="native level 0"), OMETiffReader(path) as img:
        assert len(img.levels) == 1
        assert img.inspect().report["series"][0]["pyramid"]["action"] == "native_only"
        with pytest.raises((ValueError, IndexError)):
            img.read_region(0,1,0,1,level=1)


@pytest.mark.parametrize("mutation", ["child_x", "child_xy", "native_x", "flag", "link"])
def test_other_plane_can_veto_recovery(tmp_path, mutation):
    path = tmp_path / "corrupt-stack.ome.tif"
    write_pyramid(path, axes="TCZYX")
    with tifffile.TiffFile(path, mode="r+") as tif:
        parent = tif.pages[-1].aspage()
        child = parent.pages[0].aspage()
        if mutation == "child_x":
            child.tags["XResolution"].overwrite((10000, 1))  # Y still copied.
        elif mutation == "child_xy":
            child.tags["XResolution"].overwrite((8000, 1))
            child.tags["YResolution"].overwrite((16000, 3))
        elif mutation == "native_x":
            parent.tags["XResolution"].overwrite((12345, 1))
        elif mutation == "flag":
            child.tags["NewSubfileType"].overwrite(0)
        else:
            parent.tags["SubIFDs"].overwrite((0, int(parent.subifds[1])))
    with pytest.warns(PyramidWarning, match="native level 0"), OMETiffReader(path, z=0, t=0) as img:
        assert len(img.levels) == 1


@pytest.mark.parametrize("calibration", ["correct", "missing"])
def test_noncontradictory_bioformats_files_are_unchanged(tmp_path, calibration):
    path = tmp_path / "ordinary.ome.tif"
    write_pyramid(path, calibration=calibration, shapes=((96,192),(48,96),(24,48)))
    with warnings.catch_warnings(record=True) as caught, OMETiffReader(path) as img:
        assert img.levels[2].downsample_yx == (4.,4.)
        assert img.inspect().report["series"][0]["pyramid"]["action"] == "none"
    assert not [w for w in caught if issubclass(w.category, PyramidWarning)]


def test_inspect_reports_written_and_effective_values_without_decoding(tmp_path, monkeypatch):
    path = tmp_path / "report.ome.tif"
    write_pyramid(path)
    def no_pixels(*args, **kwargs):
        raise AssertionError("inspection decoded image pixels")
    monkeypatch.setattr(tifffile.TiffPage, "asarray", no_pixels)
    monkeypatch.setattr(tifffile.TiffPageSeries, "asarray", no_pixels)
    with warnings.catch_warnings(record=True) as caught:
        inspector = TiffInspector(path, detail=0)
        p = inspector.report["series"][0]["pyramid"]
        assert inspector.validation_errors() == ()
        assert p["status"] == "recovered" and p["action"] == "recover_bioformats"
        assert p["usable_level_indices"] == [0,1,2] and p["rejected_level_indices"] == []
        first = p["issues"][0]
        assert first["code"] == "bioformats_copied_resolution"
        assert first["affected_plane_count"] == 2
        assert first["declared_pixel_size_um_yx"] == [.75,.5]
        assert first["effective_pixel_size_um_yx"] == [1.5,1.]
        assert first["declared_downsample_yx"] == [1.,1.]
        assert first["effective_downsample_yx"] == [2.,2.]
        assert "RECOVERED" in inspector.render_text()
        assert "written pixel size" in inspector.render_text()
        result = CliRunner().invoke(main, ["inspect", str(path), "--json"])
        assert result.exit_code == 0, result.output
        assert json.loads(result.output)["series"][0]["pyramid"] == p
    assert not caught


def test_strict_warning_filter_still_rejects_recovery(tmp_path):
    path = tmp_path / "strict.ome.tif"
    write_pyramid(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", PyramidWarning)
        with pytest.raises(PyramidWarning), OMETiffReader(path):
            pass


def test_actual_odd_sized_whole_slide_hierarchy_arithmetic():
    shapes = ((17091,58644),(8545,29322),(4272,14661),(2136,7330),
              (1068,3665),(534,1832),(267,916))
    assert _rounded_integer_step(shapes) == 2
    # Ambiguity must not be settled by a default factor or a huge candidate scan.
    with pytest.raises(ValueError, match="ambiguous"):
        _rounded_integer_step(((2**32-1,2**32-1),(1,1)))
