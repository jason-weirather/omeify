"""A source-wide pyramid verdict includes every mapped OME Z/T plane."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
import tifffile

from omeify import PixelSize, open_dataset
from omeify.io import OMETiffReader
from omeify.io import PyramidWarning


def write_stack(
    path: Path, *, calibration: str = "consistent", shape_yx: tuple[int, int] = (97, 193),
) -> np.ndarray:
    """Write independent per-plane tags under one explicit OME TCZYX mapping.

    A single tifffile stack write can share rational tag payloads between pages;
    independent writes let a test corrupt exactly one later plane's calibration.
    """
    height, width = shape_yx
    shape = (2, 2, 2, height, width)
    native = (np.arange(np.prod(shape), dtype=np.uint32).reshape(shape) % 251).astype("uint16")
    xml = tifffile.OmeXml()
    xml.addimage(
        native.dtype, shape, (8, 1, 1, height, width, 1), axes="TCZYX",
        PhysicalSizeX=0.5, PhysicalSizeY=0.75,
        PhysicalSizeXUnit="µm", PhysicalSizeYUnit="µm",
        PhysicalSizeZ=2.0, PhysicalSizeZUnit="µm", TimeIncrement=4.0,
    )
    with tifffile.TiffWriter(path) as writer:
        for ordinal, plane in enumerate(native.reshape(8, height, width)):
            writer.write(
                plane, photometric="minisblack", metadata=None, subifds=1,
                description=xml.tostring().encode("utf-8") if ordinal == 0 else None,
                tile=(16, 16), compression="deflate",
                resolution=(20000, 10000 / 0.75), resolutionunit="CENTIMETER",
            )
            options = ({} if calibration == "missing" else
                       {"resolution": (10000, 10000 / 1.5), "resolutionunit": "CENTIMETER"})
            writer.write(
                np.full((height // 2, width // 2), 254, dtype="uint16"), photometric="minisblack",
                metadata=None, subfiletype=1, tile=(16, 16), compression="deflate", **options,
            )
    return native


@pytest.mark.parametrize("calibration", ["consistent", "missing"])
def test_another_zt_plane_cannot_advertise_a_contradictory_reduced_scale(tmp_path, calibration):
    path = tmp_path / "other-plane-calibration.ome.tif"
    expected = write_stack(path, calibration=calibration)
    with tifffile.TiffFile(path, mode="r+") as tiff:
        child = tiff.pages[-1].aspage().pages[0].aspage()
        child.tags["ResolutionUnit"].overwrite(3)
        child.tags["XResolution"].overwrite((20000, 1))
        child.tags["YResolution"].overwrite((40000, 3))

    with pytest.warns(PyramidWarning) as caught, open_dataset(path, input_format="ome_tiff") as ds:
        assert len(ds.levels) == 1
        assert ds.cache_info()["loads"] == 0
        with ds.plane(z=1, t=1) as plane:
            np.testing.assert_array_equal(
                plane.read_region(1, 3, 2, 5), expected[1, :, 1, 1:3, 2:5],
            )
    assert len(caught) == 1
    assert "IFD 7" in str(caught[0].message)


def test_calibration_on_another_plane_does_not_invent_a_selected_transform(tmp_path):
    path = tmp_path / "other-plane-known.ome.tif"
    write_stack(path, calibration="missing")
    with tifffile.TiffFile(path, mode="r+") as tiff:
        child = tiff.pages[-1].aspage().pages[0].aspage()
        child.tags["ResolutionUnit"].overwrite(3)
        child.tags["XResolution"].overwrite((10000, 1))
        child.tags["YResolution"].overwrite((20000, 3))

    with warnings.catch_warnings(record=True) as caught, OMETiffReader(path, z=0, t=0) as reader:
        assert len(reader.levels) == 2
        assert reader.levels[1].pixel_size is None
        assert reader.levels[1].downsample_yx is None
        with reader.plane(z=1, t=1) as plane:
            np.testing.assert_array_equal(plane.read_region(0, 1, 0, 2, level=1),
                                          np.full((2, 1, 2), 254, dtype=np.uint16))
    assert not [item for item in caught if issubclass(item.category, PyramidWarning)]


def test_native_plane_corruption_outside_initial_selection_remains_fatal(tmp_path):
    path = tmp_path / "invalid-other-native.ome.tif"
    write_stack(path)
    with tifffile.TiffFile(path, mode="r+") as tiff:
        tiff.pages[-1].aspage().tags["ImageLength"].overwrite(96)
    with pytest.raises(ValueError, match="plane geometry|advertised|geometry"), \
            OMETiffReader(path, z=0, t=0):
        pass


def test_missing_subifd_on_another_plane_uses_native_fallback(tmp_path):
    path = tmp_path / "missing-other-subifd.ome.tif"
    expected = write_stack(path)
    with tifffile.TiffFile(path, mode="r+") as tiff:
        tiff.pages[-1].aspage().tags["SubIFDs"].overwrite(0)
    with pytest.warns(PyramidWarning), OMETiffReader(path, z=0, t=0) as reader:
        assert len(reader.levels) == 1
        with reader.plane(z=1, t=1) as plane:
            np.testing.assert_array_equal(plane.read_region(0, 2, 0, 2), expected[1, :, 1, :2, :2])


def test_authoritative_base_ome_calibration_ignores_other_plane_tiff_tags(tmp_path):
    path = tmp_path / "base-precedence.ome.tif"
    write_stack(path)
    with tifffile.TiffFile(path, mode="r+") as tiff:
        page = tiff.pages[-1].aspage()
        page.tags["XResolution"].overwrite((12345, 1))
        page.tags["YResolution"].overwrite((12345, 1))
    with (
        warnings.catch_warnings(record=True) as caught,
        open_dataset(path, input_format="ome_tiff") as ds,
    ):
        assert len(ds.levels) == 2
        with ds.plane(z=1, t=1) as plane:
            assert plane.pixel_size == PixelSize(0.5, 0.75, "µm")
            assert plane.levels[1].downsample_yx == (2.0, 2.0)
    assert not [item for item in caught if issubclass(item.category, PyramidWarning)]


def test_inference_cannot_override_independent_sampling_on_another_plane(tmp_path):
    path = tmp_path / "inference-calibration.ome.tif"
    write_stack(path, calibration="missing", shape_yx=(96, 192))
    with tifffile.TiffFile(path, mode="r+") as tiff:
        child = tiff.pages[-1].aspage().pages[0].aspage()
        child.tags["ResolutionUnit"].overwrite(3)
        child.tags["XResolution"].overwrite((2000000, 201))
        child.tags["YResolution"].overwrite((4000000, 603))

    # A declared factor of 2.01 fits the allowed edge rounding. It prevents
    # guessing an exact 2.0 for an uncalibrated plane but is not invalid itself.
    with warnings.catch_warnings(record=True) as caught, OMETiffReader(path, z=0, t=0) as reader:
        assert len(reader.levels) == 2
        assert reader.levels[1].pixel_size is None
        assert reader.levels[1].downsample_yx is None
        with reader.plane(z=1, t=1) as plane:
            np.testing.assert_array_equal(plane.read_region(0, 1, 0, 2, level=1),
                                          np.full((2, 1, 2), 254, dtype=np.uint16))
    assert not [item for item in caught if issubclass(item.category, PyramidWarning)]
    with OMETiffReader(path, z=1, t=1) as calibrated:
        assert calibrated.levels[1].downsample_yx == pytest.approx((2.01, 2.01))


def test_inference_requires_reduced_flags_on_every_mapped_plane(tmp_path):
    path = tmp_path / "inference-linkage.ome.tif"
    write_stack(path, calibration="missing", shape_yx=(96, 192))
    with tifffile.TiffFile(path, mode="r+") as tiff:
        child = tiff.pages[-1].aspage().pages[0].aspage()
        child.tags["NewSubfileType"].overwrite(0)
    with warnings.catch_warnings(record=True) as caught, OMETiffReader(path, z=0, t=0) as reader:
        assert len(reader.levels) == 2
        assert reader.levels[1].pixel_size is None
        assert reader.levels[1].downsample_yx is None
    assert not [item for item in caught if issubclass(item.category, PyramidWarning)]
