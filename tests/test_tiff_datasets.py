"""Dataset and 2D readers agree on logical TIFF observations."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import tifffile
from ndpi_helpers import write_ndpi, write_set

from omeify import OMETiffWriter, open_dataset, open_image


@pytest.mark.parametrize("profile", ["tiff", "svs", "qptiff"])
@pytest.mark.parametrize("explicit", [False, True])
def test_planar_session_does_not_create_fictitious_z_or_t(tmp_path, profile, explicit):
    path = tmp_path / "image.tif"
    values = np.arange(3 * 32 * 48, dtype="uint8").reshape(32, 48, 3)
    options = {}
    if profile == "svs":
        options.update(description="Aperio Image Library v10|MPP = 0.5")
    if profile == "qptiff":
        options.update(
            description="<PerkinElmer-QPI-ImageDescription/>", software="PerkinElmer-QPI"
        )
    tifffile.imwrite(path, values, tile=(16, 16), photometric="rgb", metadata=None, **options)
    request = {"input_format": profile, "require_image_type": "rgb"} if explicit else {}
    with open_dataset(path, **request) as ds:
        assert ds.input_format == profile
        assert ds.shape == (1, 1, 32, 48, 3) and ds.axes == "TZYXS"
        assert ds.axis_info("Z") is ds.axis_info("T") is None
        assert ds.cache_info()["loads"] == 0
        with pytest.raises(ValueError, match="no z axis"):
            ds.plane(z=0)
        with ds.plane() as plane, open_image(path, **request) as image:
            assert plane.pixel_size == image.pixel_size
            assert plane.levels == image.levels
            np.testing.assert_array_equal(plane.read_region(1, 9, 4, 13), values[1:9, 4:13])
        np.testing.assert_array_equal(ds.read_block(1, 9, 4, 13)[0, 0], values[1:9, 4:13])
        assert ds.cache_info()["hits"] == 1


def _focal(path, values, *, offsets=(100, -100, 0)):
    write_ndpi(path, values[0], levels=[(a, 20) for a in values[1:]])
    with tifffile.TiffFile(path, mode="r+") as tiff:
        for page, offset in zip(tiff.pages, offsets, strict=True):
            page.tags[65424].overwrite(offset)
    return path


def test_focus_session_shared_handles_cache_offsets_and_lifetime(tmp_path, monkeypatch):
    data = np.arange(2 * 3 * 32 * 48, dtype="uint16").reshape(2, 3, 32, 48)
    paths = [_focal(tmp_path / f"{index}.ndpi", channel) for index, channel in enumerate(data)]
    path = write_set(tmp_path / "input.ndpis", *paths)
    session = open_dataset(path, cache_bytes=8192)
    with session as ds:
        assert ds.backing_paths == (path, *paths)
        assert ds.axes == "TCZYX" and ds.shape == (1, 2, 3, 32, 48)
        assert ds.cache_info()["loads"] == 0
        assert ds.axis_info("Z").coordinate(0) == pytest.approx(-.1)
        assert ds.axis_info("Z").scale == pytest.approx(.1)
        assert ds.axis_info("T") is None
        with pytest.raises(ValueError, match="explicit z"):
            ds.plane()
        with pytest.raises(IndexError):
            ds.plane(z=3)
        with pytest.raises(ValueError, match="no t axis"):
            ds.plane(t=0, z=0)

        def fail(*args, **kwargs):
            raise AssertionError("Unexpected new TIFF handle")

        with monkeypatch.context() as patch:
            patch.setattr(tifffile.TiffFile, "__init__", fail)
            result = ds.read_block(1, 5, 3, 17, z=slice(None), channels=[1, 0, 1])
            np.testing.assert_array_equal(result[0], data[[1, 0, 1]][:, [1, 2, 0], 1:5, 3:17])
            assert ds.cache_info()["loads"] == 6
            assert 0 < ds.cache_info()["resident_bytes"] <= 8192
            with ds.select(z=slice(1, 3)) as subset:
                assert subset.acquisition_plane(z=1)["FocusOffset"] == (100, "nm")
            ds.clear_cache()
            assert ds.cache_info()["resident_bytes"] == 0
            old = ds.plane(z=1)

    with session, pytest.raises(RuntimeError):
        old.open()


def test_renamed_ndpi_pyramid_and_irregular_offsets(tmp_path):
    pixels = np.arange(3 * 24 * 36 * 3, dtype="uint8").reshape(3, 24, 36, 3)
    path = _focal(tmp_path / "focus.ndpi", pixels, offsets=(80, -100, 0))
    renamed = path.rename(tmp_path / "image.tif")
    with open_dataset(renamed) as ds:
        assert ds.axis_info("Z").scale is None
        assert ds.acquisition_plane(z=2)["FocusOffset"] == (80, "nm")
        np.testing.assert_array_equal(ds.read_block(0, 24, 0, 36, z=2)[0, 0], pixels[0])

    image = pixels[0]
    path = write_ndpi(path, image, levels=[(image[::2, ::2], 10)])
    with open_dataset(path) as ds, ds.plane(native_level=1) as coarse:
        assert len(ds.levels) == 2
        assert coarse.pixel_size == ds.levels[0].plane_metadata.pixel_size.scaled(2)
        np.testing.assert_array_equal(coarse.asarray(), image[::2, ::2])


def test_nonextended_classic_tiff_with_ndpi_metadata(tmp_path):
    values = np.arange(64, dtype="uint16").reshape(8, 8)
    path = tmp_path / "classic.tif"
    tifffile.imwrite(path, values, metadata=None, extratags=[
        (271, "s", 0, "Hamamatsu", False), (65420, "I", 1, 1, False),
        (65421, "f", 1, 20, False),
    ])
    with open_dataset(path) as ds:
        assert not ds.acquisition_plane()
        assert ds.axis_info("Z").scale is None
        np.testing.assert_array_equal(ds.read_block(0, 8, 0, 8)[0, 0, 0], values)


def test_mismatched_focal_geometry_cannot_be_one_volume(tmp_path):
    plane = np.zeros((32, 48), dtype="uint16")
    path = _focal(tmp_path / "input.ndpi", [plane, plane[1:], plane])
    with pytest.raises(ValueError, match="focus planes disagree"):
        open_dataset(path).open()
    with open_image(path, z=0) as image:
        np.testing.assert_array_equal(image.asarray()[0], plane[1:])


@pytest.mark.parametrize("stack", [False, True])
def test_dataset_writer_roundtrip_honors_only_measured_sampling(tmp_path, stack):
    values = np.arange(3 * 24 * 48, dtype="uint16").reshape(3, 24, 48)
    path = tmp_path / "input.ndpi"
    dest = tmp_path / "output.ome.tif"
    source = _focal(path, values) if stack else write_ndpi(path, values[0])
    with open_dataset(source) as ds:
        z_axis = ds.axis_info("Z")
        writer = OMETiffWriter(dest, tile_size=16, pyramid_levels=0, compression="Deflate")
        report = writer.write_dataset(ds)
        assert report["image"]["z_origin_um"] is None
        assert report["image"]["time_origin_s"] is None
    with open_dataset(dest) as output:
        assert output.axis_info("Z") == replace(z_axis, origin=None)
        np.testing.assert_array_equal(
            output.read_block(0, 24, 0, 48, z=slice(None))[0],
            values[[1, 2, 0]] if stack else values[:1],
        )
