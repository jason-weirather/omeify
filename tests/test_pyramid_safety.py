"""Readable native pixels survive contradictory reduced-resolution metadata.

All fixtures are real tiled TIFFs. Distinct reduced pixels make accidental level
substitution visible, and multi-axis fixtures check the shared dataset path.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import imagecodecs
import numpy as np
import pytest
import tifffile

from omeify import PixelSize, convert, open_dataset
from omeify.io import OMETiffLabelReader, OMETiffReader
from omeify.io import PyramidWarning
from omeify.io.source_reader import source_reader


def write_pyramid(
    path: Path, *, axes: str = "CYX", calibration: str = "conflicting", levels: int = 3,
) -> np.ndarray:
    """Use a rounded twofold ladder with per-level physical tags or unknown geometry."""
    shape = {
        "CYX": (3, 97, 193), "TCZYX": (2, 2, 2, 97, 193),
        "YXS": (97, 193, 3), "YX": (97, 193),
    }[axes]
    dtype = np.uint8 if axes == "YXS" else np.uint16
    native = (np.arange(np.prod(shape), dtype=np.uint32).reshape(shape) % 251).astype(dtype)
    metadata = {
        "axes": axes, "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.75,
        "PhysicalSizeXUnit": "µm", "PhysicalSizeYUnit": "µm",
    }
    if "C" in axes:
        metadata["Channel"] = {"Name": [f"Signal {i}" for i in range(shape[axes.index("C")])]}
    if "Z" in axes:
        metadata.update(PhysicalSizeZ=2.0, PhysicalSizeZUnit="µm", TimeIncrement=4.0)
    with tifffile.TiffWriter(path, ome=True) as writer:
        for index in range(levels):
            current_shape = list(shape)
            current_shape[axes.index("Y")] //= 2**index
            current_shape[axes.index("X")] //= 2**index
            pixels = native if index == 0 else np.full(current_shape, 253 + index, dtype=dtype)
            options = {}
            if index == 0 or calibration != "missing":
                factor = 2**index if calibration == "consistent" else 1
                options.update(resolution=(20000 / factor, (10000 / 0.75) / factor),
                               resolutionunit="CENTIMETER")
            writer.write(
                pixels, tile=(16, 16), compression="deflate",
                photometric="rgb" if axes == "YXS" else "minisblack",
                subifds=levels - 1 if index == 0 else None,
                subfiletype=1 if index else 0,
                metadata=metadata if index == 0 else None, **options,
            )
    return native


@pytest.mark.parametrize("kind", ["multichannel", "rgb", "label", "source_reader"])
def test_conflicting_pyramid_warns_and_exposes_only_unchanged_native_pixels(tmp_path, kind):
    path = tmp_path / "conflicting.ome.tif"
    axes = {"rgb": "YXS", "label": "YX"}.get(kind, "CYX")
    expected = write_pyramid(path, axes=axes)
    reader = (OMETiffLabelReader(path) if kind == "label" else
              source_reader(path, input_format="ome_tiff") if kind == "source_reader" else
              OMETiffReader(path))
    with pytest.warns(PyramidWarning, match="[Pp]yramid") as caught, reader as image:
        assert len(image.levels) == 1
        assert image.levels[0].index == 0
        assert image.pixel_size == PixelSize(0.5, 0.75, "µm")
        assert image.levels[0].downsample_yx == (1.0, 1.0)
        np.testing.assert_array_equal(image.asarray(), expected)
        np.testing.assert_array_equal(image.read_region(0, 2, 0, 3),
                                      expected[:, :2, :3] if axes == "CYX" else
                                      expected[:2, :3])
        for level in (1, 2):
            with pytest.raises((IndexError, ValueError), match="[Ll]evel|[Pp]yramid"):
                image.read_region(0, 1, 0, 1, level=level)
    assert len(caught) == 1
    assert "0" in str(caught[0].message)


def test_one_bad_level_quarantines_the_reduced_pyramid(tmp_path):
    path = tmp_path / "mixed.ome.tif"
    native = write_pyramid(path, calibration="consistent")
    # Only the deepest SubIFD is wrong; a partially retained ladder is not exposed.
    with tifffile.TiffFile(path, mode="r+") as tiff:
        for page in tiff.series[0].levels[2].pages:
            page = page.aspage()
            page.tags["XResolution"].overwrite((20000, 1))
            page.tags["YResolution"].overwrite((40000, 3))
    with pytest.warns(PyramidWarning, match="[Pp]yramid"), OMETiffReader(path) as image:
        assert len(image.levels) == 1
        np.testing.assert_array_equal(image.asarray(), native)


def test_fallback_is_metadata_only_and_regional_reads_do_not_materialize_a_slide(
    tmp_path, monkeypatch,
):
    path = tmp_path / "regional.ome.tif"
    native = write_pyramid(path)

    def forbid_materialization(*_args, **_kwargs):
        raise AssertionError("Pyramid fallback must not materialize a TIFF page or series")

    monkeypatch.setattr(tifffile.TiffPage, "asarray", forbid_materialization)
    monkeypatch.setattr(tifffile.TiffPageSeries, "asarray", forbid_materialization)
    with (
        pytest.warns(PyramidWarning, match="[Pp]yramid"),
        OMETiffReader(path, cache_bytes=8192) as image,
    ):
        assert image.cache_info()["loads"] == 0
        actual = image.read_region(17, 21, 35, 40, channels=[2, 0, 2])
        np.testing.assert_array_equal(actual, native[[2, 0, 2], 17:21, 35:40])
        assert image.cache_info()["resident_bytes"] <= 8192
        assert image.cache_info()["loads"] == 2


def test_fallback_is_shared_by_dataset_planes_blocks_and_borrowed_views(tmp_path):
    path = tmp_path / "stack.ome.tif"
    native = write_pyramid(path, axes="TCZYX")
    with (
        pytest.warns(PyramidWarning, match="[Pp]yramid") as caught,
        open_dataset(path, input_format="ome_tiff") as dataset,
    ):
        assert len(dataset.levels) == 1
        assert dataset.shape == native.shape
        assert dataset.axis_info("Z").scale == 2.0
        assert dataset.axis_info("T").scale == 4.0
        np.testing.assert_array_equal(
            dataset.read_block(3, 8, 4, 10, t=slice(None), z=slice(None), channels=[1, 0]),
            native[:, [1, 0], :, 3:8, 4:10],
        )
        with dataset.plane(z=1, t=1) as plane:
            assert len(plane.levels) == 1
            np.testing.assert_array_equal(plane.asarray(), native[1, :, 1])
            with plane.crop(4, 10, 5, 12) as crop:
                assert len(crop.levels) == 1
                np.testing.assert_array_equal(crop.asarray(), native[1, :, 1, 4:10, 5:12])
            with pytest.raises((IndexError, ValueError), match="[Ll]evel|[Pp]yramid"):
                plane.read_region(0, 1, 0, 1, level=1)
        with pytest.raises((IndexError, ValueError), match="[Ll]evel|[Pp]yramid"):
            dataset.plane(z=0, t=0, native_level=1)
        with pytest.raises((IndexError, ValueError), match="[Ll]evel|[Pp]yramid"):
            dataset.read_block(0, 1, 0, 1, z=0, t=0, native_level=1)
    assert len(caught) == 1


def test_reader_plane_navigation_does_not_repeat_fallback_warning(tmp_path):
    path = tmp_path / "reader-stack.ome.tif"
    native = write_pyramid(path, axes="TCZYX")
    with (
        pytest.warns(PyramidWarning, match="[Pp]yramid") as caught,
        OMETiffReader(path, z=0, t=0) as reader,
    ):
        for t in range(2):
            for z in range(2):
                with reader.plane(t=t, z=z) as plane:
                    assert len(plane.levels) == 1
                    np.testing.assert_array_equal(plane.read_region(1, 5, 2, 6),
                                                  native[t, :, z, 1:5, 2:6])
    assert len(caught) == 1


@pytest.mark.parametrize("axes", ["CYX", "YXS", "TCZYX"])
def test_convert_rebuilds_from_native_and_preserves_all_axes(tmp_path, axes):
    source, output = tmp_path / "source.ome.tif", tmp_path / "rebuilt.ome.tif"
    native = write_pyramid(source, axes=axes)
    with pytest.warns(PyramidWarning, match="[Pp]yramid"):
        convert(source, output, input_format="ome_tiff", compression="Deflate",
                tile_size=16, pyramid_levels=2, max_workers=1, cache_directory=tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with open_dataset(output, input_format="ome_tiff") as dataset:
            assert len(dataset.levels) == 3
            assert dataset.levels[1].plane_metadata.pixel_size == PixelSize(1.0, 1.5, "µm")
            if axes == "TCZYX":
                assert dataset.shape == native.shape
                assert dataset.axis_info("Z").scale == 2.0
                assert dataset.axis_info("T").scale == 4.0
                for t in range(2):
                    for z in range(2):
                        with dataset.plane(t=t, z=z) as image:
                            np.testing.assert_array_equal(image.asarray(), native[t, :, z])
            else:
                with dataset.plane() as image:
                    np.testing.assert_array_equal(image.asarray(), native)
    assert not caught


@pytest.mark.parametrize("calibration,levels", [("consistent", 3), ("missing", 3),
                                               ("conflicting", 1)])
def test_good_unknown_and_nonpyramidal_inputs_do_not_trigger_fallback(
    tmp_path, calibration, levels,
):
    path = tmp_path / "usable.ome.tif"
    write_pyramid(path, calibration=calibration, levels=levels)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with OMETiffReader(path) as image:
            assert len(image.levels) == levels
            if calibration == "missing":
                assert all(level.downsample_yx is None for level in image.levels[1:])
            elif levels > 1:
                assert image.levels[1].downsample_yx == pytest.approx((2.0, 2.0))
                np.testing.assert_array_equal(image.read_region(0, 2, 0, 3, level=1),
                                              np.full((3, 2, 3), 254, np.uint16))
    assert not caught


def test_native_metadata_failure_is_not_suppressed_by_a_pyramid_fallback(tmp_path):
    path = tmp_path / "invalid-native.ome.tif"
    write_pyramid(path)
    xml = tifffile.tiffcomment(path)
    assert 'PhysicalSizeX="0.5"' in xml
    changed = xml.replace('PhysicalSizeX="0.5"', 'PhysicalSizeX="-0.5"').encode("utf-8")
    tifffile.tiffcomment(path, changed)
    with (
        pytest.raises(ValueError, match="[Pp]ixel|positive|[Ss]cale|[Ss]ize"),
        OMETiffReader(path),
    ):
        pass


def test_native_decode_failure_still_raises_after_pyramid_fallback(tmp_path):
    path = tmp_path / "corrupt-native.ome.tif"
    write_pyramid(path)
    with tifffile.TiffFile(path) as tiff:
        offset, count = tiff.pages[0].dataoffsets[0], tiff.pages[0].databytecounts[0]
    with path.open("r+b") as file:
        file.seek(offset)
        file.write(b"\0" * count)
    with (
        pytest.warns(PyramidWarning, match="[Pp]yramid"),
        OMETiffReader(path) as image,
        pytest.raises(imagecodecs.DeflateError),
    ):
        image.read_region(0, 1, 0, 1)


def test_tiny_pyramid_with_copied_unit_scale_is_not_excused_as_rounding(tmp_path):
    path = tmp_path / "tiny-conflicting.ome.tif"
    native = np.array([[1, 2], [3, 4]], dtype=np.uint16)
    with tifffile.TiffWriter(path, ome=True) as writer:
        for index, pixels in enumerate((native, np.array([[99]], dtype=np.uint16))):
            writer.write(
                pixels, tile=(16, 16), photometric="minisblack",
                subifds=1 if index == 0 else None, subfiletype=index,
                resolution=(20000, 20000), resolutionunit="CENTIMETER",
                metadata={"axes": "YX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5}
                if index == 0 else None,
            )
    with pytest.warns(PyramidWarning), OMETiffReader(path) as image:
        assert len(image.levels) == 1
        np.testing.assert_array_equal(image.asarray(), native)


@pytest.mark.parametrize("kind", ["image", "dataset"])
def test_warning_promoted_to_error_rolls_back_open_and_allows_reopening(
    tmp_path, monkeypatch, kind,
):
    path = tmp_path / "strict-warning.ome.tif"
    native = write_pyramid(path)
    closed_handles = []
    close = tifffile.TiffFile.close

    def record_close(tiff):
        handle = tiff.filehandle
        close(tiff)
        closed_handles.append(handle)

    monkeypatch.setattr(tifffile.TiffFile, "close", record_close)
    reader = OMETiffReader(path) if kind == "image" else open_dataset(path, input_format="ome_tiff")
    with warnings.catch_warnings():
        warnings.simplefilter("error", PyramidWarning)
        with pytest.raises(PyramidWarning):
            reader.open()
    assert closed_handles and all(handle.closed for handle in closed_handles)
    assert not reader.is_open
    with pytest.raises(RuntimeError, match="[Cc]losed|session"):
        _ = reader.levels
    with pytest.warns(PyramidWarning) as caught, reader:
        assert len(reader.levels) == 1
        if kind == "image":
            np.testing.assert_array_equal(reader.asarray(), native)
        else:
            with reader.plane() as plane:
                np.testing.assert_array_equal(plane.asarray(), native)
    assert len(caught) == 1
    assert not reader.is_open
    assert all(handle.closed for handle in closed_handles)
