"""CZI input: real container decoding, scientific semantics, and public workflows.

These deterministic fixtures require the ordinary czifile/imagecodecs stack.
Public instrument examples are additionally exercised by examples/czi_smoke.py.
"""
from __future__ import annotations

import itertools
import json
import struct

import numpy as np
import pytest
import tifffile
import zarr
from click.testing import CliRunner
from czi_fixture import Block, write_blocks, write_czi
from czifile import CziFile, CziSubBlockSegmentData

from omeify import OMEZarrWriter, PixelSize, convert, crop, extract_rgb, mutate, open_dataset
from omeify.io import CZIReader
from omeify.cli import main
from omeify.czi_inspection import CziInspector, has_czi_signature
from omeify.reports import validate_report


def stack_values():
    t, c, z, y, x = np.indices((2, 3, 4, 17, 19))
    return (20000*t + 4000*c + 500*z + 19*y + x).astype(np.uint16)


@pytest.mark.parametrize("dtype", ("uint8", "uint16", "int32", "float32", "float64"))
@pytest.mark.parametrize("compression", ("none", "zstd"))
def test_native_scalar_dtype_and_regional_values(tmp_path, dtype, compression):
    pixels = (np.arange(2*17*19).reshape(2, 17, 19) % 79).astype(dtype)
    if np.dtype(dtype).kind in "if":
        pixels -= 35
    if np.dtype(dtype).kind == "f":
        pixels /= 3
    path = tmp_path / "signal.czi"
    write_czi(path, pixels, axes="CYX", tile_shape=(8, 11), compression=compression,
              channel_names=("DAPI", "CD3"), start={"X": -31, "Y": 64})
    with CZIReader(path) as image:
        assert image.axes == "CYX"
        assert image.image_type == "multichannel"
        assert image.dtype == np.dtype(dtype)
        assert image.channel_names == ("DAPI", "CD3")
        assert image.pixel_size == PixelSize(.5, .75, "µm")
        actual = image.read_region(3, 17, 6, 19, channels=[1, 0, 1])
        np.testing.assert_array_equal(actual, pixels[[1, 0, 1], 3:17, 6:19])
        assert actual.flags.owndata and actual.flags.c_contiguous
        actual[:] = 0
        np.testing.assert_array_equal(image.asarray(), pixels)


@pytest.mark.parametrize("axes", ["".join(p) + "YX" for p in itertools.permutations("TCZ")])
def test_canonical_dataset_axes_and_nonzero_acquisition_indices(tmp_path, axes):
    expected = stack_values()
    stored = expected.transpose(["TCZYX".index(axis) for axis in axes])
    path = tmp_path / "stack.czi"
    write_czi(path, stored, axes=axes, start={"X": -21, "Y": 14, "Z": 5, "T": 7},
              channel_names=("DAPI", "CD3", "CD8"), compression="zstd")
    with open_dataset(path, input_format="czi") as dataset:
        assert dataset.axes == "TCZYX"
        assert dataset.shape == expected.shape
        assert dataset.axis_info("Z").scale == pytest.approx(2)
        assert dataset.axis_info("T").scale == pytest.approx(4)
        np.testing.assert_array_equal(
            dataset.read_block(0, 17, 0, 19, z=slice(None), t=slice(None)), expected,
        )
        with dataset.plane(z=2, t=1) as plane:
            np.testing.assert_array_equal(
                plane.read_region(3, 9, 4, 11), expected[1, :, 2, 3:9, 4:11],
            )


def test_plane_choice_and_shared_source_lifetime(tmp_path):
    path = tmp_path / "stack.czi"
    expected = stack_values()
    write_czi(path, expected, compression="zstd")
    with pytest.raises(ValueError, match="explicit|select"):
        CZIReader(path).open()
    reader = CZIReader(path, z=1, t=0).open()
    sibling = reader.plane(z=2, t=1).open()
    result = sibling.asarray()
    np.testing.assert_array_equal(result, expected[1, :, 2])
    sibling.close()
    assert reader.is_open
    stale = reader.plane(z=0, t=0).open()
    reader.close()
    reader.open()
    with pytest.raises(RuntimeError, match="closed|session"):
        stale.read_region(0, 1, 0, 1)
    stale.close()
    assert reader.is_open
    reader.close()
    assert result.flags.owndata


def test_native_blocks_spanning_tcz_are_sliced_exactly(tmp_path):
    expected = stack_values()
    path = tmp_path / "chunked-tcz.czi"
    write_blocks(path, [Block(expected, axes="TCZYX", compression="zstd",
                             indices=(("T", 7), ("C", 3), ("Z", 5)))],
                 channel_names=("Duplicate", "Duplicate", "CD8"), channel_start=3)
    # A single native subblock stores all TCZ coordinates. Integer selections
    # must choose pixels inside that block, rather than match only its start.
    with open_dataset(path, input_format="czi", cache_bytes=0) as dataset:
        assert dataset.channel_names == ("Duplicate", "Duplicate", "CD8")
        for t, z in ((0, 0), (1, 3), (1, 2)):
            with dataset.plane(t=t, z=z) as plane:
                for _ in range(2):
                    actual = plane.read_region(3, 12, 4, 16, channels=[2, 0, 2])
                    np.testing.assert_array_equal(actual, expected[t, [2, 0, 2], z, 3:12, 4:16])
        assert dataset.cache_info()["resident_bytes"] == 0


def test_absent_native_axes_remain_distinct_from_declared_singletons(tmp_path):
    values = np.arange(2*5*7, dtype=np.uint16).reshape(2, 5, 7)
    path = tmp_path / "absent-zt.czi"
    write_czi(path, values, axes="CYX", z_spacing_um=None, time_increment_s=None)
    with open_dataset(path, input_format="czi") as dataset:
        assert dataset.axis_info("Z") is None and dataset.axis_info("T") is None
        assert dataset.axes == "TCZYX" and dataset.shape == (1, 2, 1, 5, 7)
        np.testing.assert_array_equal(dataset.read_block(0, 5, 0, 7), values[None, :, None])
        with dataset.plane() as plane:
            np.testing.assert_array_equal(plane.asarray(), values)
        for selected in ({"z": 0}, {"t": 0}):
            with pytest.raises(ValueError, match="no .*axis"):
                dataset.plane(**selected)
            with pytest.raises(ValueError, match="no .*axis"):
                CZIReader(path, **selected).open()
    singleton = tmp_path / "singleton-zt.czi"
    write_czi(singleton, values[None, :, None], z_spacing_um=None, time_increment_s=None)
    with open_dataset(singleton, input_format="czi") as dataset:
        assert dataset.axis_info("Z").size == dataset.axis_info("T").size == 1
        with dataset.plane(t=0, z=0) as plane:
            np.testing.assert_array_equal(plane.asarray(), values)


def test_series_are_ordinals_and_singleton_extra_axes_are_squeezed(tmp_path):
    first = np.arange(8*11, dtype=np.uint16).reshape(1, 1, 8, 11)
    second = np.full((1, 1, 5, 7), 991, dtype=np.uint16)
    path = tmp_path / "scenes.czi"
    write_czi(path, {12: second, 3: first}, axes="BCYX", channel_names=("Signal",))
    for series, expected in enumerate((first, second)):
        with CZIReader(path, series=series) as image:
            np.testing.assert_array_equal(image.asarray().reshape(expected.shape), expected)
    with pytest.raises((IndexError, ValueError), match="series|scene"):
        CZIReader(path, series=2).open()
    report = CziInspector(path).report
    assert [item["scene_coordinate"] for item in report["series"]] == [3, 12]


@pytest.mark.parametrize("dtype", ("uint8", "uint16", "float32"))
@pytest.mark.parametrize("compression", ("none", "zstd"))
def test_packed_bgr_is_rgb_samples_and_preserves_native_dtype(tmp_path, dtype, compression):
    y, x = np.indices((17, 19))
    expected = np.stack((x+1, y+30, x+y+80), axis=-1).astype(dtype)
    path = tmp_path / "rgb.czi"
    write_czi(path, expected, axes="YXS", tile_shape=(8, 9), compression=compression)
    with CZIReader(path) as image:
        assert image.image_type == "rgb"
        assert image.axes == "YXS" and image.channel_count == 1
        assert image.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(image.read_region(2, 16, 4, 19), expected[2:16, 4:19])


def test_mosaic_overlap_order_holes_and_nonzero_origin(tmp_path):
    path = tmp_path / "mosaic.czi"
    # Store the higher-index tile first; spatial composition still follows M.
    write_blocks(path, [
        Block(np.full((4, 4), 22, np.uint16), xy=(-2, 12), mosaic=9),
        Block(np.full((4, 4), 11, np.uint16), xy=(-4, 10), mosaic=2),
        Block(np.full((2, 2), 33, np.uint16), xy=(4, 10), mosaic=12),
    ])
    expected = np.zeros((6, 10), np.uint16)
    expected[0:4, 0:4] = 11
    expected[2:6, 2:6] = 22
    expected[0:2, 8:10] = 33
    with CZIReader(path) as image:
        np.testing.assert_array_equal(image.asarray().reshape(6, 10), expected)
        np.testing.assert_array_equal(
            image.read_region(1, 5, 3, 9).reshape(4, 6), expected[1:5, 3:9],
        )


@pytest.mark.parametrize("rgb", (False, True))
def test_native_validity_mask_preserves_earlier_mosaic_pixels(tmp_path, rgb):
    path = tmp_path / "masked.czi"
    shape = (6, 10, 3) if rgb else (6, 10)
    base = np.full(shape, 11, dtype=np.uint8 if rgb else np.uint16)
    foreground = np.full((4, 6, 3) if rgb else (4, 6), 22, dtype=base.dtype)
    if rgb:
        weights = np.array([1, 2, 3], dtype=base.dtype)
        base *= weights
        foreground *= weights
    mask = np.indices((4, 6)).sum(axis=0) % 2 == 0
    write_blocks(path, [Block(base, xy=(-4, 10), mosaic=0),
                        Block(foreground, xy=(-1, 12), mosaic=1, mask=mask)])
    with CziFile(path) as independent:
        np.testing.assert_array_equal(list(independent.subblocks())[1].mask(), mask)
    expected = base.copy()
    expected[2:6, 3:9][mask] = foreground[mask]
    with CZIReader(path) as image:
        np.testing.assert_array_equal(image.asarray(), expected)
        np.testing.assert_array_equal(image.read_region(1, 5, 2, 9), expected[1:5, 2:9])


@pytest.mark.parametrize("damage", ("invalid_representation", "short_header"))
def test_recognized_but_invalid_mask_cannot_be_treated_as_all_valid(tmp_path, damage):
    path = tmp_path / "bad-mask.czi"
    write_blocks(path, [Block(np.ones((5, 7), np.uint16), mask=np.ones((5, 7), bool))])
    with CziFile(path) as independent:
        block = next(independent.subblocks())
        type_offset = block.data_offset + block.data_size + 20 + 8
        attachment_size_offset = block.segment.data_offset + 4
        assert block.mask().all()
    with path.open("r+b") as handle:
        if damage == "invalid_representation":
            handle.seek(type_offset)
            handle.write(struct.pack("<I", 1))  # unsupported declared mask representation
        else:
            handle.seek(attachment_size_offset)
            handle.write(struct.pack("<i", 16))  # recognized GUID, missing mask payload
    with CZIReader(path) as image, pytest.raises((ValueError, NotImplementedError), match="mask"):
        image.read_region(0, 5, 0, 7)


def test_open_and_inspect_never_decode_pixels_and_signature_ignores_suffix(tmp_path, monkeypatch):
    path = tmp_path / "actually_czi.tiff"
    write_czi(path, np.zeros((11, 13), np.uint16), axes="YX")
    def fail(*args, **kwargs):
        raise AssertionError("metadata operation decoded raster pixels")
    monkeypatch.setattr(CziSubBlockSegmentData, "data", fail)
    with CZIReader(path) as image:
        assert image.shape[-2:] == (11, 13)
    assert has_czi_signature(path)
    inspector = CziInspector(path)
    report = json.loads(inspector.to_json())
    assert not inspector.validation_errors()
    assert report["format"] == "CZI" and report["raster_pixels_examined"] is False
    assert report["metadata_xml"] is None
    assert "CZI_PRIVATE_PATIENT_SENTINEL" not in inspector.to_json()
    assert "CZI_PRIVATE_PATIENT_SENTINEL" in CziInspector(path, detail=3).report["metadata_xml"]
    result = CliRunner().invoke(main, ["inspect", str(path), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["format"] == "CZI"
    false_czi = tmp_path / "actually_tiff.czi"
    tifffile.imwrite(false_czi, np.zeros((2, 3), np.uint16), metadata=None)
    assert not has_czi_signature(false_czi)


def test_regional_reads_decode_intersecting_blocks_and_obey_cache_budget(tmp_path, monkeypatch):
    path = tmp_path / "tiled.czi"
    expected = stack_values()
    write_czi(path, expected, tile_shape=(8, 11), compression="zstd")
    calls = []
    decode = CziSubBlockSegmentData.data
    def observed(block, *args, **kwargs):
        entry = block.directory_entry
        coordinates = dict(zip(entry.dims, entry.start, strict=True))
        calls.append(coordinates)
        return decode(block, *args, **kwargs)
    monkeypatch.setattr(CziSubBlockSegmentData, "data", observed)
    with CZIReader(path, z=2, t=1, cache_bytes=8192) as image:
        actual = image.read_region(2, 6, 3, 9, channels=[1])
        np.testing.assert_array_equal(actual, expected[1, 1:2, 2, 2:6, 3:9])
        assert calls and all(c["T"] == 1 and c["C"] == 1 and c["Z"] == 2
                             and c["Y"] == 0 and c["X"] == 0 for c in calls)
        count = len(calls)
        np.testing.assert_array_equal(image.read_region(2, 6, 3, 9, channels=[1]), actual)
        assert len(calls) == count
        info = image.cache_info()
        assert info["resident_bytes"] <= 8192
        image.clear_cache()
        assert image.cache_info()["resident_bytes"] == 0
        empty = image.read_region(0, 0, 0, 1, channels=[1])
        assert empty.shape == (1, 0, 1) and len(calls) == count


def test_native_pyramid_reads_actual_coarse_pixels(tmp_path):
    path = tmp_path / "pyramid.czi"
    base = np.arange(16*20, dtype=np.uint16).reshape(16, 20)
    coarse = base[::2, ::2] + 1000  # distinguish stored pixels from regenerated means
    write_blocks(path, [Block(base), Block(coarse, logical_yx=base.shape, pyramid_type=1)])
    with open_dataset(path, input_format="czi") as dataset:
        assert len(dataset.levels) == 2
        with dataset.plane(native_level=1) as plane:
            assert plane.pixel_size == PixelSize(1, 1.5, "µm")
            np.testing.assert_array_equal(plane.asarray().reshape(coarse.shape), coarse)
        with dataset.plane() as plane:
            assert plane.levels[1].downsample_yx == (2, 2)
            np.testing.assert_array_equal(plane.read_region(1, 4, 2, 8, level=1).reshape(3, 6),
                                          coarse[1:4, 2:8])


@pytest.mark.parametrize(
    "kind", ("extra_axis", "rgba", "complex", "mixed", "resampling", "missing"),
)
def test_unsupported_acquisitions_fail_without_silent_conversion(tmp_path, kind):
    path = tmp_path / "unsupported.czi"
    tile = np.ones((5, 7), np.uint16)
    if kind == "extra_axis":
        write_czi(path, np.ones((2, 5, 7), np.uint16), axes="HYX")
    elif kind == "rgba":
        write_czi(path, np.zeros((5, 7, 4), np.uint8), axes="YXS")
    elif kind == "complex":
        write_czi(path, tile.astype(np.complex64), axes="YX")
    elif kind == "mixed":
        write_blocks(path, [Block(tile, indices=(("C", 0),)),
                            Block(tile.astype(np.uint8), indices=(("C", 1),))],
                     channel_names=("One", "Two"))
    elif kind == "resampling":
        write_blocks(path, [Block(tile, logical_yx=(10, 14))])
    else:
        write_blocks(path, [Block(tile, indices=(("C", 0), ("Z", 0))),
                            Block(tile, indices=(("C", 1), ("Z", 1)))],
                     channel_names=("One", "Two"))
    with (pytest.raises((ValueError, TypeError, NotImplementedError)),
          open_dataset(path, input_format="czi")):
        pass


def test_external_file_part_reference_is_rejected_before_partial_read(tmp_path):
    path = tmp_path / "external-part.czi"
    pixels = np.ones((5, 7), np.uint16)
    write_blocks(path, [Block(pixels, indices=(("C", 0),)),
                        Block(pixels, indices=(("C", 1),), file_part=1)],
                 channel_names=("Local", "External"))
    with (pytest.raises(NotImplementedError, match="Multi-file|external"),
          open_dataset(path, input_format="czi")):
        pass


def test_unknown_pixel_type_is_not_silently_read_as_uint8(tmp_path):
    path = tmp_path / "unknown-type.czi"
    write_czi(path, np.arange(5*6, dtype=np.uint8).reshape(5, 6), axes="YX")
    with CziFile(path) as independent:
        entry = independent.subblock_directory[0]
        positions = (entry.offset + 2, entry.subblock_entry_offset + 2)
    with path.open("r+b") as handle:
        for position in positions:
            handle.seek(position)
            handle.write(struct.pack("<i", 7))
    with (pytest.raises((ValueError, NotImplementedError), match="pixel|Pixel"),
          open_dataset(path, input_format="czi")):
        pass


def test_directory_cannot_alias_different_tiles_to_one_pixel_segment(tmp_path):
    path = tmp_path / "aliased-offset.czi"
    write_blocks(path, [Block(np.full((4, 4), 11, np.uint8), xy=(0, 0), mosaic=0),
                        Block(np.full((4, 4), 22, np.uint8), xy=(4, 0), mosaic=1)])
    with CziFile(path) as independent:
        first, second = independent.subblock_directory
        offset = second.offset + 6
        aliased_position = first.file_position
    with path.open("r+b") as handle:
        handle.seek(offset)
        handle.write(struct.pack("<q", aliased_position))
    with (pytest.raises(ValueError, match="subblock|directory|offset"),
          open_dataset(path, input_format="czi")):
        pass


def test_inline_subblock_coordinates_are_independently_checked(tmp_path):
    path = tmp_path / "inline-coordinate.czi"
    write_czi(path, np.arange(5*7, dtype=np.uint16).reshape(5, 7), axes="YX")
    with CziFile(path) as independent:
        entry = independent.subblock_directory[0]
        x_start_offset = entry.subblock_entry_offset + 32 + 4
    with path.open("r+b") as handle:
        handle.seek(x_start_offset)
        handle.write(struct.pack("<i", 1))  # directory still places this tile at X=0
    with CZIReader(path) as image, pytest.raises(ValueError, match="directory and subblock"):
        image.read_region(0, 5, 0, 7)


def test_corrupt_encoded_block_is_an_error_not_background(tmp_path):
    path = tmp_path / "corrupt.czi"
    write_czi(path, np.ones((64, 64), np.uint16), axes="YX", compression="zstd")
    with CziFile(path) as czi:
        block = next(czi.subblocks())
        offset = block.data_offset
        assert block.directory_entry.compression.name == "ZSTD"
    with path.open("r+b") as handle:
        handle.seek(offset)
        handle.write(b"FAIL")
    with CZIReader(path) as image, pytest.raises((ValueError, RuntimeError)):
        image.read_region(0, 5, 0, 5)


@pytest.mark.parametrize("output_format", ("ome_tiff", "ome_zarr"))
def test_convert_preserves_every_tcz_plane_and_minimizes_metadata(tmp_path, output_format):
    path = tmp_path / "stack.czi"
    expected = stack_values()
    write_czi(path, expected, channel_names=("DAPI", "CD3", "CD8"), compression="zstd")
    suffix = "result.ome.tif" if output_format == "ome_tiff" else "result.ome.zarr"
    destination = tmp_path / suffix
    report = convert(path, destination, input_format="czi", output_format=output_format,
                     tile_size=16, pyramid_levels=0,
                     compression="Deflate" if output_format == "ome_tiff" else "ZSTD")
    validate_report(report, "dataset_operation_report.schema.json")
    assert report["input"]["z_range"] == [0, 4]
    assert report["input"]["t_range"] == [0, 2]
    if output_format == "ome_tiff":
        with tifffile.TiffFile(destination) as tiff:
            np.testing.assert_array_equal(tiff.asarray(), expected)
            assert "CZI_PRIVATE_PATIENT_SENTINEL" not in tiff.ome_metadata
    else:
        group = zarr.open_group(str(destination), mode="r")
        np.testing.assert_array_equal(group["0"][:], expected)
        assert "CZI_PRIVATE_PATIENT_SENTINEL" not in json.dumps(group.attrs.asdict())
    with open_dataset(destination, input_format=output_format) as dataset:
        assert dataset.shape == expected.shape
        assert dataset.channel_names == ("DAPI", "CD3", "CD8")
        assert dataset.axis_info("Z").scale == pytest.approx(2)
        assert dataset.axis_info("T").scale == pytest.approx(4)


@pytest.mark.parametrize("pixel_size", (None, (0, 0), (0, .75), (-1, .75),
                                         (float("nan"), .75), (.5, float("inf"))))
@pytest.mark.parametrize("output_format", ("ome_tiff", "ome_zarr"))
def test_unusable_xy_calibration_reads_and_explicit_override_exports(
    tmp_path, pixel_size, output_format,
):
    path = tmp_path / "uncalibrated.czi"
    expected = np.arange(17*19, dtype=np.uint16).reshape(17, 19)
    write_czi(path, expected, axes="YX", pixel_size=pixel_size, tile_shape=(8, 11))
    with CZIReader(path) as image:
        assert image.pixel_size is None
        np.testing.assert_array_equal(image.asarray().reshape(expected.shape), expected)
    with open_dataset(path, input_format="czi") as dataset:
        assert dataset.levels[0].plane_metadata.pixel_size is None
    destination = tmp_path / ("result.ome.tif" if output_format == "ome_tiff"
                              else "result.ome.zarr")
    options = dict(input_format="czi", output_format=output_format,
                   tile_size=16, pyramid_levels=0)
    with pytest.raises(ValueError, match="pixel.size|calibration"):
        convert(path, destination, **options)
    assert not destination.exists()
    size = PixelSize(.4, .6, "µm")
    convert(path, destination, pixel_size=size, **options)
    with open_dataset(destination, input_format=output_format) as dataset:
        with dataset.plane() as image:
            assert image.pixel_size == size
            np.testing.assert_array_equal(image.asarray().reshape(expected.shape), expected)


def test_zero_xy_cli_override_and_inspection(tmp_path):
    path = tmp_path / "zero.czi"
    write_czi(path, np.ones((17, 19), np.uint16), axes="YX", pixel_size=(0, 0))
    destination = tmp_path / "calibrated.ome.tif"
    runner = CliRunner()
    result = runner.invoke(main, ["inspect", str(path)])
    assert result.exit_code == 0, result.output
    assert "XY calibration: unavailable or incomplete" in result.output
    result = runner.invoke(main, ["convert", str(path), "--input-format", "czi", "-o",
                                  str(destination), "--pixel-size-x", ".4",
                                  "--pixel-size-y", ".6", "--tile-size", "16"])
    assert result.exit_code == 0, result.output
    assert destination.exists()


@pytest.mark.parametrize("z_spacing_um", (None, 0))
def test_missing_z_calibration_requires_an_explicit_export_decision(tmp_path, z_spacing_um):
    path = tmp_path / "ordinal.czi"
    expected = np.arange(3*17*19, dtype=np.uint16).reshape(3, 17, 19)
    write_czi(path, expected, axes="ZYX", z_spacing_um=z_spacing_um, time_increment_s=None)
    destination = tmp_path / "ordinal.ome.tif"
    with open_dataset(path, input_format="czi") as dataset:
        assert dataset.axis_info("Z").scale is None
    with pytest.raises(ValueError, match="ordinal|spacing"):
        convert(path, destination, input_format="czi", tile_size=16, pyramid_levels=0)
    assert not destination.exists()
    report = convert(path, destination, input_format="czi", z_spacing_ordinal=True,
                     tile_size=16, pyramid_levels=0, compression="Deflate")
    assert report["input"]["z_spacing_policy"] == "ordinal"
    with tifffile.TiffFile(destination) as tiff:
        np.testing.assert_array_equal(tiff.asarray(), expected)
        assert "PhysicalSizeZ" not in tiff.ome_metadata


def test_ambiguous_timestamp_attachment_cannot_be_silently_dropped(tmp_path):
    source = tmp_path / "timestamps.czi"
    values = np.arange(3*2*17*19, dtype=np.float32).reshape(3, 2, 17, 19)
    write_czi(source, values, axes="TZYX", timestamps=(.125, 7.25, 12.5))
    with CziFile(source) as independent:
        np.testing.assert_array_equal(independent.timestamps, (.125, 7.25, 12.5))
    assert "TimeStamps" in CziInspector(source).report["attachment_names"]
    for operation in (convert, mutate):
        destination = tmp_path / f"{operation.__name__}.ome.tif"
        kwargs = dict(dtype="uint8", range_mode="full") if operation is mutate else {}
        with pytest.raises((ValueError, NotImplementedError), match="tim|Time"):
            operation(source, destination, input_format="czi", tile_size=16, pyramid_levels=0,
                      **kwargs)
        assert not destination.exists()
    with open_dataset(source, input_format="czi") as dataset:
        with dataset.plane(t=1, z=1) as plane:
            np.testing.assert_array_equal(plane.asarray().reshape(17, 19), values[1, 1])
        with (dataset.select(t=slice(1, 3)) as selected,
              selected.with_metadata(time_increment_s=2.0) as view):
            destination = tmp_path / "view.ome.zarr"
            with pytest.raises((ValueError, NotImplementedError), match="tim|Time"):
                OMEZarrWriter(destination, tile_size=16, pyramid_levels=0).write_dataset(view)
            assert not destination.exists()
    destination = tmp_path / "one-timepoint.ome.tif"
    convert(source, destination, input_format="czi", t=1, tile_size=16,
            pyramid_levels=0, compression="Deflate")
    with tifffile.TiffFile(destination) as tiff:
        np.testing.assert_array_equal(tiff.asarray(), values[1])


def test_cli_conversion_requires_explicit_profile_and_preserves_z_range(tmp_path):
    path = tmp_path / "source.czi"
    expected = stack_values()
    write_czi(path, expected)
    destination = tmp_path / "selected.ome.tif"
    result = CliRunner().invoke(main, ["convert", str(path), "--input-format", "czi",
        "--z-range", "1", "3", "--t-index", "1", "--tile-size", "16",
        "--pyramid-levels", "0", "--compression", "Deflate", "-o", str(destination)])
    assert result.exit_code == 0, result.output
    with tifffile.TiffFile(destination) as tiff:
        np.testing.assert_array_equal(tiff.asarray(), expected[1, :, 1:3])


def test_czi_crop_preserves_selected_plane_and_channel_order(tmp_path):
    source = tmp_path / "source.czi"
    expected = stack_values()
    write_czi(source, expected, channel_names=("DAPI", "CD3", "CD8"))
    destination = tmp_path / "crop.ome.tif"
    report = crop(source, destination, input_format="czi", z=2, t=1,
                  bounds=(3, 4, 12, 13), channels=[("CD8", "Eight"), (0, "DNA")],
                  tile_size=16, pyramid_levels=0, compression="Deflate")
    validate_report(report, "crop_report.schema.json")
    with tifffile.TiffFile(destination) as tiff:
        np.testing.assert_array_equal(tiff.asarray(), expected[1, [2, 0], 2, 4:13, 3:12])


def test_czi_planar_channels_reconstruct_true_rgb(tmp_path):
    source = tmp_path / "planar.czi"
    y, x = np.indices((17, 19))
    expected = np.stack((x+30, y+80, x+y+140)).astype(np.uint8)
    write_czi(source, expected, axes="CYX", channel_names=("RED", "GREEN", "BLUE"))
    destination = tmp_path / "rgb.ome.tif"
    report = extract_rgb(source, destination, input_format="czi", tile_size=16, pyramid_levels=0)
    validate_report(report, "rgb_extraction_report.schema.json")
    with tifffile.TiffFile(destination) as tiff:
        np.testing.assert_array_equal(tiff.asarray(), np.moveaxis(expected, 0, -1))


def test_czi_float_mutation_uses_one_mapping_over_the_selected_stack(tmp_path):
    source = tmp_path / "float.czi"
    values = np.arange(2*3*17*19, dtype=np.float32).reshape(2, 3, 17, 19) / 9 - 20
    write_czi(source, values, axes="TZYX")
    destination = tmp_path / "mutated.ome.tif"
    report = mutate(source, destination, input_format="czi", dtype="uint8", range_mode="full",
                    tile_size=16, pyramid_levels=0, compression="Deflate")
    validate_report(report, "dataset_operation_report.schema.json")
    mapping = report["mutation"]["channels"][0]["mapping"]
    expected = np.rint((values.astype(np.float64) - mapping["offset_source_units"])
                       / mapping["quantum_source_units_per_output_code"]).astype(np.uint8)
    with tifffile.TiffFile(destination) as tiff:
        np.testing.assert_array_equal(tiff.asarray(), expected)
