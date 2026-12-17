"""Materialized images adopt the selected grid across every public writer."""
import numpy as np
import pytest

from omeify import (
    ImageLevel,
    LabelImage,
    MultichannelImage,
    OMEImageSeries,
    OMEMultiSeriesWriter,
    OMETiffWriter,
    OMEZarrCollectionWriter,
    OMEZarrWriter,
    PixelSize,
    RGBImage,
    TemporaryOMETiffWriter,
    TemporaryOMEZarrWriter,
    open_image,
)
from omeify.io.rgb_color import SRGB_ICC

SIZE = PixelSize(0.25, 0.5, "µm")


@pytest.mark.parametrize("writer_type", [TemporaryOMETiffWriter, TemporaryOMEZarrWriter])
def test_tiled_write_uses_virtual_grid_and_format_specific_origin(writer_type):
    pixels = np.arange(2 * 80 * 96, dtype=np.uint16).reshape(2, 80, 96)
    with (
        MultichannelImage.from_array(
            pixels, axes="CYX", pixel_size=SIZE, channel_names=["A", "B"],
        ) as image,
        image.with_metadata(origin_yx=(7, -1)) as anchored,
        anchored.crop(4, 68, 8, 88) as roi,
        roi.resample(scale=0.5) as working,
        writer_type(tile_size=16, pyramid_levels=1) as writer,
    ):
        report = writer.write(working)
        assert report["pyramid"]["level_shapes"] == [[2, 32, 40], [2, 16, 20]]
        with open_image(writer.path) as result:
            assert result.transform.is_native and result.level_index == 0
            assert working.origin_yx == (9.25, 1.125)
            expected_origin = working.origin_yx if writer_type is TemporaryOMEZarrWriter else None
            assert result.origin_yx == expected_origin
            assert result.pixel_size == SIZE.scaled(2)
            assert result.channel_names == ("A", "B")
            np.testing.assert_array_equal(result.asarray(), working.asarray())


@pytest.mark.parametrize("writer_type,suffix", [(OMETiffWriter, ".tif"), (OMEZarrWriter, ".zarr")])
def test_explicit_level_zero_writes_only_the_crop_at_native_resolution(
    tmp_path, writer_type, suffix,
):
    path = tmp_path / f"labels.ome{suffix}"
    labels = np.arange(80 * 96, dtype=np.uint32).reshape(80, 96)
    with (
        LabelImage.from_array(labels, pixel_size=SIZE) as image,
        image.resample(scale=0.5) as small,
        small.crop(3, 31, 5, 29) as roi,
    ):
        writer_type(path, tile_size=16, pyramid_levels=1).write(roi, level=0)
        assert roi.is_open and small.is_open
    with open_image(path, image_type="label") as result:
        assert result.pixel_size == SIZE and result.image_type == "label"
        np.testing.assert_array_equal(result.asarray(), labels[6:62, 10:58])
        np.testing.assert_array_equal(result.asarray(level=1), labels[6:62:2, 10:58:2])


@pytest.mark.parametrize(
    "writer_type,suffix", [(OMEMultiSeriesWriter, ".tif"), (OMEZarrCollectionWriter, ".zarr")],
)
def test_series_resolve_absolute_levels_before_color_management(tmp_path, writer_type, suffix):
    path = tmp_path / f"collection.ome{suffix}"
    raw = np.arange(80 * 96 * 3, dtype=np.uint8).reshape(80, 96, 3)
    coarse = np.flip(raw[::2, ::2], axis=1)
    levels = (
        ImageLevel(0, "YXS", raw.shape, SIZE, origin_yx=(10, 20)),
        ImageLevel(1, "YXS", coarse.shape, SIZE.scaled(2), (2, 2), origin_yx=(10.25, 20.125)),
    )
    with (
        RGBImage.from_array(raw, pixel_size=SIZE, levels=levels, level_arrays=[coarse]) as image,
        image.at_level(1) as overview,
        overview.crop(4, 36, 8, 40) as roi,
        roi.resample(scale=0.5) as working,
    ):
        entries = [
            OMEImageSeries("Working", working),
            OMEImageSeries("Stored", working, level=1),
            OMEImageSeries("Native", working, level=0),
        ]
        expected = (
            (working.asarray(), SIZE.scaled(4), (14.75, 24.375)),
            (coarse[4:36, 8:40], SIZE.scaled(2), (14.25, 24.125)),
            (raw[8:72, 16:80], SIZE, (14, 24)),
        )
        writer_type(path, compression="Uncompressed", tile_size=16, pyramid_levels=0).write(entries)
        assert working.is_open and working.icc_profile is None
    for index, (pixels, size, origin) in enumerate(expected):
        with open_image(path, series=index) as result:
            assert result.icc_profile == SRGB_ICC
            assert result.pixel_size == size
            assert result.origin_yx == (origin if suffix == ".zarr" else None)
            np.testing.assert_array_equal(result.asarray(), pixels)


@pytest.mark.parametrize("writer_type", [OMEMultiSeriesWriter, OMEZarrCollectionWriter])
def test_normalizing_a_series_cannot_reattach_to_a_later_session(tmp_path, writer_type):
    image = RGBImage.from_array(np.zeros((16, 16, 3), dtype=np.uint8), pixel_size=SIZE)
    with image:
        entry = OMEImageSeries("Overview", image, level=0)
    path = tmp_path / "output"
    with image, pytest.raises(RuntimeError, match="session"):
        writer_type(path).write([entry])
    assert not path.exists()
