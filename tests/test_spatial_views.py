"""Working rasters, absolute source levels and regional reads through the public Image API."""
import numpy as np
import pytest
import tifffile

from omeify import (
    ImageLevel,
    ImageMetadata,
    ImageSource,
    LabelImage,
    MultichannelImage,
    PixelSize,
    RGBImage,
    open_dataset,
    open_image,
)

SIZE = PixelSize(0.25, 0.5, "µm")


class Pyramid(ImageSource):
    """Deliberately distinct levels make an accidental read from any other grid detectable."""

    def __init__(self):
        self.calls = []
        self.arrays = [
            np.arange(2 * h * w, dtype=np.uint16).reshape(2, h, w) + 15000 * i
            for i, (h, w) in enumerate([(64, 96), (32, 48), (16, 24)])
        ]
        levels = tuple(
            ImageLevel(i, "CYX", a.shape, SIZE.scaled(2**i), (2**i, 2**i))
            for i, a in enumerate(self.arrays)
        )
        super().__init__(ImageMetadata(
            "CYX", self.arrays[0].shape, self.arrays[0].dtype,
            channel_names=("red", "green"), pixel_size=SIZE, levels=levels,
        ))

    def _read_region(self, y0, y1, x0, x1, *, level, channels):
        self.calls.append((level, y0, y1, x0, x1, channels))
        return self.arrays[level][list(channels), y0:y1, x0:x1]


def test_absolute_levels_and_selected_grid_reads():
    source = Pyramid()
    with MultichannelImage(source) as image, image.at_level(2) as overview:
        assert image.level_index == 0 and image.transform.is_native
        assert overview.level_index == 2 and not overview.transform.is_native
        assert overview.levels == image.levels
        assert overview.shape == (2, 16, 24) and overview.spatial_shape == (16, 24)
        assert overview.pixel_size == SIZE.scaled(4)
        assert overview.best_level(SIZE.scaled(2)).index == 1
        assert overview.transform.native_shape_yx == (64, 96)
        assert overview.transform.scale_yx == (4, 4)
        assert overview[1].shape == (16, 24)
        assert overview.read_region(0, 0, 0, 3).shape == (2, 0, 3)
        assert not source.calls

        block = overview.read_region(1, 3, 2, 5, channels=[1, 0, 1])
        assert source.calls == [(2, 1, 3, 2, 5, (1, 0, 1))]
        np.testing.assert_array_equal(block, source.arrays[2][[1, 0, 1], 1:3, 2:5])
        np.testing.assert_array_equal(overview[1].asarray(), source.arrays[2][1])
        np.testing.assert_array_equal(overview.asarray(level=0), source.arrays[0])
        with overview.at_level(1) as detail:
            np.testing.assert_array_equal(detail.asarray(), source.arrays[1])
            np.testing.assert_array_equal(detail[0].asarray(level=2), source.arrays[2][0])
        assert image.is_open and overview.is_open


def test_file_and_dataset_views_preserve_the_selected_observation(tmp_path):
    path = tmp_path / "slide.tif"
    with tifffile.TiffWriter(path) as writer:
        for i in range(2):
            writer.write(
                np.full((64 >> i, 80 >> i, 3), i, dtype=np.uint8),
                photometric="rgb", metadata=None, tile=(16, 16),
                resolution=(40000 >> i, 20000 >> i), resolutionunit="CENTIMETER",
                subifds=None if i else 1, subfiletype=i,
            )
    with (
        open_image(path) as image,
        open_dataset(path) as dataset,
        dataset.plane() as plane,
        dataset.plane(native_level=1) as coarse,
    ):
        for parent in image, plane:
            with parent.at_level(1) as view:
                assert view.transform.native_shape_yx == (64, 80)
                assert view.source_level == 1
                assert view.plane_selection == parent.plane_selection
                np.testing.assert_array_equal(view.asarray(), coarse.asarray())
                np.testing.assert_array_equal(view.asarray(level=0), 0)
        assert coarse.plane_selection.native_level == 1
        assert coarse.transform.native_shape_yx == (32, 40)
        assert coarse.transform.is_native


def test_crop_extent_is_preserved_across_resolution_changes():
    source = Pyramid()
    with (
        MultichannelImage(source) as image,
        image.at_level(2) as overview,
        overview.crop(2, 5, 3, 7) as roi,
        roi.at_level(0) as native,
    ):
        assert roi.levels == image.levels and roi.level_index == 2
        assert roi.transform.offset_yx == native.transform.offset_yx == (8, 12)
        assert native.spatial_shape == (12, 16)
        assert native.transform.scale_yx == (1, 1)
        assert not native.transform.is_native
        assert not source.calls
        np.testing.assert_array_equal(roi.asarray(), source.arrays[2][:, 2:5, 3:7])
        np.testing.assert_array_equal(native.asarray(), source.arrays[0][:, 8:20, 12:28])
        np.testing.assert_array_equal(roi.asarray(level=1), source.arrays[1][:, 4:10, 6:14])
        np.testing.assert_array_equal(
            roi.read_region(1, 3, 0, 2, level=0), source.arrays[0][:, 9:11, 12:14],
        )
        with pytest.raises(ValueError):
            roi.read_region(0, 16, 0, 16, level=0)
        with pytest.raises(ValueError):
            roi.read_region(0, 4, 0, 4, coordinates="native")


def test_misaligned_crop_cannot_be_expanded_by_level_selection():
    source = Pyramid()
    with MultichannelImage(source) as image, image.crop(1, 17, 0, 8) as roi:
        with pytest.raises(ValueError):
            roi.at_level(1)
        with pytest.raises(ValueError):
            roi.asarray(level=1)
        assert not source.calls


def test_bounds_and_sampling_are_independent():
    source = Pyramid()
    with (
        MultichannelImage(source) as image,
        image.at_level(2) as view,
        view.crop(4, 10, 3, 7, coordinates="physical") as roi,
    ):
        expected = source.arrays[2][:, 2:5, 3:7]
        np.testing.assert_array_equal(roi.asarray(), expected)
        np.testing.assert_array_equal(
            view.read_region(8, 20, 12, 28, coordinates="native"), expected,
        )
        np.testing.assert_array_equal(
            roi[1].read_region(8, 20, 12, 28, coordinates="native"), expected[1],
        )
        np.testing.assert_array_equal(
            roi.read_region(4, 10, 3, 7, coordinates="physical", level=1),
            source.arrays[1][:, 4:10, 6:14],
        )
        np.testing.assert_array_equal(
            view.read_region(9, 19, 13, 27, coordinates="native"), expected,
        )
        with pytest.raises(ValueError):
            view.read_region(9, 19, 13, 27, coordinates="native", rounding="exact")
        with view.crop(9, 19, 13, 27, coordinates="native", rounding="inside") as interior:
            np.testing.assert_array_equal(interior.asarray(), expected[:, 1:2, 1:3])


def test_chained_grids_read_original_once_and_restore_exactly():
    source = Pyramid()
    with (
        MultichannelImage(source) as image,
        image.resample(scale=0.125) as tiny,
        tiny.resample(scale=2, allow_upscale=False) as quarter,
        quarter.resample(pixel_size=SIZE, allow_upscale=False) as restored,
    ):
        assert tiny.level_index is None and tiny.spatial_shape == (8, 12)
        assert restored.transform.is_native
        assert not source.calls
        np.testing.assert_array_equal(restored[1].read_region(2, 6, 1, 3),
                                      source.arrays[0][1, 2:6, 1:3])
        assert source.calls == [(0, 2, 6, 1, 3, (1,))]
        np.testing.assert_array_equal(quarter.asarray(), source.arrays[2])
        np.testing.assert_array_equal(tiny.asarray(level=1), source.arrays[1])


def test_choose_or_override_sampling_source_and_guard_real_upsampling():
    source = Pyramid()
    with (
        MultichannelImage(source) as image,
        image.at_level(2) as coarse,
        coarse.resample(scale=2, allow_upscale=False) as finer,
        image.resample(scale=0.5, source_level=0) as forced,
        image.resample(scale=1, source_level=1, interpolation="nearest") as enlarged,
    ):
        assert finer.source_level == 1 and forced.source_level == 0 and enlarged.source_level == 1
        np.testing.assert_array_equal(finer.asarray(), source.arrays[1])
        forced.asarray()
        assert source.calls[-1][0] == 0
        np.testing.assert_array_equal(enlarged.asarray(),
                                      source.arrays[1].repeat(2, axis=1).repeat(2, axis=2))
        with pytest.raises(ValueError):
            coarse.resample(scale=(4.01, 1), allow_upscale=False)
        with pytest.raises(ValueError):
            image.resample(scale=1, source_level=1, allow_upscale=False)


def test_partial_final_pixels_do_not_accumulate_extent_on_roundtrip():
    data = np.arange(7 * 11, dtype=np.float32).reshape(7, 11)
    with (
        MultichannelImage.from_array(data, axes="YX", pixel_size=SIZE) as image,
        image.resample(scale=0.5) as half,
        half.resample(scale=2) as restored,
    ):
        assert half.spatial_shape == (4, 6)
        assert half.pixel_size == SIZE.scaled(2)
        assert image.extent_yx == (7, 11)
        assert half.extent_yx == (3.5, 5.5)
        height, width = half.extent_yx
        assert half.transform.bounds(
            (0, height, 0, width), source="local", target="native", rounding="exact",
        ) == (0, 7, 0, 11)
        np.testing.assert_array_equal(
            half.asarray(), half.read_region(0, 7, 0, 11, coordinates="native"),
        )
        with pytest.raises(ValueError, match="outside"):
            half.read_region(0, 8, 0, 12, coordinates="native")
        with pytest.raises(ValueError, match="outside"):
            half.crop(0, 4, 0, 3, coordinates="physical", rounding="inside")
        assert half.asarray()[-1, -1] == data[-1, -1]
        np.testing.assert_array_equal(restored.asarray(), data)


def test_odd_stored_pyramid_can_recover_native_pixels_including_end_of_field():
    base = np.arange(7 * 11, dtype=np.float32).reshape(7, 11)
    reduced = base[::2, ::2]
    levels = (
        ImageLevel(0, "YX", base.shape, SIZE),
        ImageLevel(1, "YX", reduced.shape, SIZE.scaled(2), (2, 2)),
    )
    with (
        MultichannelImage.from_array(base, axes="YX", pixel_size=SIZE, level_arrays=[reduced],
                                     levels=levels) as image,
        image.at_level(1) as small,
        small.resample(pixel_size=SIZE, allow_upscale=False) as restored,
        small.crop(1, 4, 2, 6) as roi,
    ):
        assert small.shape == (4, 6)
        assert restored.source_level == 0
        np.testing.assert_array_equal(restored.asarray(), base)
        np.testing.assert_array_equal(roi.asarray(level=0), base[2:, 4:])
        np.testing.assert_array_equal(roi.asarray(level=1), reduced[1:, 2:])


@pytest.mark.parametrize("options", [
    {"scale": 0.7},
    {"spatial_shape": (33, 20), "interpolation": "bilinear"},
])
def test_crop_is_exact_slice_of_resampled_pixels_even_at_rounding_ties(options):
    data = np.random.default_rng(1).integers(0, 256, size=(127, 101), dtype=np.uint8)
    with (
        MultichannelImage.from_array(data, axes="YX") as image,
        image.resample(**options) as view,
        view.crop(3, view.shape[0], 7, view.shape[1]) as roi,
        roi.crop(2, roi.shape[0], 1, roi.shape[1]) as nested,
    ):
        pixels = view.asarray()
        np.testing.assert_array_equal(roi.asarray(), pixels[3:, 7:])
        np.testing.assert_array_equal(nested.asarray(), pixels[5:, 8:])


def test_anisotropic_targets_and_center_origin():
    pixels = np.arange(24 * 40, dtype=np.float32).reshape(24, 40)
    with (
        MultichannelImage.from_array(pixels, axes="YX", pixel_size=SIZE) as image,
        image.with_metadata(origin_yx=(20, -10)) as anchored,
        anchored.crop(4, 20, 8, 32) as roi,
        roi.resample(scale=(0.5, 0.25)) as scaled,
        roi.resample(pixel_size=PixelSize(1000, 1000, "nm")) as calibrated,
        roi.resample(spatial_shape=(8, 6)) as shaped,
    ):
        expected = pixels[4:20, 8:32].reshape(8, 2, 6, 4).mean(axis=(1, 3))
        for view in (scaled, calibrated, shaped):
            assert view.pixel_size.converted_to("µm") == PixelSize(1, 1, "µm")
            assert view.origin_yx == pytest.approx((22.25, -7.625))
            assert view.transform.scale_yx == (2, 4)
            assert view.transform.offset_yx == (4, 8)
            assert view.transform.points((0, 0), source="local", target="physical") == (2, 2)
            np.testing.assert_array_equal(view.asarray(), expected)
            np.testing.assert_array_equal(
                view.read_region(2, 4, 2, 5, coordinates="physical"), expected[:2, :3],
            )


def test_declared_level_scale_and_offset_take_precedence_over_shape_ratios():
    base = np.arange(20 * 40, dtype=np.uint16).reshape(20, 40)
    reduced = base[1:17:2, 2:32:3]
    levels = (
        ImageLevel(0, "YX", base.shape, SIZE),
        ImageLevel(1, "YX", reduced.shape, SIZE.scaled(3, 2), (2, 3), (1, 2)),
    )
    with (
        MultichannelImage.from_array(base, axes="YX", pixel_size=SIZE, level_arrays=[reduced],
                                     levels=levels) as image,
        image.at_level(1) as overview,
        overview.crop(2, 5, 1, 4) as roi,
        roi.at_level(0) as detail,
    ):
        assert roi.transform.scale_yx == (2, 3)
        assert roi.transform.offset_yx == (5, 5)
        np.testing.assert_array_equal(detail.asarray(), base[5:11, 5:14])
        np.testing.assert_array_equal(
            image.read_region(5, 11, 5, 14, level=1, coordinates="native"), reduced[2:5, 1:4],
        )


def test_unknown_level_alignment_allows_direct_access_but_prevents_guessed_geometry():
    base = np.zeros((16, 20), dtype=np.uint8)
    reduced = np.ones((8, 10), dtype=np.uint8)
    levels = (
        ImageLevel(0, "YX", base.shape, SIZE),
        ImageLevel(1, "YX", reduced.shape, SIZE.scaled(2), (2, 2), offset_yx=None),
    )
    with (
        MultichannelImage.from_array(base, axes="YX", pixel_size=SIZE, level_arrays=[reduced],
                                     levels=levels) as image,
        image.at_level(1) as direct,
        image.resample(scale=0.5) as automatic,
    ):
        np.testing.assert_array_equal(direct.asarray(), reduced)
        assert direct.transform.offset_yx is None
        with pytest.raises(ValueError):
            direct.read_region(0, 4, 0, 4, coordinates="native")
        assert automatic.source_level == 0
        np.testing.assert_array_equal(automatic.asarray(), 0)


def test_missing_calibration_and_explicit_metadata():
    data = np.zeros((16, 20), dtype=np.uint8)
    with (
        MultichannelImage.from_array(data, axes="YX") as image,
        image.resample(scale=0.5) as view,
        view.with_metadata(pixel_size=SIZE, channel_names=["marker"]) as calibrated,
    ):
        assert view.pixel_size is None
        np.testing.assert_array_equal(view.read_region(0, 8, 4, 8, coordinates="native"),
                                      np.zeros((4, 2)))
        with pytest.raises(ValueError):
            view.resample(pixel_size=SIZE)
        with pytest.raises(ValueError):
            view.read_region(0, 2, 0, 1, coordinates="physical")
        assert calibrated.channel_names == ("marker",)
        assert calibrated.transform.scale_yx == (2, 2)
        assert calibrated.transform.native_pixel_size == SIZE.scaled(0.5)
        np.testing.assert_array_equal(calibrated.asarray(level=0), data)


def test_channel_assembly_uses_working_grid_unless_level_is_explicit():
    source = Pyramid()
    with (
        MultichannelImage(source) as image,
        image.at_level(2) as view,
        MultichannelImage.from_channels([view[1], view[0]]) as ordered,
        MultichannelImage.from_channels([view[0]], level=1) as selected,
    ):
        np.testing.assert_array_equal(ordered.asarray(), source.arrays[2][::-1])
        np.testing.assert_array_equal(selected.asarray(), source.arrays[1][:1])
        assert ordered.pixel_size == SIZE.scaled(4)
        assert selected.pixel_size == SIZE.scaled(2)


@pytest.mark.parametrize("interpolation", ["auto", "bilinear", "nearest", "area"])
def test_rgb_tiles_share_global_grid_and_do_not_sample_beyond_crop(interpolation):
    data = np.full((64, 48, 3), 255, dtype=np.uint8)
    data[5:43, 9:41] = np.random.default_rng(81).integers(0, 90, (38, 32, 3))
    with (
        RGBImage.from_array(data) as image,
        image.crop(5, 43, 9, 41) as roi,
        roi.resample(spatial_shape=(51, 19), interpolation=interpolation) as view,
    ):
        assert view.image_type == "rgb" and view.shape == (51, 19, 3)
        result = view.asarray()
        assert result.max() < 90
        tiled = np.empty_like(result)
        for y0, y1 in ((0, 13), (13, 51)):
            for x0, x1 in ((0, 7), (7, 19)):
                tiled[y0:y1, x0:x1] = view.read_region(y0, y1, x0, x1)
        np.testing.assert_array_equal(tiled, result)
        np.testing.assert_array_equal(view[0].read_region(3, 17, 5, 11), result[3:17, 5:11])


def test_categorical_labels_cannot_be_mixed_by_interpolation():
    data = np.array([[7, 2**63 + 15], [12, 40]], dtype=np.uint64)
    with LabelImage.from_array(data, background_label=7) as image, image.resample(scale=2) as view:
        assert view.background_label == 7
        np.testing.assert_array_equal(view.asarray(), data.repeat(2, 0).repeat(2, 1))
        with pytest.raises(ValueError):
            image.resample(scale=0.5, interpolation="bilinear")


def test_borrowed_views_require_entire_original_chain():
    source = Pyramid()
    with MultichannelImage(source) as image:
        with image.at_level(2) as parent:
            stale = parent.resample(scale=2)
            active = parent.crop(0, 2, 0, 2).open()
            channel = active[0]
        with parent:
            with pytest.raises(RuntimeError):
                stale.open()
            with pytest.raises(RuntimeError):
                active.asarray()
            with pytest.raises(RuntimeError):
                channel.asarray()
        active.close()
        assert image.is_open and not source.calls


@pytest.mark.parametrize("kwargs", [
    {}, {"scale": 1, "pixel_size": SIZE}, {"scale": False}, {"scale": 0},
    {"scale": (1, np.inf)}, {"scale": (1,)}, {"spatial_shape": (1.5, 2)},
    {"spatial_shape": (-1, 3)}, {"scale": 2, "interpolation": "unknown"},
    {"scale": 1, "allow_upscale": 1}, {"scale": 1, "source_level": 9},
])
def test_invalid_sampling_never_reaches_source(kwargs):
    source = Pyramid()
    with MultichannelImage(source) as image:
        with pytest.raises((ValueError, TypeError, IndexError)):
            image.resample(**kwargs)
        assert not source.calls


def test_replanning_a_crop_rejects_prefiltered_pixels_crossing_its_border():
    native = np.zeros((20, 20), dtype=np.uint8)
    native[:3] = native[:, :3] = 255
    coarse = native.reshape(10, 2, 10, 2).mean((1, 3)).astype(np.uint8)
    levels = (
        ImageLevel(0, "YX", native.shape),
        ImageLevel(1, "YX", coarse.shape, downsample_yx=(2, 2)),
    )
    with (
        MultichannelImage.from_array(native, axes="YX", levels=levels,
                                     level_arrays=[coarse]) as image,
        image.resample(scale=1 / 3) as preview,
        preview.crop(1, 4, 1, 4) as crop,
        crop.resample(scale=0.5) as reduced,
        image.crop(3, 12, 3, 12) as native_crop,
        native_crop.resample(scale=1 / 6) as direct,
    ):
        assert preview.source_level == 1
        assert reduced.source_level == 0
        assert reduced.transform == direct.transform
        np.testing.assert_array_equal(reduced.asarray(), direct.asarray())
        np.testing.assert_array_equal(reduced.asarray(), 0)
        with pytest.raises(ValueError, match="alignment"):
            crop.resample(scale=0.5, source_level=1)


def test_returning_from_a_rounded_level_uses_the_declared_grid_and_preserves_origin():
    native = np.arange(10000, dtype="uint16").reshape(100, 100)
    reported = PixelSize(.5000001, 1.0000002, "µm")
    levels = (
        ImageLevel(0, "YX", native.shape, SIZE, origin_yx=(10, 30)),
        ImageLevel(1, "YX", (50, 50), reported, (2, 2)),
    )
    with (
        MultichannelImage.from_array(native, axes="YX", pixel_size=SIZE,
                                     levels=levels, level_arrays=[native[::2, ::2]]) as image,
        image.at_level(1) as overview,
        overview.resample(pixel_size=SIZE, allow_upscale=False) as restored,
    ):
        assert overview.levels[1].pixel_size == reported
        assert overview.pixel_size == SIZE.scaled(2)
        assert overview.origin_yx == (10.25, 30.125)
        assert restored.origin_yx == image.origin_yx
        assert restored.transform.is_native
        np.testing.assert_array_equal(restored.asarray(), native)
