"""Numerics and bounded read contracts for the regional sampler."""

import numpy as np
import pytest

from omeify import Image, ImageMetadata, ImageSource, LabelImage, MultichannelImage, RGBImage
from omeify.io._resampling import resample_region


def sample(image, bounds, scale, *, method="auto", offset=(0, 0), limits=None, channels=(0,)):
    h, w = image.shape[-2:] if image.axes == "CYX" else image.shape[:2]
    return resample_region(
        image, level=0, bounds=bounds, channels=channels, scale_yx=scale,
        offset_yx=offset, limits=limits or (0, h, 0, w), interpolation=method,
    )


def test_fractional_area_weights_and_clipped_final_pixel():
    data = np.array([[10, 70, 40, 90, 130, 999]], dtype=np.float32)
    with MultichannelImage.from_array(data, axes="YX") as image:
        result = sample(image, (0, 1, 0, 4), (1, 1.5), limits=(0, 1, 0, 5))
        # Weighted overlaps [1, .5], [.5, 1], [1, .5] and the final half pixel.
        expected = [[30, 50, (90 + 65) / 1.5, 130]]
        np.testing.assert_allclose(result, expected)
        assert result.dtype == data.dtype


def test_area_uses_fractional_edges_of_a_prior_crop():
    data = np.array([[0, 0, 0, 90, 30, 255, 255]], dtype=np.float32)
    with (
        MultichannelImage.from_array(data, axes="YX") as image,
        image.resample(scale=(1, 2 / 3)) as overview,
        overview.crop(0, 1, 0, 3) as cropped,
        cropped.resample(scale=(1, 0.5)) as smaller,
    ):
        # The crop ends at native 4.5, so the final sample integrates pixel
        # three and half of four. Including all of pixel four would give 60.
        np.testing.assert_array_equal(smaller.asarray(), [[0, 70]])


def test_mixed_axis_area_and_linear_with_clamped_centers():
    values = np.array([[0, 8], [4, 12], [6, 14], [8, 16]], dtype=np.float64)
    with MultichannelImage.from_array(values, axes="YX") as image:
        result = sample(image, (0, 2, 0, 4), (2, 0.5))
        np.testing.assert_array_equal(result, [[2, 4, 8, 10], [7, 9, 13, 15]])
        box = sample(image, (0, 2, 0, 4), (2, 0.5), method="area")
        np.testing.assert_array_equal(box, [[2, 2, 10, 10], [7, 7, 15, 15]])


def test_nan_contamination_is_limited_to_nonzero_weights():
    values = np.array([[np.nan, 2, 4, 6, 8, 10, np.nan]])
    with MultichannelImage.from_array(values, axes="YX") as image:
        result = sample(image, (0, 1, 0, 3), (1, 2), method="bilinear", offset=(0, 0.5))
        np.testing.assert_array_equal(result, [[2, 6, 10]])
        result = sample(image, (0, 1, 0, 3), (1, 2))
        np.testing.assert_array_equal(result, [[np.nan, 5, 9]])


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint64, np.int8, np.int64])
def test_integer_endpoints_and_even_rounding(dtype):
    low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
    values = np.array([[low, low, high, high, 0, 1, 1, 2, 2, 3]], dtype=dtype)
    with MultichannelImage.from_array(values, axes="YX") as image:
        result = sample(image, (0, 1, 0, 5), (1, 2))
        assert result.dtype == dtype
        np.testing.assert_array_equal(result, np.array([[low, high, 0, 2, 2]], dtype=dtype))


@pytest.mark.parametrize("method", ["auto", "area", "bilinear", "nearest"])
def test_request_and_channel_invariance_across_internal_tile_boundaries(method):
    rng = np.random.default_rng(13)
    values = rng.normal(size=(5, 621, 627)).astype(np.float32)
    with MultichannelImage.from_array(values, axes="CYX") as image:
        kwargs = dict(scale=(0.82, 3.1), offset=(4.5, 0.3), method=method)
        result = sample(image, (0, 745, 0, 202), channels=(3, 4, 0, 3, 1), **kwargs)
        part = sample(image, (463, 702, 131, 183), channels=(1, 3), **kwargs)
        np.testing.assert_array_equal(part, result[[4, 0], 463:702, 131:183])
        np.testing.assert_array_equal(result[0], result[3])
        assert part.flags.c_contiguous and part.flags.owndata


def test_rgb_reduction_matches_scalar_channels():
    values = np.random.default_rng(5).integers(0, 256, (17, 19, 3), dtype=np.uint8)
    with RGBImage.from_array(values) as image:
        rgb = sample(image, (1, 9, 4, 13), (1.7, 1.4))
    for index in range(3):
        with MultichannelImage.from_array(values[..., index], axes="YX") as image:
            plane = sample(image, (1, 9, 4, 13), (1.7, 1.4))
            np.testing.assert_array_equal(plane, rgb[..., index])


class RampSource(ImageSource):
    def __init__(self, image_type="multichannel"):
        self.regions = []
        super().__init__(ImageMetadata("YX", (4096, 8192), np.dtype("uint64"), image_type))

    def _read_region(self, y0, y1, x0, x1, *, level, channels):
        assert y1 - y0 <= 512 and x1 - x0 <= 512
        self.regions.append((y0, y1, x0, x1))
        return np.add.outer(np.arange(y0, y1), np.arange(x0, x1)).astype(np.uint64)


def test_single_output_pixel_integrates_many_source_tiles_within_limits():
    source = RampSource()
    with Image(source) as image:
        result = sample(image, (0, 1, 0, 1), (1245, 1527), offset=(3, 11),
                        limits=(3, 1248, 11, 1538))
        assert len(source.regions) > 1
        area = 0
        for y0, y1, x0, x1 in source.regions:
            assert 3 <= y0 < y1 <= 1248 and 11 <= x0 < x1 <= 1538
            area += (y1 - y0) * (x1 - x0)
        assert area == 1245 * 1527
        assert result.item() == 625 + 774


def test_sparse_nearest_skips_empty_tiles_and_preserves_large_ids():
    source = RampSource("label")
    with LabelImage(source) as image:
        result = sample(image, (0, 2, 0, 3), (2048, 2048))
        np.testing.assert_array_equal(result, [[2048, 4096, 6144], [4096, 6144, 8192]])
        assert len(source.regions) == 6
        assert all(y1 - y0 == x1 - x0 == 1 for y0, y1, x0, x1 in source.regions)
    ids = np.array([[2**63 + 1, 2**63 + 2, 2**63 + 3]], dtype=np.uint64)
    with LabelImage.from_array(ids) as image:
        result = sample(image, (0, 1, 0, 3), (1, 1), offset=(0, 0.1))
        np.testing.assert_array_equal(result, ids)
