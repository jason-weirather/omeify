"""Compatibility of local image grids independent of storage and history."""
import numpy as np
import pytest

from omeify import LabelImage, MultichannelImage, PixelSize, RGBImage

SIZE = PixelSize(0.25, 0.5, "µm")


def test_aligned_compares_only_working_shape_and_calibrated_spacing():
    with (
        RGBImage.from_array(np.zeros((16, 32, 3), np.uint8), pixel_size=SIZE) as rgb,
        rgb.crop(2, 14, 4, 28) as crop,
        crop.resample(scale=0.5) as working,
        LabelImage.from_array(
            np.zeros((6, 12), np.uint32), pixel_size=PixelSize(500, 1000, "nm"),
        ) as labels,
        labels.with_metadata(origin_yx=(200.0, 100.0)) as located,
        MultichannelImage.from_array(
            np.zeros((4, 6, 12), np.uint16), axes="CYX", pixel_size=SIZE.scaled(2),
        ) as panel,
    ):
        assert working.require_aligned(located) is None
        assert panel.require_aligned(working) is None
        with pytest.raises(ValueError, match="Spatial shapes differ"):
            # Same physical coverage, different pixel counts.
            crop.require_aligned(working)


@pytest.mark.parametrize("shape", [(8, 13), (9, 12), (12, 8)])
def test_require_aligned_checks_each_spatial_dimension(shape):
    with (
        LabelImage.from_array(np.zeros((8, 12), np.uint8), pixel_size=SIZE) as image,
        LabelImage.from_array(np.zeros(shape, np.uint8), pixel_size=SIZE) as other,
        pytest.raises(ValueError, match="Spatial shapes differ"),
    ):
        image.require_aligned(other)


@pytest.mark.parametrize("x, y", [(0.25, 0.501), (0.251, 0.5), (0.5, 0.25)])
def test_require_aligned_checks_each_spacing(x, y):
    with (
        LabelImage.from_array(np.zeros((8, 12), np.uint8), pixel_size=SIZE) as image,
        image.with_metadata(pixel_size=PixelSize(x, y, "µm")) as other,
        pytest.raises(ValueError, match="Pixel sizes differ"),
    ):
        image.require_aligned(other)


def test_require_aligned_needs_open_calibrated_images_and_accepts_roundoff():
    with LabelImage.from_array(np.zeros((8, 12), np.uint8)) as raw:
        with (
            raw.with_metadata(pixel_size=SIZE) as calibrated,
            raw.with_metadata(pixel_size=SIZE.scaled(1 + 1e-10)) as rounded,
        ):
            assert calibrated.require_aligned(rounded) is None
            for left, right in ((raw, raw), (raw, calibrated), (calibrated, raw)):
                with pytest.raises(ValueError, match="Missing calibration"):
                    left.require_aligned(right)
            with pytest.raises(TypeError, match="Image"):
                calibrated.require_aligned(None)
        with pytest.raises(RuntimeError, match="closed"):
            raw.require_aligned(calibrated)
