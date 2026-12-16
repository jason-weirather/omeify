"""Physical sampling limits apply independently to X and Y."""
import numpy as np
import pytest

from omeify import (
    Image,
    ImageLevel,
    ImageMetadata,
    ImageSource,
    PixelSize,
    open_dataset,
    open_image,
)


class MetadataOnly(ImageSource):
    def _read_region(self, *args, **kwargs):
        pytest.fail("Level selection must not decode image data")


def pyramid(*sizes):
    levels = tuple(
        ImageLevel(i, "YX", (256 >> i, 256 >> i), size)
        for i, size in enumerate(sizes)
    )
    return Image(MetadataOnly(ImageMetadata(
        "YX", levels[0].shape, np.dtype("uint16"), pixel_size=sizes[0], levels=levels,
    )))


def test_anisotropic_limits_and_unit_conversion():
    with pyramid(PixelSize(250, 400, "nm"), PixelSize(.5, .8, "µm"),
                 PixelSize(1, 1.6, "µm")) as image:
        assert image.best_level(pixel_size=PixelSize(500, 800, "nm")) is image.levels[1]
        assert image.best_level(PixelSize(1, 1.59, "µm")).index == 1
        assert image.best_level(PixelSize(.49, 2, "µm")).index == 0
        assert image.best_level(PixelSize(.01, .01, "mm")).index == 2
        with pytest.raises(ValueError, match="upsampling"):
            image.best_level(PixelSize(.25, .39, "µm"))
        with pytest.raises(TypeError, match="PixelSize"):
            image.best_level(.5)
        with pytest.raises(ValueError, match="unit"):
            image.best_level(PixelSize(1, 1, "px"))
    with pytest.raises(RuntimeError):
        image.best_level(PixelSize(1, 1, "µm"))


def test_missing_sampling_and_ties():
    target = PixelSize(2, 2, "µm")
    with pyramid(None, None) as image:
        with pytest.raises(ValueError, match="calibration"):
            image.best_level(target)
        with image.with_metadata(pixel_size=target) as calibrated:
            assert calibrated.best_level(target).index == 0
    with pyramid(PixelSize(.5, .5, "µm"), None, target, target) as image:
        assert image.best_level(target).index == 2
        assert image.best_level(PixelSize(1, 1, "µm")).index == 0


def test_select_and_read_real_pyramid(tmp_path):
    import tifffile

    path = tmp_path / "slide.tif"
    with tifffile.TiffWriter(path) as writer:
        for i in range(3):
            writer.write(
                np.full((64 >> i, 80 >> i, 3), i, dtype="uint8"),
                photometric="rgb", metadata=None, tile=(16, 16),
                resolution=(40000 >> i, 20000 >> i), resolutionunit="CENTIMETER",
                subifds=None if i else 2, subfiletype=int(i > 0),
            )

    with open_image(path) as direct, open_dataset(path) as dataset, dataset.plane() as plane:
        for image in (direct, plane):
            level = image.best_level(PixelSize(.9, 1.5, "µm"))
            assert level.pixel_size == PixelSize(.5, 1, "µm")
            assert level.index == 1
            np.testing.assert_array_equal(image.read_region(2, 7, 3, 9, level=level.index), 1)
