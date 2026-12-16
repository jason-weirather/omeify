"""Pick a region on a small overview and recover the original samples."""

import numpy as np

from omeify import ImageLevel, MultichannelImage, PixelSize


def run_example() -> None:
    """Build a tiny calibrated pyramid in memory and follow one rectangle."""
    native = np.arange(192 * 256, dtype=np.float32).reshape(192, 256)
    overview = native.reshape(48, 4, 64, 4).mean(axis=(1, 3))
    size = PixelSize(0.25, 0.25, "µm")
    levels = (
        ImageLevel(0, "YX", native.shape, size),
        ImageLevel(1, "YX", overview.shape, size.scaled(4), downsample_yx=(4, 4)),
    )

    with (
        MultichannelImage.from_array(
            native, axes="YX", pixel_size=size, levels=levels, level_arrays=[overview],
        ) as image,
        image.at_level(1) as preview,
        preview.crop(8, 40, 16, 56) as roi,
        roi.resample(pixel_size=PixelSize(0.5, 0.5, "µm"), allow_upscale=False) as working,
    ):
        # The crop is 32 × 40 µm. At 0.5 µm per pixel it has 64 rows and 80 columns.
        print(working.spatial_shape, working.pixel_size, working.source_level)
        y0, y1, x0, x1 = working.transform.bounds(
            (0, 64, 0, 80), source="local", target="native", rounding="exact",
        )
        print("Native bounds", y0, y1, x0, x1)
        patch = working.read_region(y0, y1, x0, x1, coordinates="native")
        np.testing.assert_array_equal(patch, working.asarray())

        # Read level zero inside the crop, retaining the original samples.
        np.testing.assert_array_equal(working.asarray(level=0), native[32:160, 64:224])


if __name__ == "__main__":
    run_example()
