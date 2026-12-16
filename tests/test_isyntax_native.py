"""Exercise the native iSyntax decoder through the ordinary image and dataset APIs."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from isyntax_native_fixture import write_native_isyntax

from omeify import PixelSize, open_dataset, open_image


@pytest.fixture
def slide(tmp_path):
    return write_native_isyntax(tmp_path / "sparse.isyntax")


def _expected(level):
    # The sparse boundary at x=512 in the padded raster is offset by the
    # 9-pixel margin. Both are independently right-shifted at level 1.
    rgb = np.zeros((482 >> level, 982 >> level, 3), dtype=np.uint8)
    rgb[:, (512 >> level) - (9 >> level):] = 255
    return rgb


def test_decoded_rgb_levels_and_owned_regions(slide):
    native, coarse = _expected(0), _expected(1)
    with open_image(slide) as image:
        assert image.axes == "YXS" and image.shape == native.shape
        assert image.channel_names == ("RGB",) and image.channel_count == 1
        assert image.pixel_size == PixelSize(0.25, 0.5, "µm")
        with image.at_level(1) as view:
            assert view.pixel_size == PixelSize(0.5, 1, "µm")
            assert view.transform.scale_yx == (2, 2)
            np.testing.assert_array_equal(view.asarray(), coarse)
            np.testing.assert_array_equal(view.read_region(17, 30, 488, 515, level=0),
                                          native[17:30, 488:515])
        # Cross tile boundaries in both axes and mutate the returned copy.
        region = image.read_region(230, 266, 490, 523)
        assert region.flags.owndata and region.flags.c_contiguous
        np.testing.assert_array_equal(region, native[230:266, 490:523])
        region[:] = 123
        hits = image.cache_info()["hits"]
        np.testing.assert_array_equal(image.read_region(230, 266, 490, 523),
                                      native[230:266, 490:523])
        assert image.cache_info()["hits"] > hits
        image.clear_cache()
        assert image.cache_info()["resident_bytes"] == 0
        np.testing.assert_array_equal(image.asarray(), native)


def test_dataset_plane_and_block_decode_same_stored_level(slide):
    with open_dataset(slide, input_format="isyntax") as dataset:
        assert dataset.axes == "TZYXS" and dataset.shape == (1, 1, 482, 982, 3)
        expected = _expected(1)[223:241, 231:491]
        with dataset.plane() as base, dataset.plane(native_level=1) as lower:
            assert lower.shape == (241, 491, 3)
            np.testing.assert_array_equal(lower.read_region(223, 241, 231, 491), expected)
            np.testing.assert_array_equal(base.read_region(223, 241, 231, 491, level=1), expected)
        block = dataset.read_block(223, 241, 231, 491, native_level=1)
        np.testing.assert_array_equal(block, expected[None, None])


def test_decode_from_application_worker_threads(slide):
    # pyisyntax 0.1.7's thread-local decoder state makes calling it directly
    # on another thread unsafe. Exercise uncached reads on the same open image.
    with open_image(slide, cache_bytes=0) as image, ThreadPoolExecutor(max_workers=2) as pool:
        np.testing.assert_array_equal(image.read_region(0, 5, 0, 10), 0)
        windows = [(0, 480), (1, 240), (0, 820), (1, 20)]
        calls = [
            pool.submit(image.read_region, 5, 20, x, x + 41, level=level)
            for level, x in windows
        ]
        for future, (level, x) in zip(calls, windows, strict=True):
            np.testing.assert_array_equal(future.result(), _expected(level)[5:20, x:x + 41])
        assert image.cache_info()["resident_bytes"] == 0
