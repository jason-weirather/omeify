"""Label sampling stays correct without private TIFF metadata."""
from __future__ import annotations

import numpy as np
import pytest
import tifffile
from lxml import etree

from omeify import (
    ConcatSeries,
    LabelImage,
    MultichannelImage,
    OMEImageSeries,
    OMEMultiSeriesWriter,
    OMETiffWriter,
    PixelSize,
    concat,
    open_image,
)

SIZE = PixelSize(0.5, 0.6, "µm")


@pytest.mark.parametrize("shape", [(128, 128), (125, 129)])
@pytest.mark.parametrize("origin", [None, (0., 0.), (12., -4.)])
def test_nearest_phase_preserves_stored_grid_and_native_label_sampling(tmp_path, shape, origin):
    path = tmp_path / "labels.ome.tif"
    ids = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    with (
        LabelImage.from_array(ids, pixel_size=SIZE) as raw,
        raw.with_metadata(origin_yx=origin) as image,
    ):
        OMETiffWriter(path, tile_size=16, pyramid_levels=2).write(image)
    with open_image(path, image_type="label") as reader:
        assert reader.origin_yx is None
        for level, step in enumerate((1, 2, 4)):
            offset = None if level else (0., 0.)
            assert reader.levels[level].offset_yx == offset
            with reader.at_level(level) as stored:
                assert stored.origin_yx is None
                assert stored.transform.offset_yx == offset
                np.testing.assert_array_equal(stored.asarray(), ids[::step, ::step])
            with (
                reader.resample(scale=1 / step) as automatic,
                reader.resample(scale=1 / step, source_level=0) as native,
            ):
                assert automatic.source_level == 0
                np.testing.assert_array_equal(automatic.asarray(), native.asarray())
                assert automatic.asarray()[0, 0] == ids[step // 2, step // 2]


def test_concat_uses_conservative_reductions_for_potential_label_ids(tmp_path):
    source, target = tmp_path / "in.ome.tif", tmp_path / "out.ome.tif"
    data = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32)
    with MultichannelImage.from_array(data, axes="YX", pixel_size=SIZE) as intensity:
        OMEMultiSeriesWriter(source, tile_size=16, pyramid_levels=1).write([
            OMEImageSeries("mean", intensity, downsample="mean"),
            OMEImageSeries("nearest", intensity, downsample="nearest"),
        ])
    concat([ConcatSeries(source, 1), ConcatSeries(source, 0)], target,
           tile_size=16, pyramid_levels=1)
    for path in (source, target):
        with tifffile.TiffFile(path) as tiff:
            root = etree.fromstring(tiff.ome_metadata.encode("utf-8"))
            assert {a.get("Namespace") for a in root.findall(".//{*}MapAnnotation")} == {
                "openmicroscopy.org/PyramidResolution"
            }
        for index in (0, 1):
            with open_image(path, series=index) as image:
                assert image.origin_yx is None and image.levels[1].origin_yx is None
                np.testing.assert_array_equal(image.asarray(), data)
                if path == target or index == 1:
                    np.testing.assert_array_equal(image.asarray(level=1), data[::2, ::2])
                else:
                    assert image.asarray(level=1)[0, 0] != data[0, 0]


@pytest.mark.parametrize("levels", [0, 1])
@pytest.mark.parametrize("located", [False, True])
def test_default_headers_are_independent_of_view_history(tmp_path, levels, located):
    path = tmp_path / "labels.ome.tif"
    with (
        LabelImage.from_array(np.ones((64, 64), np.uint8), pixel_size=SIZE) as raw,
        raw.with_metadata(origin_yx=(15., 24.) if located else None) as source,
        source.crop(2, 34, 6, 38) as image,
    ):
        OMETiffWriter(path, tile_size=16, pyramid_levels=levels).write(image)
    with tifffile.TiffFile(path) as tiff:
        root = etree.fromstring(tiff.ome_metadata.encode("utf-8"))
        annotations = root.findall("{*}StructuredAnnotations/*")
        assert [a.get("Namespace") for a in annotations] == (
            ["openmicroscopy.org/PyramidResolution"] if levels else []
        )
        assert not root.xpath("//*[@PositionX or @PositionY or @PositionZ]")
        assert root.find("{*}Image").get("Name") is None
    with open_image(path, image_type="label") as reopened:
        assert reopened.origin_yx is None and reopened.transform.is_native
        assert reopened.spatial_shape == (32, 32)
        assert reopened.pixel_size == SIZE
