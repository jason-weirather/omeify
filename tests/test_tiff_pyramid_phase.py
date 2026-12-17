"""The relative phase of an OME-TIFF pyramid does not require an absolute origin."""
from __future__ import annotations

import json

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
from omeify.utils.ome_geometry import read_geometry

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
        assert reader.origin_yx == origin
        for level, step in enumerate((1, 2, 4)):
            offset = ((1 - step) / 2,) * 2
            assert reader.levels[level].offset_yx == pytest.approx(offset)
            with reader.at_level(level) as stored:
                assert stored.origin_yx == origin
                assert stored.transform.offset_yx == pytest.approx(offset)
                np.testing.assert_array_equal(stored.asarray(), ids[::step, ::step])
            with (
                reader.resample(scale=1 / step) as automatic,
                reader.resample(scale=1 / step, source_level=0) as native,
            ):
                np.testing.assert_array_equal(automatic.asarray(), native.asarray())
                assert automatic.asarray()[0, 0] == ids[step // 2, step // 2]


def test_independent_sampling_methods_survive_multiseries_and_concat(tmp_path):
    source, target = tmp_path / "in.ome.tif", tmp_path / "out.ome.tif"
    data = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32)
    with MultichannelImage.from_array(data, axes="YX", pixel_size=SIZE) as intensity:
        OMEMultiSeriesWriter(source, tile_size=16, pyramid_levels=1).write([
            OMEImageSeries("mean", intensity, downsample="mean"),
            OMEImageSeries("nearest", intensity, downsample="nearest"),
        ])
    concat([ConcatSeries(source, 1), ConcatSeries(source, 0)], target,
           tile_size=16, pyramid_levels=1)
    for path, nearest in ((source, 1), (target, 0)):
        for index in (0, 1):
            with open_image(path, series=index) as image:
                assert image.origin_yx is None and image.levels[1].origin_yx is None
                offset = -0.5 if index == nearest else 0.
                assert image.levels[1].offset_yx == pytest.approx((offset, offset))
                if index == nearest:
                    np.testing.assert_array_equal(image.asarray(level=1), data[::2, ::2])
                else:
                    with image.resample(scale=0.5) as reduced:
                        assert reduced.source_level == 1


def test_sampling_record_is_strict_and_does_not_create_an_origin(tmp_path):
    path = tmp_path / "labels.ome.tif"
    with LabelImage.from_array(np.ones((32, 32), np.uint8), pixel_size=SIZE) as image:
        OMETiffWriter(path, tile_size=16, pyramid_levels=1).write(image)
    with tifffile.TiffFile(path) as tiff:
        root = etree.fromstring(tiff.ome_metadata.encode("utf-8"))
    image = root.find("{*}Image")
    record = read_geometry(root, image)
    assert record == {"schema": "omeify.sampling/1", "pyramid_method": "nearest"}
    entry = root.find(".//{*}MapAnnotation/{*}Value/{*}M[@K='geometry']")
    for invalid in (record | {"origin_yx_um": [0, 0]}, record | {"pyramid_method": "other"},
                    record | {"schema": "omeify.geometry/1", "origin_yx_um": [0, 0]}):
        entry.text = json.dumps(invalid)
        with pytest.raises(ValueError):
            read_geometry(root, image)
