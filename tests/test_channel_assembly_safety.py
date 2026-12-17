"""A scalar channel stack must not corrupt identity, geometry or label semantics."""

import numpy as np
import pytest

from omeify import ImageLevel, LabelImage, MultichannelImage, PixelSize


def test_repeated_assembly_keeps_source_ids_including_unknown_ids():
    data = np.arange(3 * 8 * 10).reshape(3, 8, 10)
    with (
        MultichannelImage.from_array(data, axes="CYX", channel_ids=("A", None, "C")) as image,
        image.crop(1, 7, 2, 8) as roi,
        MultichannelImage.from_channels([roi[2], roi[1]]) as first,
        MultichannelImage.from_channels([first[1], first[0], first[0]]) as second,
    ):
        assert [c.source_id for c in second.channels] == [None, "C", "C"]
        assert len({c.id for c in second.channels}) == 3
        np.testing.assert_array_equal(second.asarray(), data[[1, 2, 2], 1:7, 2:8])


def test_channel_stack_does_not_implicitly_turn_labels_into_intensities():
    labels = np.array([[0, 2], [2, 0]], dtype=np.uint16)
    with (
        LabelImage.from_array(labels) as image,
        image.crop(0, 2, 0, 2) as view,
        pytest.raises(ValueError, match="labels"),
    ):
        MultichannelImage.from_channels([view[0]])


def test_sibling_crops_require_matching_native_grids_even_without_a_stage_origin():
    data = np.arange(2 * 10 * 12).reshape(2, 10, 12)
    size = PixelSize(0.5, 0.5, "µm")
    with (
        MultichannelImage.from_array(data, axes="CYX", pixel_size=size) as image,
        image.with_metadata(channel_names=("A", "B")) as renamed,
        image.crop(0, 10, 0, 10) as left,
        renamed.crop(0, 10, 2, 12) as right,
        MultichannelImage.from_array(data, axes="CYX", pixel_size=size) as other,
        other.crop(0, 10, 2, 12) as independent,
    ):
        with pytest.raises(ValueError, match="spatial grid"):
            MultichannelImage.from_channels([left[0], independent[0], right[1]], pixel_size=size)
        # Different observations do not inherently share native coordinates.
        with MultichannelImage.from_channels([left[0], independent[1]]) as stack:
            np.testing.assert_array_equal(stack.asarray()[1], data[1, :, 2:])


def test_matching_is_evaluated_after_selecting_an_absolute_level():
    data = np.arange(2 * 8 * 8).reshape(2, 8, 8)
    with (
        MultichannelImage.from_array(data, axes="CYX") as image,
        image.resample(scale=0.5) as preview,
        image.crop(0, 4, 0, 4) as corner,
    ):
        with pytest.raises(ValueError, match="spatial grid"):
            MultichannelImage.from_channels([preview[0], corner[1]])
        with MultichannelImage.from_channels([preview[0], image[1]], level=0) as stack:
            np.testing.assert_array_equal(stack.asarray(), data)


def test_crops_of_one_unaligned_level_can_still_be_compared():
    data = np.arange(16 * 16).reshape(16, 16)
    levels = (
        ImageLevel(0, "YX", data.shape),
        ImageLevel(1, "YX", (8, 8), downsample_yx=(2, 2), offset_yx=None),
    )
    with (
        MultichannelImage.from_array(
            data, axes="YX", levels=levels, level_arrays=[data[::2, ::2]],
        ) as image,
        image.at_level(1) as preview,
        preview.crop(0, 4, 0, 4) as left,
        preview.crop(0, 4, 4, 8) as right,
        pytest.raises(ValueError, match="spatial grid"),
    ):
        MultichannelImage.from_channels([left[0], right[0]])
