"""Consumer requirements check the interpreted source before any pixel operation."""

import numpy as np
import pytest
import tifffile
from zarr_fixture import fixture as zarr_fixture

import omeify
from omeify.io.tiff import TiffPlaneReader


def _write(path, axes):
    sizes = {"T": 2, "C": 3, "Z": 2, "Y": 16, "X": 24}
    size = tuple(sizes[axis] for axis in axes)
    pixels = np.arange(np.prod(size), dtype=np.uint16).reshape(size)
    tifffile.imwrite(
        path, pixels, ome=True, photometric="minisblack",
        metadata={"axes": axes, "PhysicalSizeX": .5, "PhysicalSizeY": .5,
                  "PhysicalSizeZ": 2., "TimeIncrement": 1.},
    )
    return path


@pytest.fixture
def metadata_only(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("A mismatched source must be rejected before reading pixels")

    monkeypatch.setattr(TiffPlaneReader, "read_region", unexpected)


@pytest.mark.parametrize("opener", [omeify.open_image, omeify.open_dataset])
def test_requirement_is_checked_on_every_open(tmp_path, opener, metadata_only):
    path = tmp_path / "plain.tif"
    data = np.zeros((16, 16, 3), dtype=np.uint8)
    tifffile.imwrite(path, data, photometric="rgb", metadata=None)
    reader = opener(path, require_image_type="rgb")
    assert not reader.is_open
    with reader:
        assert reader.image_type == "rgb"
    # Reuse this reader on a new session with different semantics on disk.
    tifffile.imwrite(path, data.transpose(2, 0, 1), photometric="minisblack",
                     metadata={"axes": "CYX"})
    with pytest.raises(ValueError) as error, reader:
        pytest.fail("Three scalar channels are not RGB")
    assert "rgb" in str(error.value) and "multichannel" in str(error.value)
    assert not reader.is_open


@pytest.mark.parametrize("opener", [omeify.open_image, omeify.open_dataset])
def test_labels_require_explicit_interpretation(tmp_path, opener):
    path = _write(tmp_path / "objects.ome.tif", "YX")
    with pytest.raises(ValueError, match="multichannel"), opener(path, require_image_type="label"):
        pass
    with opener(path, image_type="label", require_image_type="label") as labels:
        assert labels.image_type == "label"
        assert labels.input_format == "ome_tiff"
    with pytest.raises(ValueError, match="label"), opener(
        path, image_type="label", require_image_type="multichannel",
    ):
        pass
    with pytest.raises(ValueError), opener(path, require_image_type="he"):
        pass


def test_discovery_checks_the_selected_series(tmp_path, metadata_only):
    path = tmp_path / "images.tif"
    with tifffile.TiffWriter(path) as writer:
        writer.write(np.zeros((16, 16, 3), np.uint8), photometric="rgb", metadata=None)
        writer.write(np.zeros((16, 16), np.uint16), photometric="minisblack", metadata=None)
    with pytest.raises(ValueError, match="multichannel"):
        omeify.describe_source(path, require_image_type="rgb")
    for index, kind in enumerate(("rgb", "multichannel")):
        result = omeify.describe_source(path, series=index, require_image_type=kind)
        assert not result.unavailable
        image, = result.images
        assert (image.series, image.image_type, image.input_format) == (index, kind, "tiff")


@pytest.mark.parametrize(("operation", "axes", "options"), [
    (omeify.convert, "CYX", {}),
    (omeify.convert, "TCZYX", {}),
    (omeify.mutate, "CYX", {"dtype": "uint8"}),
    (omeify.mutate, "TCZYX", {"dtype": "uint8"}),
    (omeify.crop, "CYX", {"bounds": (0, 0, 8, 8)}),
    (omeify.extract_rgb, "CYX", {"red": 0, "green": 1, "blue": 2}),
    (omeify.probe_rgb, "CYX", {"red": 0, "green": 1, "blue": 2}),
])
def test_requirement_precedes_workflow_reads_and_publication(
    tmp_path, operation, axes, options, metadata_only,
):
    source = _write(tmp_path / "signal.ome.tif", axes)
    target = tmp_path / "output.ome.tif"
    args = (source,) if operation is omeify.probe_rgb else (source, target)
    with pytest.raises(ValueError) as error:
        operation(*args, require_image_type="rgb", **options)
    assert "rgb" in str(error.value) and "multichannel" in str(error.value)
    assert not target.exists()


def test_file_format_follows_borrowed_grids(tmp_path):
    path = _write(tmp_path / "signal.ome.tif", "CYX")
    with (
        omeify.open_dataset(path, require_image_type="multichannel") as dataset,
        dataset.select(channels=(2, 0)) as subset,
        subset.plane() as plane,
        plane.at_level(0) as level,
        level.crop(1, 13, 3, 21) as region,
        region.resample(scale=.5) as smaller,
        smaller.with_metadata(channel_names=("A", "B")) as renamed,
    ):
        for item in (dataset, subset, plane, level, region, smaller, renamed):
            assert item.input_format == "ome_tiff"
            assert item.image_type == "multichannel"


def test_arrays_have_no_input_format():
    values = np.zeros((8, 12), np.uint16)
    with (
        omeify.MultichannelImage.from_array(values, axes="YX") as image,
        omeify.ImageDataset.from_array(values, axes="YX") as dataset,
        dataset.plane() as plane,
    ):
        assert image.input_format is dataset.input_format is plane.input_format is None


def test_three_zarr_channels_need_an_explicit_rgb_interpretation(tmp_path):
    path = tmp_path / "channels.ome.zarr"
    pixels = np.arange(3 * 16 * 24, dtype=np.uint8).reshape(3, 16, 24)
    zarr_fixture(path, data=pixels, levels=1)
    with pytest.raises(ValueError, match="multichannel"):
        omeify.describe_source(path, require_image_type="rgb")
    requested = {"image_type": "rgb", "require_image_type": "rgb"}
    description, = omeify.describe_source(path, **requested).images
    assert (description.input_format, description.image_type) == ("ome_zarr", "rgb")
    with omeify.open_image(path, **requested) as image:
        np.testing.assert_array_equal(image.asarray(), np.moveaxis(pixels, 0, -1))
