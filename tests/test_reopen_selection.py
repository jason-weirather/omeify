"""An implicit singleton choice belongs to the current file session only."""

import numpy as np
import pytest
import tifffile
from czi_fixture import write_czi
from zarr_fixture import fixture as write_zarr

from omeify import open_dataset, open_image


def _write(path, axis, planes):
    values = np.arange(planes * 8 * 12, dtype=np.uint16).reshape(planes, 8, 12) + planes
    axes = axis + "YX"
    if path.suffix == ".czi":
        write_czi(path, values, axes=axes)
    elif path.suffix == ".zarr":
        write_zarr(path, data=values, axes=axes.lower(), levels=1)
    else:
        tifffile.imwrite(path, values, ome=True, photometric="minisblack", metadata={"axes": axes})
    return values


@pytest.mark.parametrize("suffix", [".ome.tif", ".czi", ".ome.zarr"])
@pytest.mark.parametrize("axis", ["Z", "T"])
def test_reopened_image_requires_an_explicit_index_for_new_stack(tmp_path, suffix, axis):
    path = tmp_path / ("image" + suffix)
    first = _write(path, axis, 1)
    implicit = open_image(path)
    explicit = open_image(path, **{axis.lower(): 0})
    for reader in (implicit, explicit):
        with reader:
            np.testing.assert_array_equal(reader.asarray(), first[0])

    stack = _write(path, axis, 3)
    with pytest.raises(ValueError, match="explicit"), implicit:
        pytest.fail("Reusing a reader must not silently select the first plane")
    assert not implicit.is_open
    with explicit:
        np.testing.assert_array_equal(explicit.asarray(), stack[0])

    _write(path, axis, 1)
    with implicit:
        np.testing.assert_array_equal(implicit.asarray(), first[0])


def test_reopened_czi_dataset_drops_disappearing_singleton_axes(tmp_path):
    path = tmp_path / "image.czi"
    values = _write(path, "Z", 1)
    dataset = open_dataset(path)
    with dataset:
        assert dataset.axis_info("Z").size == 1
    write_czi(path, values[0], axes="YX")
    with dataset, dataset.plane() as plane:
        assert dataset.axis_info("Z") is None
        np.testing.assert_array_equal(plane.asarray(), values[0])
