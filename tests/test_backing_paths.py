"""A notebook may change directories between opening, reading and writing."""

import numpy as np
import pytest
import tifffile
from czi_fixture import write_czi
from isyntax_fixture import write_isyntax
from ndpi_helpers import write_ndpi, write_set
from zarr_fixture import fixture

import omeify


@pytest.mark.parametrize("suffix", ["ome.tif", "czi", "isyntax", "ndpis"])
def test_relative_source_cannot_be_overwritten_after_chdir(tmp_path, monkeypatch, suffix):
    source = tmp_path / f"source.{suffix}"
    pixels = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32)
    paths = [source]
    if suffix == "ome.tif":
        tifffile.imwrite(source, pixels, ome=True,
                         metadata={"PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5})
    elif suffix == "czi":
        write_czi(source, pixels, axes="YX")
    elif suffix == "isyntax":
        write_isyntax(source)
    else:
        paths.append(write_ndpi(tmp_path / "member.ndpi", pixels, mode=17))
        write_set(source, *paths[1:])
    before = [path.read_bytes() for path in paths]
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(tmp_path)
    with omeify.open_image(source.name) as image, omeify.open_dataset(source.name) as dataset:
        monkeypatch.chdir(other)
        with dataset.plane() as plane, image.crop(0, 16, 0, 16) as patch:
            for reader in (image, dataset, plane, patch):
                assert reader.backing_paths == tuple(paths)
            for path in paths:
                with pytest.raises(ValueError, match="backing"):
                    omeify.OMETiffWriter(path).write(patch)
    assert [path.read_bytes() for path in paths] == before


def test_relative_store_keeps_reading_original_chunks_after_chdir(tmp_path, monkeypatch):
    source = tmp_path / "sample.ome.zarr"
    other = tmp_path / "other"
    other.mkdir()
    pixels = np.ones((2, 32, 32), dtype=np.uint16)
    fixture(source, data=pixels, levels=1)
    fixture(other / source.name, data=pixels * 2, levels=1)
    monkeypatch.chdir(tmp_path)
    with omeify.open_image(source.name) as image:
        monkeypatch.chdir(other)
        np.testing.assert_array_equal(image.asarray(), pixels)
        with pytest.raises(ValueError, match="backing"):
            omeify.OMETiffWriter(source / "intruder.ome.tif").write(image)
