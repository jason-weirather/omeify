"""Reader cache policy: shared defaults, lazy retention, and caller overrides."""
from __future__ import annotations

import numpy as np
import pytest
import tifffile
from zarr_fixture import fixture as zarr_fixture

from omeify import (
    DEFAULT_CACHE_BYTES,
    AkoyaFusionQPTiffReader,
    AkoyaHEQPTiffReader,
    AkoyaMIFQPTiffReader,
    AperioSVSReader,
    IndicaMIFTiffReader,
    LeicaSCNHEReader,
    OMETiffReader,
    OMEZarrReader,
    open_dataset,
)
from omeify.io.source_reader import source_reader
from omeify.io.tiff import TiffPlaneReader


def _write_source(tmp_path, input_type):
    if input_type == "svs":
        path = tmp_path / "source.svs"
        values = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
        tifffile.imwrite(
            path, values, photometric="rgb", metadata=None, tile=(16, 16),
            compression="lzw", description="Aperio Image Library v10|MPP = 0.5",
        )
    else:
        values = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32)
        path = tmp_path / ("source.ome.tif" if input_type == "ome_tiff" else "source.zarr")
        if input_type == "ome_tiff":
            tifffile.imwrite(
                path, values, ome=True, photometric="minisblack", tile=(16, 16),
                compression="lzw", metadata={"axes": "YX"},
            )
        else:
            zarr_fixture(path, data=values, axes="yx", levels=1)
    return path, values


@pytest.mark.parametrize("input_type", ["ome_tiff", "ome_zarr"])
def test_default_budget_is_lazy_and_borrowed_planes_share_it(tmp_path, input_type):
    values = np.arange(2 * 2 * 32 * 32, dtype=np.uint16).reshape(2, 2, 32, 32)
    path = tmp_path / ("stack.ome.tif" if input_type == "ome_tiff" else "stack.zarr")
    if input_type == "ome_tiff":
        tifffile.imwrite(
            path, values, ome=True, photometric="minisblack", tile=(16, 16),
            compression="lzw", metadata={"axes": "ZCYX", "PhysicalSizeZ": 1.0},
        )
        reader_class = OMETiffReader
    else:
        zarr_fixture(path, data=values.transpose(1, 0, 2, 3), axes="czyx", levels=1)
        reader_class = OMEZarrReader

    with reader_class(path, z=0) as reader:
        source = reader._source
        decoded = source._block_cache
        assert reader.cache_info()["max_bytes"] == DEFAULT_CACHE_BYTES
        assert decoded.info()["resident_bytes"] == 0
        assert decoded.info()["loads"] == 0
        expected_decoded_budget = (DEFAULT_CACHE_BYTES if input_type == "ome_tiff"
                                   else DEFAULT_CACHE_BYTES - DEFAULT_CACHE_BYTES // 4)
        assert decoded.max_bytes == expected_decoded_budget
        assert reader.dataset._source is source

        first = reader.read_region(0, 16, 0, 16, channels=[0])
        np.testing.assert_array_equal(first, values[0, 0:1, :16, :16])
        loads = reader.cache_info()["loads"]
        with reader.dataset.plane(z=0) as plane:
            np.testing.assert_array_equal(
                plane.read_region(0, 16, 0, 16, channels=[0]), first,
            )
        assert reader.cache_info()["loads"] == loads
        assert reader.cache_info()["hits"] > 0
        assert reader.cache_info()["resident_bytes"] < DEFAULT_CACHE_BYTES

        with open_dataset(path, input_type=input_type) as independent:
            assert independent._source is not source
            assert independent.cache_info()["max_bytes"] == DEFAULT_CACHE_BYTES
            assert independent._source._block_cache.info()["resident_bytes"] == 0


@pytest.mark.parametrize("input_type", ["ome_tiff", "ome_zarr", "svs"])
@pytest.mark.parametrize("budget", [0, 2049])
def test_factory_override_controls_retention_without_changing_pixels(tmp_path, input_type, budget):
    path, values = _write_source(tmp_path, input_type)
    with source_reader(path, input_type=input_type, cache_bytes=budget) as reader:
        decoded = reader._source._block_cache
        expected_decoded_budget = budget if input_type != "ome_zarr" else budget - budget // 4
        assert decoded.max_bytes == expected_decoded_budget

        for bounds in [(0, 16, 0, 16), (0, 32, 0, 32), (0, 16, 0, 16)]:
            y0, y1, x0, x1 = bounds
            np.testing.assert_array_equal(
                reader.read_region(*bounds), values[y0:y1, x0:x1],
            )
            assert decoded.info()["resident_bytes"] <= expected_decoded_budget
            if input_type == "ome_zarr":
                info = reader.cache_info()
                assert info["max_bytes"] == budget
                assert info["encoded_bytes"] <= budget // 4
                assert info["resident_bytes"] == info["decoded_bytes"] + info["encoded_bytes"]
                assert info["resident_bytes"] <= budget
        if budget == 0:
            assert decoded.info()["entries"] == 0
            assert decoded.info()["hits"] == 0


@pytest.mark.parametrize(("reader_class", "input_type"), [
    (AkoyaMIFQPTiffReader, "qptiff_mif"),
    (AkoyaFusionQPTiffReader, "qptiff_fusion"),
    (IndicaMIFTiffReader, "indica_mif"),
    (AkoyaHEQPTiffReader, "qptiff_he"),
    (AperioSVSReader, "svs"),
    (LeicaSCNHEReader, "scn_he"),
])
def test_vendor_construction_honors_default_and_factory_override(
    tmp_path, reader_class, input_type,
):
    # No source is opened during construction. Check every forwarding branch
    # without fabricating unrelated vendor metadata merely to test a budget.
    path = tmp_path / "not-opened.tif"
    default = reader_class(path)
    explicit = reader_class(path, cache_bytes=0)
    selected = source_reader(path, input_type=input_type, cache_bytes=17)
    for reader, expected in [(default, DEFAULT_CACHE_BYTES), (explicit, 0), (selected, 17)]:
        assert not reader.is_open
        assert reader._source._block_cache.info()["max_bytes"] == expected
        assert reader._source._block_cache.info()["resident_bytes"] == 0


def test_standalone_tile_reader_uses_the_shared_default(tmp_path):
    path, values = _write_source(tmp_path, "ome_tiff")
    with tifffile.TiffFile(path) as tiff:
        reader = TiffPlaneReader(tiff.pages[0])
        assert reader._shared_cache.info()["max_bytes"] == DEFAULT_CACHE_BYTES
        assert reader._shared_cache.info()["resident_bytes"] == 0
        np.testing.assert_array_equal(reader.read_region(0, 16, 0, 16), values[:16, :16])
        assert reader._shared_cache.info()["resident_bytes"] == 16 * 16 * values.dtype.itemsize
