"""Run with python -I from a fresh wheel environment outside the source checkout.

Unlike unit fixtures, this requires real codecs and the real OME XSD. It does not
use a scanner image or certify any downstream scientific pipeline.
"""
from __future__ import annotations

import json
import runpy
from importlib.metadata import metadata, version
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

import aiohttp
import czifile
import imagecodecs
import numpy as np
import tifffile
import zarr

import omeify
from omeify import (
    LabelImage, MultichannelImage, OMEImageSeries, OMEMultiSeriesWriter, OMETiffWriter,
    OMEZarrWriter, PixelSize, RGBImage, ZarrInspector, convert,
)
from omeify.io import CZIReader, OMETiffLabelReader, OMETiffReader, OMEZarrReader
from omeify.reports import report_validator, validate_report
from omeify.utils.ome_schema_validator import OMESchemaValidator


def main() -> None:
    checkout = Path(__file__).resolve().parents[1]
    assert checkout not in Path(omeify.__file__).resolve().parents, "Source checkout was imported"
    assert omeify.__version__ == version("omeify")
    assert version("omeify") != "0+unknown"
    distribution = metadata("omeify")
    assert distribution["Requires-Python"] == ">=3.12"
    requirements = distribution.get_all("Requires-Dist") or []
    assert any(r.startswith("zarr") and ";" not in r for r in requirements)
    assert any(r.startswith("czifile") and ";" not in r for r in requirements)
    assert any(r.startswith("fsspec[http]") and ";" not in r for r in requirements)
    assert not {"zarr", "czi"}.intersection(distribution.get_all("Provides-Extra") or [])
    assert any(r.startswith("pyisyntax") and ";" not in r for r in requirements)
    assert czifile.CziFile
    assert aiohttp.ClientSession  # HTTP transport is part of the plain installation.
    OMESchemaValidator()
    assert imagecodecs.jpeg_decode and imagecodecs.lzw_decode
    schemas = [p.name for p in files("omeify.schemas").iterdir()
               if p.name.endswith(".schema.json")]
    for name in schemas:
        report_validator(name)
    assert "write_report.schema.json" in schemas
    assert "crop_provenance.schema.json" in schemas
    assert "ome_zarr_profile.schema.json" in schemas
    assert "zarr_write_report.schema.json" in schemas
    assert "zarr_inspection.schema.json" in schemas
    assert {"ome_geometry.schema.json", "stack_geometry.schema.json"}.isdisjoint(schemas)
    assert "ome_zarr_collection.schema.json" in schemas
    assert "ome_zarr_manifest.schema.json" in schemas
    assert not hasattr(omeify, "AkoyaComponentTiffReader")
    size = PixelSize(.5, .7, "µm")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        # Load only the independent byte-fixture builder, never the source package.
        native = runpy.run_path(str(Path(__file__).with_name("isyntax_native_fixture.py")))
        slide = native["write_native_isyntax"](root / "slide.isyntax")
        with omeify.open_image(slide) as image:
            assert image.inspect().report["format"] == "iSyntax"
            assert image.shape == (482, 982, 3)
            np.testing.assert_array_equal(image.read_region(0, 1, 502, 504),
                                          [[[0, 0, 0], [255, 255, 255]]])
        fixture = runpy.run_path(str(Path(__file__).with_name("czi_fixture.py")))
        czi_values = np.arange(2 * 17 * 19, dtype=np.uint16).reshape(2, 17, 19)
        czi_path = root / "signal.czi"
        fixture["write_czi"](czi_path, czi_values, axes="CYX", pixel_size=(.5, .75))
        with CZIReader(czi_path) as image:
            np.testing.assert_array_equal(image.asarray(), czi_values)
            assert image.pixel_size == PixelSize(.5, .75, "µm")
            with image.crop(1, 17, 3, 19) as roi, roi.resample(scale=0.5) as view:
                assert isinstance(view.transform, omeify.SpatialTransform)
                assert view.spatial_shape == (8, 8)
                assert view.transform.offset_yx == (1, 3)
                np.testing.assert_array_equal(view.asarray(level=0), czi_values[:, 1:, 3:])
                expected = czi_values[:, 1:, 3:].reshape(2, 8, 2, 8, 2).mean((2, 4))
                np.testing.assert_array_equal(view.asarray(), np.rint(expected))
        for output_format, suffix, reader in (
            ("ome_tiff", "tif", OMETiffReader),
            ("ome_zarr", "zarr", OMEZarrReader),
        ):
            path = root / f"from-czi.ome.{suffix}"
            convert(czi_path, path, input_format="czi", output_format=output_format,
                    tile_size=16, pyramid_levels=0)
            with reader(path) as image:
                np.testing.assert_array_equal(image.asarray(), czi_values)
                assert image.pixel_size == PixelSize(.5, .75, "µm")

        values = np.arange(2 * 33 * 49, dtype=np.uint16).reshape(2, 33, 49)
        with MultichannelImage.from_array(values, axes="CYX", pixel_size=size) as image:
            report = OMETiffWriter(root / "signal.ome.tif", tile_size=16,
                                   pyramid_levels=2).write(image)
        validate_report(report, "write_report.schema.json")
        assert report["options"]["compression"] == "LZW"
        json.dumps(report, allow_nan=False)
        with OMETiffReader(root / "signal.ome.tif") as image:
            np.testing.assert_array_equal(image.asarray(), values)
            assert image.pixel_size == size and len(image.levels) == 3

        # The same ordinary installation must write, inspect, and convert Zarr.
        zarr_path = root / "signal.ome.zarr"
        with OMETiffReader(root / "signal.ome.tif") as image:
            with image.with_metadata(origin_yx=(12.5, -7.0)) as located:
                report = OMEZarrWriter(zarr_path, tile_size=16, pyramid_levels=2).write(located)
        validate_report(report, "zarr_write_report.schema.json")
        assert report["verification"]["dense_chunk_inventory_verified"]
        with OMEZarrReader(zarr_path) as image:
            assert image.ngff_version == "0.5"
            assert image.origin_yx == (12.5, -7.0)
            assert image.pixel_size == size and len(image.levels) == 3
            np.testing.assert_array_equal(image.asarray(), values)
        assert ZarrInspector(zarr_path).validation_errors() == ()
        native = zarr.open_group(zarr_path, mode="r", use_consolidated=False)
        try:
            assert native.attrs["ome"]["version"] == "0.5"
            np.testing.assert_array_equal(native["0"][:], values)
        finally:
            native.store.close()
        converted = root / "from-zarr.ome.tif"
        report = convert(zarr_path, converted, input_format="ome_zarr", compression="Deflate",
                         tile_size=16, pyramid_levels=2)
        validate_report(report, "conversion_report.schema.json")
        with OMETiffReader(converted) as image:
            np.testing.assert_array_equal(image.asarray(), values)
            assert image.origin_yx is None
        convert(converted, root / "round-trip.ome.zarr", input_format="ome_tiff",
                output_format="ome_zarr", tile_size=16, pyramid_levels=2)
        with OMEZarrReader(root / "round-trip.ome.zarr") as image:
            np.testing.assert_array_equal(image.asarray(), values)
            assert image.origin_yx == (0., 0.)

        rgb = np.full((64, 96, 3), (230, 91, 170), np.uint8)
        labels = np.arange(64 * 96, dtype=np.uint32).reshape(64, 96)
        with (RGBImage.from_array(rgb, pixel_size=size) as image,
              LabelImage.from_array(labels, pixel_size=size) as label_image):
            report = OMETiffWriter(root / "rgb.ome.tif", tile_size=32,
                                   pyramid_levels=1).write(image)
            assert report["options"]["jpeg_subsampling"] == "422"
            with OMETiffReader(root / "rgb.ome.tif") as decoded:
                for level in range(2):
                    np.testing.assert_allclose(decoded.asarray(level=level)[8, 8],
                                               rgb[8, 8], atol=4, rtol=0)
            report = OMEMultiSeriesWriter(root / "pair.ome.tif", tile_size=32,
                                          pyramid_levels=1).write([
                OMEImageSeries("RGB", image), OMEImageSeries("Labels", label_image),
            ])
            validate_report(report, "multi_series_report.schema.json")
            json.dumps(report, allow_nan=False)
        with OMETiffLabelReader(root / "pair.ome.tif", series=1) as image:
            np.testing.assert_array_equal(image.asarray(), labels)
        with tifffile.TiffFile(root / "rgb.ome.tif") as tiff:
            assert int(tiff.pages[0].photometric) == 6
            assert tuple(tiff.pages[0].tags["YCbCrSubSampling"].value) == (2, 1)
    print(
        f"Installed omeify {omeify.__version__}: {len(schemas)} schemas; "
        "real TIFF/CZI/Zarr, LZW/JPEG/label and cross-format checks passed"
    )


if __name__ == "__main__":
    main()
