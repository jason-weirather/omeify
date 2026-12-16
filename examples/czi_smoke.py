"""Check real public CZI acquisitions against both Omeify output formats.

Run ``python examples/czi_smoke.py /path/to/czi-examples --download`` to fetch
the pinned, approximately 26 MiB test set. Downloads occur only when explicitly
requested. The source files are public fixtures in bioio-devs/aicspylibczi; that
repository's GPL-3.0 license remains authoritative for the downloaded files.
No source images or code from that repository are redistributed with Omeify.

The check materializes these *small test images* deliberately for complete pixel
comparison. Ordinary Omeify reads and conversions remain regional. Each scene
is compared with direct czifile reading, converted to lossless OME-TIFF and
OME-Zarr, and independently read back with tifffile and zarr. This establishes
the tested acquisitions, not universal support for every CZI instrument mode.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import tifffile
import zarr
from czifile import CziFile

from omeify import convert, open_dataset, open_image
from omeify.czi_inspection import CziInspector
from omeify.reports import validate_report

COMMIT = "418b4ff0a83c615e11acb80179906fd6b73493e3"
REPOSITORY = "https://github.com/bioio-devs/aicspylibczi"
BASE_URL = f"https://raw.githubusercontent.com/bioio-devs/aicspylibczi/{COMMIT}"
FIXTURES = {
    "s_1_t_1_c_1_z_1.czi": "aeb4e582a1ad39fd10bf4ee1811ee8f7aafcf9d6aa3c9ca508ba71defd461b02",
    "s_3_t_1_c_3_z_5.czi": "9f6a1a154385de9c5655f14df997d2d2460a7655714cc7248d11160331429c27",
    "mosaic_test.czi": "0f9287bfc0e6bdf701186cd2408423fe9dc40b4a44af3e066159c85806f5034a",
    "RGB-8bit.czi": "44593e6210f2f9066f8608c53c31806f4d173d1d26bb3bb5c32b182fb0c0a43e",
    "RGB-8bit_Gplane.npy": "2e71b14c7dd2aeb153a5f214a7956d1f73c053d2f233cfe9a428c6b2f4e99309",
    "Multiscene_CZI_3Scenes.czi":
        "92869e25e363e8dd426113a46e85c9b9760f8e53ca8c0d06a7421f3f42fb421f",
}


def canonical(data, axes, *, rgb=False):
    """Normalize independent reader output for comparison, retaining every pixel."""
    axes = list(axes.upper())
    desired = "TZYXS" if rgb else "TCZYX"
    for axis in tuple(axes):
        if axis not in desired:
            index = axes.index(axis)
            if data.shape[index] != 1:
                raise AssertionError(f"Unexpected non-singleton test dimension {axis}")
            data = np.squeeze(data, axis=index)
            axes.pop(index)
    for axis in desired:
        if axis not in axes:
            data = np.expand_dims(data, 0)
            axes.insert(0, axis)
    return data.transpose([axes.index(axis) for axis in desired])


def prepare(directory, *, download=False):
    directory.mkdir(parents=True, exist_ok=True)
    for name, expected in FIXTURES.items():
        path = directory / name
        if not path.exists():
            if not download:
                raise FileNotFoundError(
                    f"Missing {path}; use --download to fetch the public fixtures",
                )
            url = f"{BASE_URL}/aicspylibczi/tests/resources/{name}"
            with urllib.request.urlopen(url, timeout=60) as response:
                payload = response.read()
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError(f"Pinned fixture digest mismatch: {name}")
            path.write_bytes(payload)
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Local fixture differs from the pinned public example: {name}")
    if download and not (directory / "LICENSE-source.txt").exists():
        with urllib.request.urlopen(f"{BASE_URL}/LICENSE", timeout=60) as response:
            (directory / "LICENSE-source.txt").write_bytes(response.read())


def check_scene(path, series, native_scene, scene, temporary):
    rgb = scene.pixeltype.samples == 3
    expected = canonical(scene.asarray(maxworkers=1), scene.axes, rgb=rgb)
    image_type = "rgb" if rgb else "multichannel"
    with open_dataset(path, series=series, require_image_type=image_type) as dataset:
        assert dataset.input_format == "czi"
        assert dataset.shape == expected.shape
        size_t = expected.shape[0]
        size_z = expected.shape[1 if rgb else 2]
        for t in range(size_t):
            for z in range(size_z):
                with dataset.plane(
                    t=t if dataset.axis_info("T") is not None else None,
                    z=z if dataset.axis_info("Z") is not None else None,
                ) as image:
                    actual = image.asarray()
                    wanted = expected[t, z] if rgb else expected[t, :, z]
                    np.testing.assert_array_equal(actual.reshape(wanted.shape), wanted)
                    h, w = wanted.shape[-3:-1] if rgb else wanted.shape[-2:]
                    y0, y1 = h // 3, min(h, h // 3 + 67)
                    x0, x1 = w // 2, min(w, w // 2 + 71)
                    tile = image.read_region(y0, y1, x0, x1)
                    selected = wanted[y0:y1, x0:x1] if rgb else wanted[:, y0:y1, x0:x1]
                    np.testing.assert_array_equal(tile.reshape(selected.shape), selected)
        source_pixel_size = None if dataset.levels[0].plane_metadata.pixel_size is None else {
            "x_um": dataset.levels[0].plane_metadata.pixel_size.x,
            "y_um": dataset.levels[0].plane_metadata.pixel_size.y,
        }
        source_z_step = None if dataset.axis_info("Z") is None else dataset.axis_info("Z").scale

    converted = []
    for output_format in ("ome_tiff", "ome_zarr"):
        destination = temporary / f"{path.stem}-scene-{series}.{output_format}"
        report = convert(
            path, destination, series=series, output_format=output_format,
            require_image_type=image_type,
            compression="Deflate" if output_format == "ome_tiff" else "ZSTD",
            tile_size=128, pyramid_levels=1, overwrite=False,
        )
        schema = ("dataset_operation_report.schema.json"
                  if report["schema"] == "omeify.dataset_operation/2"
                  else "conversion_report.schema.json")
        validate_report(report, schema)
        if output_format == "ome_tiff":
            with tifffile.TiffFile(destination) as tiff:
                found = canonical(tiff.asarray(), tiff.series[0].axes, rgb=rgb)
        else:
            group = zarr.open_group(str(destination), mode="r")
            multiscale = group.attrs["ome"]["multiscales"][0]
            axes = "".join(axis["name"].upper() for axis in multiscale["axes"])
            if rgb:
                axes = axes.replace("C", "S")
            found = canonical(group["0"][:], axes, rgb=rgb)
        np.testing.assert_array_equal(found, expected)
        with open_dataset(destination, input_format=output_format) as reread:
            assert len(reread.levels) == 2
            if source_z_step is not None and size_z > 1:
                assert np.isclose(reread.axis_info("Z").scale, source_z_step)
        converted.append(output_format)
    return {"series": series, "native_scene": native_scene,
            "shape": list(expected.shape), "dtype": expected.dtype.name,
            "axes": "TZYXS" if rgb else "TCZYX", "pixel_size": source_pixel_size,
            "z_spacing_um": source_z_step, "outputs": converted,
            "all_base_pixels_equal": True, "native_regions_equal": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory for the pinned source examples")
    parser.add_argument("--download", action="store_true", help="Fetch missing public test files")
    parser.add_argument("--report", type=Path, help="Also save the JSON validation result here")
    args = parser.parse_args()
    prepare(args.directory, download=args.download)
    checked = []
    with tempfile.TemporaryDirectory(prefix="omeify-czi-smoke-") as temp:
        for name in FIXTURES:
            if not name.endswith(".czi"):
                continue
            path = args.directory / name
            inspection = CziInspector(path)
            assert not inspection.validation_errors()
            with CziFile(path, squeeze=False) as czi:
                results = [check_scene(path, i, key, czi.scenes[key], Path(temp))
                           for i, key in enumerate(sorted(czi.scenes))]
            checked.append({"file": name, "scenes": results})
        # A reference plane checked into the source repository supplies an
        # additional pixel oracle independent of czifile's RGB reconstruction.
        green = np.load(args.directory / "RGB-8bit_Gplane.npy", allow_pickle=False)
        with open_image(args.directory / "RGB-8bit.czi") as image:
            np.testing.assert_array_equal(image.asarray()[..., 1], green.squeeze())
    result = {"source_repository": REPOSITORY, "source_commit": COMMIT,
              "source_license": f"{BASE_URL}/LICENSE", "files": checked,
              "reference_green_plane_equal": True}
    rendered = json.dumps(result, indent=2)
    if args.report:
        args.report.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
