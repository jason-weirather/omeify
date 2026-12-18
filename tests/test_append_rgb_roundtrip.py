"""End-to-end registered RGB packaging and recovery on calibrated scalar grids."""

import json

import numpy as np
import pytest
import tifffile

from omeify import PixelSize, append_rgb, extract_rgb, open_image
from omeify.reports import validate_report


@pytest.mark.parametrize(
    "dtype,encoding,decode,storage,recovery",
    [
        ("float32", None, None, "ome_tiff", "ome_tiff"),
        ("uint16", None, None, "ome_tiff", "ome_zarr"),
        ("uint16", "uint16", None, "ome_tiff", "ome_tiff"),
        ("uint16", "uint16", "uint16", "ome_tiff", "ome_tiff"),
        ("uint8", None, "native", "ome_zarr", "ome_tiff"),
        ("float32", "unit", "unit", "ome_zarr", "ome_zarr"),
        ("float32", "uint16", "uint16", "ome_zarr", "ome_tiff"),
    ],
)
def test_append_then_extract_preserves_every_sample(
    tmp_path, dtype, encoding, decode, storage, recovery,
):
    """Exercise default pairs, explicit ranges, channel labels and odd edge tiles."""
    h, w = 35, 49
    panel_path = tmp_path / "panel.ome.tif"
    he_path = tmp_path / "registered.ome.tif"
    combined = tmp_path / ("merged.ome.zarr" if storage == "ome_zarr" else "merged.ome.tif")
    recovered = tmp_path / ("recovered.ome.zarr" if recovery == "ome_zarr" else "recovered.ome.tif")
    size = PixelSize(0.5, 0.75, "µm")
    cal = dict(PhysicalSizeX=size.x, PhysicalSizeY=size.y)

    # Non-RGB channels may be brighter than 255 or contain fractional values.
    y, x = np.indices((h, w))
    panel = np.stack([w * y + x, 2 * x + 5 * y]).astype(dtype)
    if dtype == "float32":
        panel = panel / 7 - 0.25
    scalar = dtype == "uint8"
    names = ("DAPI",) if scalar else ("DAPI", "CD8")
    tifffile.imwrite(
        panel_path, panel[0] if scalar else panel, tile=(16, 16), photometric="minisblack",
        metadata=dict(axes="YX" if scalar else "CYX", Channel={"Name": names}, **cal),
    )
    # Every value in 0..255 occurs in each color, including black and white triples.
    ramp = (w * y + x).astype("uint8")
    rgb = np.stack([ramp, 255 - ramp, ramp ^ 85], axis=-1)
    rgb[0, :2] = [[0, 0, 0], [255, 255, 255]]
    tifffile.imwrite(
        he_path, rgb, tile=(16, 16), photometric="rgb", metadata=dict(axes="YXS", **cal),
    )

    colors = ("H&E Red", "H&E Green", "H&E Blue") if decode else ("RED", "GREEN", "BLUE")
    selectors = dict(zip(("red", "green", "blue"), colors, strict=True)) if decode else {}
    report = append_rgb(
        panel_path, he_path, combined, output_format=storage, pyramid_levels=1, tile_size=16,
        **selectors, **({"encoding": encoding} if encoding else {}),
    )
    validate_report(report, "rgb_append_report.schema.json")
    json.dumps(report, allow_nan=False)
    assert report["encoding"] == (encoding or "native")
    assert report["source_dtype"] == dtype
    assert report["source_channel_count"] == len(names)
    assert report["channels"] == [
        {"color": color, "output_name": colors[i], "output_index": len(names) + i}
        for i, color in enumerate(("RED", "GREEN", "BLUE"))
    ]
    expected = np.moveaxis(rgb, -1, 0).astype(dtype)
    if encoding == "uint16":
        expected *= 257
    if encoding == "unit":
        expected /= 255
    with open_image(combined) as merged:
        assert merged.axes == "CYX" and merged.image_type == "multichannel"
        assert merged.dtype == panel.dtype
        assert merged.channel_names == names + colors
        assert merged.pixel_size == size
        assert len(merged.levels) == 2
        planes = merged.asarray()
        np.testing.assert_array_equal(planes[:len(names)], panel[:len(names)])
        np.testing.assert_array_equal(planes[len(names):], expected)

    result = extract_rgb(
        combined, recovered, output_format=recovery, pyramid_levels=1, tile_size=16,
        **selectors, **({"encoding": decode} if decode else {}),
    )
    validate_report(result, "rgb_extraction_report.schema.json")
    assert result["input_format"] == storage and result["output_format"] == recovery
    assert result["requested_encoding"] == (decode or "auto")
    assert result["encoding"] == (decode or ("high-byte" if encoding == "uint16" else "native"))
    with open_image(recovered) as image:
        assert image.axes == "YXS" and image.image_type == "rgb"
        assert image.dtype == np.dtype("uint8")
        assert image.pixel_size == size
        assert len(image.levels) == 2
        np.testing.assert_array_equal(image.asarray(), rgb)
