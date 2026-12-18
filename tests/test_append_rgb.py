"""Grid, range, source ownership and file safety for append-rgb."""
from unittest.mock import Mock

import numpy as np
import pytest
import tifffile

from omeify import MultichannelImage, PixelSize, RGBImage, append_rgb
from omeify.rgb_appending import _AppendRGBSource

SIZE = PixelSize(0.5, 0.75, "µm")
NAMES = ("RED", "GREEN", "BLUE")


@pytest.mark.parametrize("scalar", [True, False])
def test_reads_only_requested_rectangles_and_preserves_channel_order(scalar):
    data = np.arange(2 * 53 * 43, dtype="float32").reshape(2, 53, 43)
    colors = np.arange(53 * 43 * 3, dtype="uint8").reshape(53, 43, 3)
    with (
        MultichannelImage.from_array(
            data[0] if scalar else data, axes="YX" if scalar else "CYX", pixel_size=SIZE,
        ) as panel,
        RGBImage.from_array(colors, pixel_size=PixelSize(500, 750, "nm")) as rgb,
        MultichannelImage(_AppendRGBSource(
            panel, rgb, names=NAMES, encoding="native",
        )) as view,
    ):
        n = panel.channel_count
        panel.read_region = Mock(wraps=panel.read_region)
        rgb.read_region = Mock(wraps=rgb.read_region)
        bounds = (7, 14, 27, 32)
        tile = view.read_region(*bounds, channels=(n + 2, n, n + 2))
        expected = np.concatenate((data[:n], np.moveaxis(colors, -1, 0)))[:, 7:14, 27:32]
        np.testing.assert_array_equal(tile, expected[[n + 2, n, n + 2]])
        panel.read_region.assert_not_called()
        rgb.read_region.assert_called_once_with(*bounds)
        tile = view.read_region(*bounds, channels=(0, 0))
        np.testing.assert_array_equal(tile, expected[[0, 0]])
        assert rgb.read_region.call_count == 1
        panel.read_region.reset_mock()
        order = [n + 1, n - 1, n, 0, 0]
        np.testing.assert_array_equal(view.read_region(*bounds, channels=order), expected[order])
        assert panel.read_region.call_count == 1
        assert panel.read_region.call_args.args == bounds
        assert rgb.read_region.call_count == 2
        assert rgb.read_region.call_args.args == bounds


@pytest.mark.parametrize("shape,size,match", [
    ((10, 21, 3), SIZE, "Spatial shapes differ"),
    ((10, 20, 3), PixelSize(0.5, 0.5, "µm"), "Pixel sizes differ"),
    ((10, 20, 3), None, "Missing calibration"),
])
def test_refuses_grid_mismatches_before_reading(shape, size, match):
    with (
        MultichannelImage.from_array(
            np.zeros((10, 20), "uint16"), axes="YX", pixel_size=SIZE,
        ) as panel,
        RGBImage.from_array(np.zeros(shape, "uint8"), pixel_size=size) as rgb,
        pytest.raises(ValueError, match=match),
    ):
        _AppendRGBSource(panel, rgb, names=NAMES, encoding="native")


def test_conflicting_known_origins():
    with (
        MultichannelImage.from_array(
            np.zeros((10, 20), "uint16"), axes="YX", pixel_size=SIZE,
        ) as panel,
        RGBImage.from_array(np.zeros((10, 20, 3), "uint8"), pixel_size=SIZE) as rgb,
        panel.with_metadata(origin_yx=(1, 2)) as fixed,
        rgb.with_metadata(origin_yx=(0, 2)) as shifted,
        pytest.raises(ValueError, match="origins differ"),
    ):
        _AppendRGBSource(fixed, shifted, names=NAMES, encoding="native")


@pytest.mark.parametrize("dtype,encoding,match", [
    ("int8", "native", "int8"),
    ("uint8", "uint16", "uint16 encoding"),
    ("int16", "uint16", "uint16 encoding"),
    ("uint16", "unit", "unit encoding"),
    ("float32", "auto", "encoding"),
])
def test_unrepresentable_storage_fails_before_writing(dtype, encoding, match):
    with (
        MultichannelImage.from_array(
            np.zeros((10, 20), dtype), axes="YX", pixel_size=SIZE,
        ) as panel,
        RGBImage.from_array(np.zeros((10, 20, 3), "uint8"), pixel_size=SIZE) as rgb,
        pytest.raises((TypeError, ValueError), match=match),
    ):
        _AppendRGBSource(panel, rgb, names=NAMES, encoding=encoding)


def test_api_protects_inputs_and_existing_destination(tmp_path):
    panel, rgb, out = [tmp_path / f"{name}.ome.tif" for name in ("panel", "rgb", "combined")]
    cal = dict(PhysicalSizeX=0.5, PhysicalSizeY=0.5)
    tifffile.imwrite(
        panel, np.zeros((16, 16), "uint16"), photometric="minisblack",
        metadata=dict(axes="YX", Channel={"Name": ["DAPI"]}, **cal),
    )
    tifffile.imwrite(
        rgb, np.zeros((16, 16, 3), "uint8"), photometric="rgb", metadata=dict(axes="YXS", **cal),
    )
    out.write_bytes(b"previous")
    before = [path.read_bytes() for path in (panel, rgb, out)]
    for path in (panel, rgb):
        with pytest.raises(ValueError, match="different paths"):
            append_rgb(panel, rgb, path, overwrite=True)
    with pytest.raises(FileExistsError):
        append_rgb(panel, rgb, out)
    for kwargs, message in [
        (dict(red=" DAPI "), "already present"), (dict(red="GREEN"), "distinct"),
        (dict(blue=" "), "nonempty"), (dict(compression="JPEG"), "JPEG output"),
    ]:
        with pytest.raises(ValueError, match=message):
            append_rgb(panel, rgb, out, overwrite=True, **kwargs)
    with pytest.raises(ValueError, match="multichannel"):
        append_rgb(rgb, rgb, out, overwrite=True)
    with pytest.raises(ValueError, match="rgb"):
        append_rgb(panel, panel, out, overwrite=True)
    assert [path.read_bytes() for path in (panel, rgb, out)] == before
