"""Plain TIFF access through the shared public API."""
import numpy as np
import pytest
import tifffile

from omeify import PixelSize, convert, describe_source, open_image
from omeify.io.tiff import TiffPlaneReader
from omeify.reports import validate_report


@pytest.mark.parametrize("bigtiff", [True, False])
@pytest.mark.parametrize("rgb", [True, False])
def test_plain_regional_read(tmp_path, monkeypatch, bigtiff, rgb):
    path = tmp_path / "ordinary.ndpi"  # A misleading suffix must not change IFD offsets.
    shape = (34, 35, 3) if rgb else (34, 35)
    data = np.arange(np.prod(shape)).reshape(shape).astype("uint8" if rgb else "uint16")
    tifffile.imwrite(
        path, data, photometric="rgb" if rgb else "minisblack", bigtiff=bigtiff,
        tile=(16, 16), compression="deflate", metadata=None, byteorder=">" if bigtiff else "<",
        resolution=(20_000, 25_000), resolutionunit="CENTIMETER",
    )
    decoded = []
    original = TiffPlaneReader._load_segment

    def track(reader, index):
        decoded.append(index)
        return original(reader, index)

    monkeypatch.setattr(TiffPlaneReader, "_load_segment", track)
    with open_image(path) as image:
        assert not decoded
        assert image.image_type == ("rgb" if rgb else "multichannel")
        assert image.axes == ("YXS" if rgb else "YX")
        assert image.channel_count == 1
        assert image.pixel_size == PixelSize(0.5, 0.4, "µm")
        region = image.read_region(32, 34, 32, 35)
    assert len(decoded) == 1
    np.testing.assert_array_equal(region, data[32:, 32:])


@pytest.mark.parametrize("metadata", [None, {}, {"axes": "CYX", "name": "Markers"}])
def test_explicit_channels_or_independent_images(tmp_path, metadata):
    path = tmp_path / "pages.tif"
    data = np.arange(3 * 13 * 19, dtype=np.uint16).reshape(3, 13, 19)
    tifffile.imwrite(path, data, photometric="minisblack", metadata=metadata, rowsperstrip=4)
    count = 1 if metadata else 3
    descriptions = describe_source(path).images
    assert len(descriptions) == count
    with open_image(path, series=count - 1) as image:
        assert descriptions[-1].shape == image.shape
        assert image.image_type == "multichannel"
        assert image.pixel_size is None
        if metadata:
            assert image.series_name == "Markers"
            assert image.axes == "CYX"
            region = image.read_region(3, 10, 2, 14, channels=(2, 0))
            np.testing.assert_array_equal(region, data[[2, 0], 3:10, 2:14])
        else:
            assert image.axes == "YX"
            np.testing.assert_array_equal(image.asarray(), data[2])
    with pytest.raises(IndexError, match="series"), open_image(path, series=count):
        pass


@pytest.mark.parametrize("linked", [True, False])
def test_unrelated_page_with_half_dimensions_is_not_a_pyramid(tmp_path, linked):
    path = tmp_path / "subimages.tif"
    base = np.arange(20 * 24, dtype=np.uint16).reshape(20, 24)
    with tifffile.TiffWriter(path) as writer:
        writer.write(base, metadata=None, subifds=int(linked))
        writer.write(base[::2, ::2], metadata=None, subfiletype=int(linked))
    with open_image(path) as image:
        assert len(image.levels) == (2 if linked else 1)
        assert len(image.series_names) == (1 if linked else 2)
        if linked:
            assert image.levels[1].downsample_yx is None
            region = image.read_region(0, 3, 2, 5, level=1)
            np.testing.assert_array_equal(region, base[0:6:2, 4:10:2])


@pytest.mark.parametrize("layout", ["rgba", "separate", "miniswhite", "orientation", "z"])
def test_unsupported_layouts_are_not_inferred(tmp_path, layout):
    path = tmp_path / "unsupported.tif"
    data = np.zeros((16, 20), dtype=np.uint8)
    options = {"photometric": "minisblack"}
    if layout == "rgba":
        data = np.stack([data] * 4, axis=-1)
        options.update(photometric="rgb", extrasamples="unassalpha")
    elif layout == "separate":
        data = np.stack([data] * 3)
        options.update(photometric="rgb", planarconfig="separate")
    elif layout == "miniswhite":
        options.update(photometric="miniswhite")
    elif layout == "orientation":
        options.update(extratags=[(274, "H", 1, 6, False)])
    else:
        data = np.stack([data] * 3)
        options.update(metadata={"axes": "ZYX"})
    tifffile.imwrite(path, data, **options)
    with pytest.raises(ValueError, match="Plain TIFF|RGB"), open_image(path):
        pass


@pytest.mark.parametrize("axes", ["YX", "CYX", "YXS"])
def test_plain_to_ome_preserves_channel_semantics(tmp_path, axes):
    source, target = tmp_path / "plain.tif", tmp_path / "normalized.ome.tif"
    shape = {"YX": (18, 19), "CYX": (3, 18, 19), "YXS": (18, 19, 3)}[axes]
    data = np.arange(np.prod(shape)).reshape(shape).astype("uint8" if axes == "YXS" else "uint16")
    tifffile.imwrite(
        source, data, photometric="rgb" if axes == "YXS" else "minisblack",
        metadata={"axes": axes}, resolution=(20_000, 25_000), resolutionunit="CENTIMETER",
    )
    report = convert(source, target, compression="Deflate", tile_size=16, pyramid_levels=0)
    validate_report(report, "conversion_report.schema.json")
    assert report["options"]["input_format"] == "tiff"
    with open_image(target) as image:
        assert image.axes == axes
        assert image.pixel_size == PixelSize(0.5, 0.4, "µm")
        np.testing.assert_array_equal(image.asarray(), data)
