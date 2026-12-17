"""Recover well-mapped scalar pixels without assigning an untrustworthy identity."""

from copy import deepcopy

import numpy as np
import pytest
import tifffile
from click.testing import CliRunner
from lxml import etree

from omeify import open_dataset, open_image
from omeify.cli import main
from omeify.io.plane_times import plane_delta_t
from omeify.utils.miti_header_validator import validate_miti_ome_tiff_header


def _acquisition(path, fields=2, channels=1):
    pixels = np.arange(fields * channels * 256, dtype=np.uint16).reshape(fields, channels, 16, 16)
    with tifffile.TiffWriter(path, ome=True) as writer:
        for i, data in enumerate(pixels):
            writer.write(
                data.squeeze(), photometric="minisblack",
                metadata={"axes": "YX" if channels == 1 else "CYX", "Name": f"Field {i}",
                          "PhysicalSizeX": 0.65, "PhysicalSizeY": 0.65},
            )
    root = etree.fromstring(tifffile.tiffcomment(path).encode())
    ns = etree.QName(root).namespace
    for i, px in enumerate(root.findall("./{*}Image/{*}Pixels")):
        data = px.find("{*}TiffData")
        data.attrib.update({"FirstC": "0", "FirstZ": "0", "FirstT": "0"})
        # Same UUID, stale filename. The header still describes local pixels.
        etree.SubElement(data, f"{{{ns}}}UUID", FileName="old.ome.tif").text = root.get("UUID")
        for channel in px.findall("{*}Channel"):
            px.remove(channel)
        for c in range(4):
            data.addprevious(etree.Element(
                f"{{{ns}}}Channel", ID=f"Channel:{i}:{c}", SamplesPerPixel="1", Name=f"Stale {c}",
            ))
            etree.SubElement(px, f"{{{ns}}}Plane", TheC=str(c), TheZ="0", TheT="0",
                             DeltaT=str(12 + c), ExposureTime="0.4", PositionX="100")
    tifffile.tiffcomment(path, etree.tostring(root, encoding="UTF-8"))
    return pixels


@pytest.mark.parametrize("channels", [1, 2])
def test_confirmed_scalar_channels_read_and_convert(tmp_path, channels):
    source, output = tmp_path / "fields.ome.tif", tmp_path / "out.ome.tif"
    expected = _acquisition(source, channels=channels)[1].squeeze()
    names = tuple(f"Channel {i + 1}" for i in range(channels))
    with (
        pytest.warns(UserWarning, match="Surplus OME Channel"),
        open_dataset(source, series=1) as ds,
    ):
        assert not ds.acquisition_plane()
        assert plane_delta_t(ds) == ()
        with ds.plane() as image:
            assert image.channel_names == names
            assert all(c.id_is_generated and not c.source_metadata for c in image.channels)
            assert image.pixel_size.x == image.pixel_size.y == 0.65
            np.testing.assert_array_equal(image.asarray(), expected)

    with pytest.warns(UserWarning, match="Surplus OME Channel"):
        result = CliRunner().invoke(main, ["convert", str(source), "--series", "1",
                                           "-o", str(output), "-v"])
    assert result.exit_code == 0, (result.output, result.exception)
    with tifffile.TiffFile(output) as tif:
        xml = tif.ome_metadata
        assert validate_miti_ome_tiff_header(xml).is_valid
        assert "Stale" not in xml and "DeltaT" not in xml and "PositionX" not in xml
        assert len(etree.fromstring(xml.encode()).findall(".//{*}Channel")) == channels
        np.testing.assert_array_equal(tif.asarray(), expected)
    with open_image(output) as image:
        assert image.channel_names == names
        assert image.pixel_size.x == image.pixel_size.y == 0.65


@pytest.mark.parametrize("problem", [
    "packed", "duplicate", "external", "incomplete", "implicit", "too_few", "overlap",
])
def test_surplus_channels_cannot_resolve_ambiguous_storage(tmp_path, problem):
    path = tmp_path / "fields.ome.tif"
    _acquisition(path)
    root = etree.fromstring(tifffile.tiffcomment(path).encode())
    px = root.find("./{*}Image/{*}Pixels")
    data = px.find("{*}TiffData")
    if problem == "packed":
        px.find("{*}Channel").set("SamplesPerPixel", "3")
    elif problem == "duplicate":
        px.append(deepcopy(data))
    elif problem == "external":
        data.find("{*}UUID").text = "urn:uuid:00000000-0000-0000-0000-000000000000"
    elif problem == "incomplete":
        px.set("SizeT", "2")
    elif problem == "too_few":
        px.set("SizeC", "5")
    elif problem == "overlap":
        data.set("IFD", "1")
    else:
        data.attrib.clear()
    tifffile.tiffcomment(path, etree.tostring(root, encoding="UTF-8"))
    with pytest.raises(ValueError, match="associate TIFF series|SamplesPerPixel"), open_image(path):
        pass
