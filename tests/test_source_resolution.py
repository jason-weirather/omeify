"""Reader selection from acquisition metadata, independent of filenames."""
from __future__ import annotations

import numpy as np
import pytest
import tifffile
from czi_fixture import write_czi
from ndpi_helpers import write_ndpi, write_set
from zarr_fixture import fixture

from omeify import describe_source, open_image
from omeify.io.resolution import resolve_input_format


def _qpi(path, pixels, *, biomarker=False):
    rgb = pixels.shape[-1] == 3
    with tifffile.TiffWriter(path, bigtiff=True) as writer:
        for index, page in enumerate([pixels] if rgb else pixels):
            field = "<Biomarker>Marker B</Biomarker>" if biomarker and index == 1 else ""
            description = (
                "<PerkinElmer-QPI-ImageDescription>"
                f"<Name>Channel {index}</Name>{field}"
                "<Other><Biomarker>Unrelated</Biomarker></Other>"
                "</PerkinElmer-QPI-ImageDescription>"
            )
            writer.write(
                page, photometric="rgb" if rgb else "minisblack", tile=(16, 16),
                description=description, metadata=None,
                software="PerkinElmer-QPI" if not index else False,
            )


@pytest.mark.parametrize("selection", ["auto", "qptiff"])
@pytest.mark.parametrize(("rgb", "biomarker"), [(False, False), (False, True), (True, False)])
def test_qpi_selected_by_samples_and_direct_channel_fields(tmp_path, rgb, biomarker, selection):
    path = tmp_path / "image.svs"
    pixels = np.arange(3 * 16 * 16, dtype="uint8").reshape((16, 16, 3) if rgb else (3, 16, 16))
    _qpi(path, pixels, biomarker=biomarker)
    assert resolve_input_format(path, input_format=selection) == "qptiff"
    with open_image(str(path), input_format=selection) as image:
        assert image.input_format == "qptiff"
        assert image.axes == ("YXS" if rgb else "CYX")
        assert image.image_type == ("rgb" if rgb else "multichannel")
        expected = ("Channel 0", "Marker B" if biomarker else "Channel 1", "Channel 2")
        assert image.channel_names == (("RGB",) if rgb else expected)
        np.testing.assert_array_equal(image.asarray(), pixels)
    if biomarker:
        with open_image(path, input_format="qptiff", channel_name_field="name") as image:
            assert image.channel_names[1] == "Channel 1"
            assert image[1].source_metadata["biomarker"] == "Marker B"


@pytest.mark.parametrize("selection", ["auto", "qptiff"])
def test_qptiff_naming_requires_matching_channel_metadata(tmp_path, selection):
    path = tmp_path / "sample.qptiff"
    _qpi(path, np.zeros((3, 16, 16), dtype="uint16"), biomarker=True)
    # Only one of three channels declares a direct Biomarker.
    with pytest.raises(ValueError, match="missing Biomarker"), open_image(
        path, input_format=selection, channel_name_field="biomarker",
    ):
        pass
    _qpi(path, np.zeros((16, 16, 3), dtype="uint8"))
    with pytest.raises(ValueError, match="channel_name_field"), open_image(
        path, input_format=selection, channel_name_field="name",
    ):
        pass


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_ndpi_set_and_extensionless_member(tmp_path, encoding):
    pixels = np.arange(32 * 48, dtype="uint16").reshape(32, 48)
    ndpi = write_ndpi(tmp_path / "a.ndpi", pixels)
    manifest = write_set(tmp_path / "set.txt", ndpi)
    manifest.write_text(manifest.read_text(), encoding=encoding)
    assert resolve_input_format(manifest) == "ndpis"
    with open_image(manifest) as image:
        np.testing.assert_array_equal(image.channels[0].asarray(), pixels)
    renamed = ndpi.rename(tmp_path / "unknown")
    assert resolve_input_format(renamed) == "ndpi"
    with open_image(renamed) as image:
        np.testing.assert_array_equal(image.channels[0].asarray(), pixels)


def test_disguised_czi(tmp_path):
    pixels = np.arange(32 * 48, dtype="uint16").reshape(32, 48)
    czi = tmp_path / "input.tif"
    write_czi(czi, pixels, axes="YX")
    assert resolve_input_format(czi) == "czi"


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_ngff_store_without_suffix(tmp_path, version):
    zarr = tmp_path / "store"
    fixture(zarr, version=version)
    assert resolve_input_format(zarr) == "ome_zarr"


@pytest.mark.parametrize(
    ("description", "profile"),
    [
        ("Aperio Image Library v10|MPP = 0.5", "svs"),
        ("<?xml version='1.0'?><indica><image/></indica>", "indica"),
        ("<scn><collection/></scn>", "scn"),
        ("<other><indica/></other>", "tiff"),
        (None, "ome_tiff"),
    ],
)
def test_tiff_profile_markers(tmp_path, description, profile):
    path = tmp_path / "source.qptiff"
    pixels = np.zeros((16, 16, 3), dtype="uint8")
    tifffile.imwrite(
        path, pixels, tile=(16, 16), metadata=None, ome=profile == "ome_tiff",
        description=description, photometric="rgb",
    )
    assert resolve_input_format(path) == profile
    with pytest.raises(ValueError, match="QPTIFF|QPI TIFF"), open_image(
        path, input_format="qptiff",
    ):
        pass


def test_conflicts_and_invalid_vendor_metadata_do_not_fall_back_to_plain_tiff(tmp_path):
    path = tmp_path / "input.tif"
    pixels = np.zeros((16, 16), dtype="uint8")
    tifffile.imwrite(path, pixels, software="PerkinElmer-QPI", ome=True)
    with pytest.raises(ValueError, match="Conflicting TIFF"):
        open_image(path)
    tifffile.imwrite(path, pixels, software="PerkinElmer-QPI", metadata=None)
    with pytest.raises(ValueError, match="PerkinElmer-QPI-ImageDescription"), open_image(path):
        pass
    path.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Unrecognized image"):
        open_image(path)


def test_qptiff_image_type_tracks_selected_series_not_the_first_ifd(tmp_path):
    path = tmp_path / "mixed.qptiff"
    # Three scalar channels, RGB thumbnail, scalar pyramid, RGB macro and slide label.
    pages = [(32, False)] * 3 + [(10, True)] + [(16, False)] * 3 + [(8, True), (7, True)]
    with tifffile.TiffWriter(path, bigtiff=True) as writer:
        for i, (size, rgb) in enumerate(pages):
            writer.write(
                np.full((size, size, 3) if rgb else (size, size), i, dtype="uint8"),
                photometric="rgb" if rgb else "minisblack", tile=(16, 16), metadata=None,
                software="PerkinElmer-QPI" if i == 0 else False,
                description=(
                    f"<PerkinElmer-QPI-ImageDescription><Name>Plane {i}</Name>"
                    "</PerkinElmer-QPI-ImageDescription>"
                ),
            )
    images = describe_source(path).images
    assert [image.name for image in images] == ["Baseline", "Thumbnail", "Macro", "Label"]
    assert [image.input_format for image in images] == ["qptiff"] * 4
    assert [image.image_type for image in images] == ["multichannel", "rgb", "rgb", "rgb"]
    with open_image(path) as image:
        assert image.axes == "CYX"
        assert len(image.levels) == 2
        np.testing.assert_array_equal(image.read_region(0, 1, 0, 1)[:, 0, 0], [0, 1, 2])
    for series, expected in enumerate((3, 7, 8), start=1):
        with open_image(path, input_format="qptiff", series=series) as image:
            assert image.axes == "YXS"
            np.testing.assert_array_equal(image.read_region(0, 1, 0, 1), expected)
