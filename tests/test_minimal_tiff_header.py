"""Changes to the default emitted vocabulary require review under CHARTER.md."""
from __future__ import annotations

import numpy as np
import pytest
import tifffile
from lxml import etree

from omeify import LabelImage, MultichannelImage, OMETiffWriter, PixelSize, RGBImage

OME = "{http://www.openmicroscopy.org/Schemas/OME/2016-06}"
XSI = "{http://www.w3.org/2001/XMLSchema-instance}"

# Keep this independent of the producer and the minimum-information validator.
# These are the exact fields of a plain 2D export, not an input allowlist.
FIELDS = {
    "OME": {"Creator", XSI + "schemaLocation"},
    "Image": {"ID"},
    "Pixels": {
        "ID", "BigEndian", "DimensionOrder", "Interleaved", "Type", "SignificantBits",
        "PhysicalSizeX", "PhysicalSizeXUnit", "PhysicalSizeY", "PhysicalSizeYUnit",
        "SizeX", "SizeY", "SizeZ", "SizeT", "SizeC",
    },
    "Channel": {"ID", "Name", "SamplesPerPixel"},
    "LightPath": set(),
    "TiffData": {"IFD", "PlaneCount"},
}
PYRAMID = {
    "AnnotationRef": {"ID"},
    "StructuredAnnotations": set(),
    "MapAnnotation": {"ID", "Namespace"},
    "Value": set(),
    "M": {"K"},
}


@pytest.mark.parametrize("kind", ["rgb", "label", "multichannel"])
@pytest.mark.parametrize("pyramid_levels", [0, 1])
@pytest.mark.parametrize("display_uuid", [False, True])
def test_default_2d_metadata_vocabulary(tmp_path, kind, pyramid_levels, display_uuid):
    size = PixelSize(.25, .5, "µm")
    if kind == "rgb":
        image = RGBImage.from_array(np.ones((64, 64, 3), np.uint8), pixel_size=size)
    elif kind == "label":
        image = LabelImage.from_array(np.ones((64, 64), np.uint32), pixel_size=size)
    else:
        image = MultichannelImage.from_array(
            np.ones((2, 64, 64), np.uint16), axes="CYX", pixel_size=size,
        )
    path = tmp_path / "independent.ome.tif"
    with image, image.with_metadata(origin_yx=(17., -8.)) as located, \
            located.crop(3, 35, 7, 55) as view:
        OMETiffWriter(
            path, tile_size=16, pyramid_levels=pyramid_levels, display_uuid=display_uuid,
        ).write(view)
    with tifffile.TiffFile(path) as tiff:
        root = etree.fromstring(tiff.ome_metadata.encode("utf-8"))

    allowed = FIELDS | (PYRAMID if pyramid_levels else {})
    if display_uuid:
        allowed["OME"] = FIELDS["OME"] | {"UUID"}
        assert root.get("UUID").startswith("urn:uuid:")
    assert {node.tag for node in root.iter()} == {OME + name for name in allowed}
    for node in root.iter():
        name = etree.QName(node).localname
        assert set(node.attrib) == allowed[name], name
        if name != "M":
            assert not (node.text or "").strip()
    if pyramid_levels:
        annotation, = root.findall(".//" + OME + "MapAnnotation")
        assert annotation.get("Namespace") == "openmicroscopy.org/PyramidResolution"
        item, = annotation.findall(".//" + OME + "M")
        assert (item.get("K"), item.text) == ("1", "24 16")
