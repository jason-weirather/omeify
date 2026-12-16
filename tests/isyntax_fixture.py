"""Small metadata-only iSyntax fixture. Use isyntax_native_fixture for pixels."""
from pathlib import Path


def write_isyntax(path: Path) -> Path:
    def attr(key, value):
        return f'<Attribute Name="{key}">{value}</Attribute>'

    def ranges(items):
        return attr("UFS_IMAGE_DIMENSION_RANGES", "".join(
            attr("UFS_IMAGE_DIMENSION_RANGE", value) for value in items
        ))

    def dimension(name, scale=None):
        data = attr("UFS_IMAGE_DIMENSION_NAME", name)
        if scale:
            data += attr("UFS_IMAGE_DIMENSION_UNIT", "MicroMeter")
            data += attr("UFS_IMAGE_DIMENSION_SCALE_FACTOR", scale)
        return f'<DataObject ObjectType="UFSImageDimension">{data}</DataObject>'

    def scanned(kind, data):
        return ('<DataObject ObjectType="DPScannedImage">'
                + attr("PIM_DP_IMAGE_TYPE", kind) + data + '</DataObject>')

    dims = (dimension("x", "0.25") + dimension("y", "0.5") + dimension("component")
            + dimension("scale") + dimension("waveletcoef"))
    general = (attr("UFS_IMAGE_NUMBER_OF_BLOCKS", 48) + attr("UFS_IMAGE_DIMENSIONS", dims)
               + ranges(["11 1 1588", "23 1 1088", "0 1 2", "0 1 2", "0 1 3"]))
    template = ranges(["0 2 254", "0 2 254"]) + attr("UFS_IMAGE_BLOCK_COMPRESSION_METHOD", "16")
    wsi = (attr("UFS_IMAGE_GENERAL_HEADERS", general)
           + attr("UFS_IMAGE_BLOCK_HEADER_TEMPLATES", template)
           + attr("UFS_IMAGE_BLOCK_HEADER_TABLE", "QUJDRA=="))
    images = scanned("WSI", wsi) + "".join(scanned(k, attr("PIM_DP_IMAGE_DATA", "YWJj"))
                                          for k in ("MACROIMAGE", "LABELIMAGE"))
    xml = ('<DataObject ObjectType="DPUfsImport">'
           + attr("PIM_DP_UFS_INTERFACE_VERSION", "5.0")
           + attr("DICOM_MANUFACTURER", "PHILIPS")
           + attr("PIM_DP_SCANNED_IMAGES", f"<Array>{images}</Array>") + "</DataObject>\r\n")
    path.write_bytes(xml.encode() + b"\x04" + bytes(2048))
    return path
