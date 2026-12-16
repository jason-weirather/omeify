"""A tiny, sparse iSyntax 5.0 file with a real seek table and wavelet blocks."""

from base64 import b64encode
from struct import pack
from xml.etree import ElementTree as ET


def _attribute(parent, tag, name, value, kind="IString"):
    node = ET.SubElement(parent, "Attribute", Name=name, Group="0x301D",
                         Element=f"0x{tag:04X}", PMSVR=kind)
    node.text = value
    return node


def _array(parent, tag, name):
    return ET.SubElement(_attribute(parent, tag, name, None, "IDataObjectArray"), "Array")


def _object(parent, name):
    return ET.SubElement(parent, "DataObject", ObjectType=name)


def _ranges(parent, *values):
    ranges = _array(parent, 0x200A, "UFS_IMAGE_DIMENSION_RANGES")
    for value in values:
        item = _object(ranges, "UFSImageDimensionRange")
        _attribute(item, 0x200B, "UFS_IMAGE_DIMENSION_RANGE", value, "IUInt32Array")


def write_native_isyntax(path):
    """Write one stored (black) and one absent (white) top-level tile."""
    root = ET.Element("DataObject", ObjectType="DPUfsImport")
    _attribute(root, 0x1001, "PIM_DP_UFS_INTERFACE_VERSION", "5.0")
    wsi = _object(_array(root, 0x1003, "PIM_DP_SCANNED_IMAGES"), "DPScannedImage")
    _attribute(wsi, 0x1004, "PIM_DP_IMAGE_TYPE", "WSI")

    # One chunk per stored parent. Each component has a parent, four child
    # detail blocks, then the low-pass parent. Coordinates include the scanner
    # offset (10, 20) and the wavelet origin for each band.
    headers = bytearray()
    slots = {}
    for color in range(3):
        for slot, x, y, level, detail in [
            (8, 4, 4, 1, 1),
            (0, 1, 1, 0, 1), (1, 257, 1, 0, 1),
            (4, 1, 257, 0, 1), (5, 257, 257, 0, 1),
            (10, 6, 6, 1, 0),
        ]:
            slots[color * 12 + slot] = len(slots)
            headers += pack("<HHI", 0xFFFE, 0xE000, 40)
            headers += pack("<HHI5I", 0x301D, 0x200E, 20, 10 + x, 20 + y, color, level, detail)
            headers += pack("<HHII", 0x301D, 0x2012, 4, level if detail else 2)
    table = b64encode(pack("<I", len(headers)) + headers).decode("ascii")
    _attribute(wsi, 0x2014, "UFS_IMAGE_BLOCK_HEADER_TABLE", table)

    general = _object(_array(wsi, 0x2000, "UFS_IMAGE_GENERAL_HEADERS"), "UFSImageGeneralHeader")
    _attribute(general, 0x2001, "UFS_IMAGE_NUMBER_OF_BLOCKS", "36", "IUInt32")
    dimensions = _array(general, 0x2003, "UFS_IMAGE_DIMENSIONS")
    for name in ("x", "y", "component", "scale", "waveletcoef"):
        dim = _object(dimensions, "UFSImageDimension")
        _attribute(dim, 0x2004, "UFS_IMAGE_DIMENSION_NAME", name)
        if name in ("x", "y"):
            _attribute(dim, 0x2005, "UFS_IMAGE_DIMENSION_TYPE", "spatial")
            _attribute(dim, 0x2006, "UFS_IMAGE_DIMENSION_UNIT", "MicroMeter")
            mpp = "0.25" if name == "x" else "0.5"
            _attribute(dim, 0x2007, "UFS_IMAGE_DIMENSION_SCALE_FACTOR", mpp, "IDouble")
    # 1000 x 500 including 9 pixels of wavelet padding on all sides.
    _ranges(general, "10 1 1009", "20 1 519", "0 1 2", "0 1 1", "0 1 3")

    templates = _array(wsi, 0x2009, "UFS_IMAGE_BLOCK_HEADER_TEMPLATES")
    for wh, scale, band in [("0 2 254", "0 1 0", "1 1 3"),
                            ("0 4 508", "1 1 1", "1 1 3"),
                            ("0 4 508", "1 1 1", "0 1 0")]:
        item = _object(templates, "UFSImageBlockHeaderTemplate")
        _ranges(item, wh, wh, "0 1 0", scale, band)
        _attribute(item, 0x200F, "UFS_IMAGE_BLOCK_COMPRESSION_METHOD", "16")

    # 8 fine + 2 coarse detail slots and 2 low-pass slots per component.
    # Missing entries have zero length. Stored blocks use zero coefficients.
    # libisyntax uses whitespace before <Array> to detect its parent attribute.
    ET.indent(root)
    data = bytearray(ET.tostring(root, encoding="utf-8", xml_declaration=True))
    data += b"\r\n\x04" + pack("<HHI", 0x301D, 0x2015, 40 * 36)
    start = len(data) + 40 * 36
    for i in range(36):
        offset, size = (start + slots[i] * 8, 8) if i in slots else (0, 0)
        data += pack("<HHI", 0xFFFE, 0xE000, 32)
        data += pack("<HHIQ", 0x301D, 0x2010, 8, offset)
        data += pack("<HHIQ", 0x301D, 0x2011, 8, size)
    path.write_bytes(data + bytes(len(slots) * 8))
    return path
