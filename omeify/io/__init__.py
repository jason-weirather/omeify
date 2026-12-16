from __future__ import annotations

from typing import Any

from .base import Image, LabelImage, MultichannelImage, RGBImage
from .channel import Channel
from .image_metadata import ImageLevel, ImageMetadata
from .image_source import ImageSource
from .pixel_size import PixelSize
from .plain_tiff import PlainTiffReader
from .pyramid import PyramidWarning
from .read_cache import DEFAULT_CACHE_BYTES
from .spatial import SpatialTransform
from .tiff_rgb_reader import TiffRGBReader
from .vendor_tiff_readers import (
    AkoyaFusionQPTiffReader,
    AkoyaHEQPTiffReader,
    AkoyaMIFQPTiffReader,
    AperioSVSReader,
    IndicaMIFTiffReader,
    LeicaSCNHEReader,
    NDPIReader,
    NDPISReader,
    QPTiffReader,
)

__all__ = [
    "DEFAULT_CACHE_BYTES",
    "CZIReader",
    "IsyntaxReader",
    "OMEZarrReader",
    "OMEZarrLabelReader",
    "OMEZarrWriter",
    "OMEZarrCollectionWriter",
    "TemporaryOMEZarrWriter",

    "AkoyaFusionQPTiffReader",
    "AkoyaHEQPTiffReader",
    "AkoyaMIFQPTiffReader",
    "AperioSVSReader",
    "Channel",
    "Image",
    "ImageLevel",
    "ImageMetadata",
    "ImageSource",
    "IndicaMIFTiffReader",
    "LeicaSCNHEReader",
    "NDPIReader",
    "NDPISReader",
    "QPTiffReader",
    "LabelImage",
    "MultichannelImage",
    "OMEImageSeries",
    "OMEMultiSeriesWriter",
    "OMETiffLabelReader",
    "OMETiffReader",
    "OMETiffWriter",
    "PixelSize",
    "PyramidWarning",
    "RGBImage",
    "SpatialTransform",
    "TemporaryOMETiffWriter",
    "PlainTiffReader",
    "TiffRGBReader",
]


def __getattr__(name: str) -> Any:
    if name == "IsyntaxReader":
        from .isyntax import IsyntaxReader
        return IsyntaxReader
    if name == "CZIReader":
        from .czi import CZIReader
        return CZIReader
    if name in {"OMEZarrReader", "OMEZarrLabelReader", "OMEZarrWriter", "OMEZarrCollectionWriter", "TemporaryOMEZarrWriter"}:
        from . import ome_zarr
        return getattr(ome_zarr, name)
    if name in {"OMETiffReader", "OMETiffLabelReader"}:
        from .ome_tiff_reader import OMETiffLabelReader, OMETiffReader

        return {"OMETiffReader": OMETiffReader, "OMETiffLabelReader": OMETiffLabelReader}[name]
    if name in {"OMETiffWriter", "TemporaryOMETiffWriter"}:
        from .ome_tiff_writer import (
            OMETiffWriter,
            TemporaryOMETiffWriter,
        )

        return {
            "OMETiffWriter": OMETiffWriter,
            "TemporaryOMETiffWriter": TemporaryOMETiffWriter,
        }[name]
    if name in {"OMEImageSeries", "OMEMultiSeriesWriter"}:
        from .ome_multi_series_writer import (
            OMEImageSeries,
            OMEMultiSeriesWriter,
        )

        return {
            "OMEImageSeries": OMEImageSeries,
            "OMEMultiSeriesWriter": OMEMultiSeriesWriter,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

from .dataset import ImageDataset, PlaneSelection, open_dataset
from .dataset_metadata import AxisInfo, DatasetLevel
from .prefetch import PlaneRequest, PrefetchPolicy

__all__ += ["ImageDataset", "PlaneSelection", "open_dataset", "AxisInfo", "DatasetLevel", "PlaneRequest", "PrefetchPolicy"]
