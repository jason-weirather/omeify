"""Explicit file origins; all readers share Image's lifecycle and regional access."""
from __future__ import annotations

from pathlib import Path

from ._tiff_sources.vendor import VendorSource
from .akoya_qptiff import ChannelNameField
from .base import MultichannelImage, RGBImage
from .file_image import FileImage
from .pixel_size import PixelSize
from .read_cache import DEFAULT_CACHE_BYTES


class QPTiffReader(FileImage, MultichannelImage):
    """Read one QPI series as validated RGB samples or separate scalar pages."""

    input_format_description = "Akoya QPTIFF"

    def __init__(
        self, path: str | Path, *, series: int = 0,
        channel_name_field: ChannelNameField | None = None,
        pixel_size: PixelSize | None = None, cache_bytes: int = DEFAULT_CACHE_BYTES,
    ) -> None:
        super().__init__(VendorSource(
            path, profile="qptiff", description=self.input_format_description,
            series=series, pixel_size=pixel_size, channel_name_field=channel_name_field,
            cache_bytes=cache_bytes,
        ))


class AkoyaMIFQPTiffReader(FileImage, MultichannelImage):
    input_format_description = "Akoya mIF QPTIFF"

    def __init__(
        self,
        path: str | Path,
        *,
        series: int = 0,
        pixel_size: PixelSize | None = None,
        cache_bytes: int = DEFAULT_CACHE_BYTES,
    ) -> None:
        super().__init__(VendorSource(
            path, profile="akoya_mif_qptiff", description=self.input_format_description,
            series=series, pixel_size=pixel_size, cache_bytes=cache_bytes,
        ))


class AkoyaFusionQPTiffReader(FileImage, MultichannelImage):
    input_format_description = "Akoya Fusion multiplex QPTIFF"

    def __init__(
        self, path: str | Path, *, series: int = 0,
        channel_name_field: ChannelNameField = "auto", pixel_size: PixelSize | None = None,
        cache_bytes: int = DEFAULT_CACHE_BYTES,
    ) -> None:
        super().__init__(VendorSource(
            path, profile="akoya_fusion_qptiff", description=self.input_format_description,
            series=series, pixel_size=pixel_size, channel_name_field=channel_name_field,
            cache_bytes=cache_bytes,
        ))


class IndicaMIFTiffReader(FileImage, MultichannelImage):
    input_format_description = "Indica Labs/HALO mIF TIFF"

    def __init__(
        self,
        path: str | Path,
        *,
        series: int = 0,
        pixel_size: PixelSize | None = None,
        cache_bytes: int = DEFAULT_CACHE_BYTES,
    ) -> None:
        super().__init__(VendorSource(
            path, profile="indica", description=self.input_format_description,
            series=series, pixel_size=pixel_size, cache_bytes=cache_bytes,
        ))


class AkoyaHEQPTiffReader(FileImage, RGBImage):
    input_format_description = "Akoya H&E QPTIFF"

    def __init__(
        self,
        path: str | Path,
        *,
        series: int = 0,
        pixel_size: PixelSize | None = None,
        cache_bytes: int = DEFAULT_CACHE_BYTES,
    ) -> None:
        super().__init__(VendorSource(
            path, profile="akoya_he_qptiff", description=self.input_format_description,
            series=series, pixel_size=pixel_size, cache_bytes=cache_bytes,
        ))


class AperioSVSReader(FileImage, RGBImage):
    input_format_description = "Aperio SVS"

    def __init__(
        self,
        path: str | Path,
        *,
        series: int = 0,
        pixel_size: PixelSize | None = None,
        cache_bytes: int = DEFAULT_CACHE_BYTES,
    ) -> None:
        super().__init__(VendorSource(
            path, profile="svs", description=self.input_format_description,
            series=series, pixel_size=pixel_size, cache_bytes=cache_bytes,
        ))


class LeicaSCNHEReader(FileImage, RGBImage):
    """One Leica SCN brightfield image, selected by its XML <image> index."""

    input_format_description = "Leica SCN brightfield"

    def __init__(
        self, path: str | Path, *, series: int = 0, pixel_size: PixelSize | None = None,
        cache_bytes: int = DEFAULT_CACHE_BYTES,
    ) -> None:
        super().__init__(VendorSource(
            path, profile="scn", description=self.input_format_description,
            series=series, pixel_size=pixel_size, cache_bytes=cache_bytes,
        ))


class NDPIReader(FileImage, MultichannelImage):
    """One NanoZoomer slide or standalone fluorescence member, no sibling discovery."""

    input_format_description = "Hamamatsu NDPI"

    def __init__(self, path: str | Path, *, series: int = 0, pixel_size: PixelSize | None = None,
                 z: int | None = None, cache_bytes: int = DEFAULT_CACHE_BYTES) -> None:
        from ._tiff_sources.ndpi import NDPISource
        super().__init__(NDPISource(path, series=series, pixel_size=pixel_size,
                                   z=z, cache_bytes=cache_bytes))


class NDPISReader(FileImage, MultichannelImage):
    """A local NanoZoomer image set in explicit manifest order."""

    input_format_description = "Hamamatsu NDPIS"

    def __init__(self, path: str | Path, *, series: int = 0, pixel_size: PixelSize | None = None,
                 z: int | None = None, cache_bytes: int = DEFAULT_CACHE_BYTES) -> None:
        from ._tiff_sources.ndpi import NDPISource
        super().__init__(NDPISource(path, manifest=True, series=series, pixel_size=pixel_size,
                                   z=z, cache_bytes=cache_bytes))
