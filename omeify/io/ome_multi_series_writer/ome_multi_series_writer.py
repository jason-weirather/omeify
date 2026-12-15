from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

from omeify.io._writer import (
    JPEGSubsampling,
    PreparedImage,
    WriterEngine,
    WriterSettings,
    prepare_image,
    validate_ome_xml,
)
from omeify.io._writer.configuration import (
    DEFAULT_JPEG_QUALITY,
    DEFAULT_JPEG_SUBSAMPLING,
    OUTPUT_BYTEORDER,
)
from omeify.io.image_planes import protect_source_paths
from omeify.io.base import Image
from omeify.io.rgb_color import canonical_rgb, color_management_report, check_canonical_icc
from omeify.provenance import canonical_provenance
from omeify.reports import complete_report
from omeify.utils.generate_ome_xml import (
    OMEIFY_PROVENANCE_NAMESPACE,
    generate_multi_series_ome_xml,
)

from .image_series import OMEImageSeries
from .verification import verify_output


class OMEMultiSeriesWriter:
    """Write named heterogeneous OME Images into one atomic OME-TIFF file.

    This public writer deliberately exposes a different input contract from
    :class:`~omeify.OMETiffWriter`: every OME Image may have its own dtype,
    image type, channel vocabulary, compression, and downsampling policy.
    Both writers delegate source validation, pyramid streaming, TIFF encoding,
    verification primitives, and atomic installation to the same internal
    writer engine.

    With no compression or tile-size override, each series independently uses
    JPEG quality 90 / 4:2:2 and 512-pixel tiles for RGB, or lossless LZW and
    1024-pixel tiles otherwise. Series compression overrides writer compression;
    explicit writer settings override automatic defaults.
    """

    def __init__(
        self,
        output_path: str | Path,
        *,
        compression: str | None = None,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
        jpeg_subsampling: JPEGSubsampling = DEFAULT_JPEG_SUBSAMPLING,
        tile_size: int | None = None,
        pyramid_levels: int | None = None,
        max_workers: int | None = None,
        display_uuid: bool = True,
        software: str | None = None,
        float32_mantissa_bits: int | None = None,
        overwrite: bool = True,
        cache_directory: str | Path | None = None,
    ) -> None:
        settings = WriterSettings.from_values(
            output_path,
            compression=compression,
            jpeg_quality=jpeg_quality,
            jpeg_subsampling=jpeg_subsampling,
            tile_size=tile_size,
            pyramid_levels=pyramid_levels,
            max_workers=max_workers,
            display_uuid=display_uuid,
            software=software,
            float32_mantissa_bits=float32_mantissa_bits,
            overwrite=overwrite,
            cache_directory=cache_directory,
        )
        self._settings = settings

    @property
    def path(self) -> Path:
        return self._settings.output_path

    def __repr__(self) -> str:
        return f"{type(self).__name__}(path={str(self.path)!r})"

    def write(
        self,
        series: Sequence[OMEImageSeries],
        *,
        provenance: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        """Write all series and return one structured construction report."""

        images = self._normalize_series(series)
        with ExitStack() as stack:
            normalized = tuple(OMEImageSeries(
                item.name, stack.enter_context(canonical_rgb(item.image)),
                level=item.level, compression=item.compression,
                downsample=item.downsample, significant_bits=item.significant_bits,
            ) for item in images)
            return self._write_normalized(normalized, provenance=provenance)

    def _write_normalized(
        self, series: Sequence[OMEImageSeries], *,
        provenance: Mapping[str, object] | None,
    ) -> dict[str, object]:
        images = self._normalize_series(series)
        for image in images:
            protect_source_paths(image._source, self._settings.output_path)
        provenance_json, normalized_provenance = canonical_provenance(provenance)
        prepared = []
        for image in images:
            spec = image._source.output_spec()
            if spec.is_rgb:
                check_canonical_icc(spec.icc_profile)
            if image.significant_bits is not None:
                # Already-quantized input may declare fewer meaningful bits.
                # A concat operation must not repeat a lossy precision transform.
                spec = replace(spec, significant_bits_override=image.significant_bits)
            prepared.append(prepare_image(
                image._source, spec, name=image.name, downsample=image.downsample,
                compression_name=(
                    self._settings.compression_name
                    if image.compression is None else image.compression
                ),
                settings=self._settings, lossy_policy="non-label",
            ))
        prepared = tuple(prepared)
        xml_info = generate_multi_series_ome_xml(
            tuple(
                (_required_name(item), item.spec, item.level_shapes)
                for item in prepared
            ),
            provenance_json=provenance_json,
            display_uuid=self._settings.display_uuid,
            output_byteorder=OUTPUT_BYTEORDER,
        )
        omexml = str(xml_info["xml_string"])
        metadata = validate_ome_xml(omexml, context="multi-series")
        result = WriterEngine(self._settings).write(
            prepared,
            omexml,
            verify=lambda path: verify_output(
                prepared,
                path,
                provenance_json=provenance_json,
                software=self._settings.software,
            ),
        )

        report = {
            "ome": {
                "xml_string": omexml,
                "schema_location": metadata.validator.schema_location,
                "xml_is_valid": metadata.xml_is_valid,
                "uuid": xml_info["uuid"],
            },
            "miti_header": metadata.miti_header.as_dict(),
            "output_file": {
                "path": str(self._settings.output_path),
                "size_bytes": result.output_size,
                "type_description": "Multi-series pyramidal OME-TIFF",
                "series_count": len(prepared),
                "top_level_ifd_count": sum(
                    item.spec.plane_count for item in prepared
                ),
                "byte_order": result.verification["output_byte_order"],
                "lossless_compression": all(
                    item.compression.lossless for item in prepared
                ),
            },
            "series": [
                _series_report(index, item, images[index].image)
                for index, item in enumerate(prepared)
            ],
            "provenance": (
                None
                if normalized_provenance is None
                else {
                    "namespace": OMEIFY_PROVENANCE_NAMESPACE,
                    "value": normalized_provenance,
                }
            ),
            "verification": result.verification,
            "options": {
                "metadata_minimization": True,
                "compression": self._settings.compression_name,
                "jpeg_quality": self._settings.jpeg_quality,
                "jpeg_subsampling": self._settings.jpeg_subsampling,
                "tile_size": self._settings.tile_size,
                "pyramid_levels": self._settings.pyramid_levels,
                "display_uuid": self._settings.display_uuid,
                "software": self._settings.software,
                "float32_mantissa_bits": self._settings.float32_mantissa_bits,
                "max_workers": self._settings.max_workers,
            },
        }
        return complete_report(report, "multi_series_report.schema.json")

    @staticmethod
    def _normalize_series(
        series: Sequence[OMEImageSeries],
    ) -> tuple[OMEImageSeries, ...]:
        if isinstance(series, (str, bytes)) or not isinstance(series, Sequence):
            raise TypeError("series must be a sequence of OMEImageSeries values")
        values = tuple(series)
        if not values:
            raise ValueError("multi-series output requires at least one OMEImageSeries")
        if not all(isinstance(item, OMEImageSeries) for item in values):
            raise TypeError("series must contain only OMEImageSeries values")
        names = tuple(item.name for item in values)
        if len(names) != len(set(names)):
            raise ValueError("OME series names must be unique")
        return values


def _required_name(prepared: PreparedImage) -> str:
    if prepared.name is None:
        raise RuntimeError("multi-series prepared images require a name")
    return prepared.name


def _series_report(
    index: int,
    prepared: PreparedImage,
    source_image: Image,
) -> dict[str, object]:
    spec = prepared.spec
    if prepared.name is None:
        raise RuntimeError("multi-series prepared images require a name")
    return {
        "index": index,
        "name": prepared.name,
        "image_type": spec.image_type,
        "dtype": spec.dtype.name,
        "shape": list(spec.output_shape),
        "axes": spec.output_axes,
        "channel_names": list(spec.channel_names),
        "size_c": spec.size_c,
        "logical_channel_count": spec.logical_channel_count,
        "samples_per_pixel": spec.samples_per_pixel,
        "pixel_size": list(spec.pixel_size.to_tuple()),
        "significant_bits": spec.significant_bits,
        "float32_mantissa_bits": prepared.float32_mantissa_bits,
        "float_precision_bits": (
            None
            if prepared.float32_mantissa_bits is None
            else prepared.float32_mantissa_bits + 1
        ),
        "compression": prepared.compression.name,
        "tile_size": prepared.tile_size,
        "downsample_method": prepared.downsample,
        "level_shapes": [list(shape) for shape in prepared.level_shapes],
        "subresolution_count": len(prepared.level_shapes) - 1,
        "color_management": color_management_report(source_image),
    }
