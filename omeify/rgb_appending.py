"""Package registered RGB samples beside scalar channels on the same working grid."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .io.base import Image, MultichannelImage
from .io.formats import PLANAR_INPUT_FORMATS, InputSelection, PlanarSelection
from .io.image_metadata import ImageLevel, ImageMetadata, integer
from .io.image_views import BorrowedSource
from .io.output import OutputFormat, image_writer
from .io.resolution import resolve_input_format
from .io.source_reader import open_image
from .io.spec import ImageType
from .progress import with_progress
from .reports import complete_report
from .rgb_encoding import RGBStorage, encode_rgb, validate_rgb_storage
from .workflow import validate_image_paths

LOGGER = logging.getLogger(__name__)
_COLORS = ("RED", "GREEN", "BLUE")


class _AppendRGBSource(BorrowedSource):
    """Present a CYX level zero, decoding only the requested regions and channels."""

    def __init__(
        self, panel: Image, rgb: Image, *, names: tuple[str, str, str], encoding: RGBStorage,
    ) -> None:
        if panel.image_type != "multichannel":
            raise ValueError("append-rgb requires a scalar multichannel panel (YX or CYX)")
        if rgb.image_type != "rgb" or rgb.dtype != np.dtype("uint8"):
            raise TypeError("append-rgb requires a uint8 RGB image (YXS) as the second input")
        validate_rgb_storage(panel.dtype, encoding)
        panel.require_aligned(rgb)
        if (panel.origin_yx is not None and rgb.origin_yx is not None
                and not np.allclose(panel.origin_yx, rgb.origin_yx, rtol=0, atol=1e-9)):
            raise ValueError("Image origins differ. Register the RGB image to the panel first.")
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("RGB channel names must be nonempty strings")
        names = tuple(name.strip() for name in names)
        if len(set(names)) != 3:
            raise ValueError("Appended RGB channel names must be distinct")
        conflicts = set(names).intersection(panel.channel_names)
        if conflicts:
            raise ValueError(
                f"Channel names already present in panel: {sorted(conflicts)}. "
                "Choose different red, green and blue names."
            )

        shape = (panel.channel_count + 3, *panel.spatial_shape)
        metadata = ImageMetadata(
            axes="CYX", shape=shape, dtype=panel.dtype, pixel_size=panel.pixel_size,
            channel_names=(*panel.channel_names, *names),
            levels=(ImageLevel(0, "CYX", shape, panel.pixel_size, origin_yx=panel.origin_yx),),
            channel_source_ids=(
                panel._metadata.channel_source_ids + rgb._metadata.channel_source_ids * 3
            ),
            channel_metadata=panel._metadata.channel_metadata + rgb._metadata.channel_metadata * 3,
            unrepresented_geometry=(
                panel._metadata.unrepresented_geometry or rgb._metadata.unrepresented_geometry
            ),
        )
        super().__init__(metadata, (panel, rgb))
        self._panel, self._rgb = panel, rgb
        self._encoding = encoding

    def _read_region(
        self, y0: int, y1: int, x0: int, x1: int, *, level: int, channels: tuple[int, ...],
    ) -> np.ndarray:
        count = self._panel.channel_count
        indices = tuple(c for c in channels if c < count)
        if indices:
            if self._panel.axes == "YX":
                planes = self._panel.read_region(y0, y1, x0, x1)[None]
            else:
                planes = self._panel.read_region(y0, y1, x0, x1, channels=indices)
            if len(planes) == len(channels):
                return planes

        result = np.empty((len(channels), y1 - y0, x1 - x0), dtype=self._panel.dtype)
        if indices:
            # A single YX plane broadcasts to repeated selections of channel zero.
            result[[i for i, c in enumerate(channels) if c < count]] = planes
        if len(indices) < len(channels):
            colors = self._rgb.read_region(y0, y1, x0, x1)
            for i, c in enumerate(channels):
                if c >= count:
                    result[i] = encode_rgb(
                        colors[..., c - count], dtype=result.dtype, encoding=self._encoding,
                    )
        return result


@with_progress
def append_rgb(
    input_path: str | Path, rgb_path: str | Path, output_path: str | Path, *,
    input_format: PlanarSelection = "auto", output_format: OutputFormat = "ome_tiff",
    series: int = 0, group: str = "", z: int | None = None, t: int | None = None,
    intrinsic_only: bool = False, storage_options: dict | None = None,
    require_image_type: ImageType | None = None,
    image_type: str | None = None, channel_name_field: str | None = None,
    rgb_input_format: InputSelection = "auto", rgb_series: int = 0,
    rgb_group: str = "", rgb_z: int | None = None, rgb_t: int | None = None,
    rgb_storage_options: dict | None = None,
    red: str = "RED", green: str = "GREEN", blue: str = "BLUE",
    encoding: RGBStorage = "native", compression: str | None = None,
    tile_size: int | None = None, pyramid_levels: int | None = None,
    max_workers: int | None = None, cache_directory: str | Path | None = None,
    overwrite: bool = False,
    verbose: bool = False,
) -> dict:
    """Append registered uint8 RGB as three scalar channels in a new CYX image.

    Set verbose=True to show progress in the notebook or terminal.

    The first input defines dtype, channel order and calibration. Both inputs
    must already share a calibrated grid. No registration, resizing, intensity
    normalization or ICC conversion is performed. Native stores 0..255 even on
    float panels. Use uint16 for x257 or unit for /255 on floating panels.
    Pass the same encoding to extract_rgb to reverse the mapping explicitly.
    """
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a boolean")
    if not isinstance(group, str) or not isinstance(rgb_group, str):
        raise TypeError("group and rgb_group must be strings")
    if not isinstance(intrinsic_only, bool):
        raise TypeError("intrinsic_only must be a boolean")
    panel_format = resolve_input_format(input_path, input_format=input_format)
    if panel_format not in PLANAR_INPUT_FORMATS:
        raise ValueError("append-rgb supports only planar source types for the panel")
    color_format = resolve_input_format(rgb_path, input_format=rgb_input_format)
    source_file, output_file = validate_image_paths(
        input_path, output_path, overwrite=overwrite, input_format=panel_format,
        output_format=output_format,
    )
    color_file, _ = validate_image_paths(
        rgb_path, output_path, overwrite=overwrite, input_format=color_format,
        output_format=output_format,
    )
    series, rgb_series = integer(series, "series"), integer(rgb_series, "rgb_series")
    z = None if z is None else integer(z, "z")
    t = None if t is None else integer(t, "t")
    rgb_z = None if rgb_z is None else integer(rgb_z, "rgb_z")
    rgb_t = None if rgb_t is None else integer(rgb_t, "rgb_t")
    with (
        open_image(
            source_file, input_format=panel_format, series=series, group=group, z=z, t=t,
            intrinsic_only=intrinsic_only, storage_options=storage_options, image_type=image_type,
            require_image_type=require_image_type, channel_name_field=channel_name_field,
        ) as panel,
        open_image(
            color_file, input_format=color_format, series=rgb_series, group=rgb_group,
            z=rgb_z, t=rgb_t, storage_options=rgb_storage_options, require_image_type="rgb",
        ) as rgb,
        MultichannelImage(_AppendRGBSource(
            panel, rgb, names=(red, green, blue), encoding=encoding,
        )) as combined,
    ):
        names = combined.channel_names[-3:]
        LOGGER.info("Append %r as %s values on %s panel", names, encoding, panel.dtype)
        result = image_writer(
            output_file, output_format=output_format, compression=compression, tile_size=tile_size,
            pyramid_levels=pyramid_levels, downsample="mean", max_workers=max_workers,
            overwrite=overwrite, cache_directory=cache_directory,
        ).write(combined)
        return complete_report({
            "input_path": str(source_file), "rgb_path": str(color_file),
            "output_path": str(output_file), "output_format": output_format,
            "input_format": panel_format, "image_type": panel.image_type,
            "source_series": series, "source_group": group, "source_z": z, "source_t": t,
            "intrinsic_only": intrinsic_only, "source_size_yx": list(panel.spatial_shape),
            "source_dtype": panel.dtype.name, "source_channel_count": panel.channel_count,
            "rgb_input_format": color_format, "rgb_image_type": rgb.image_type,
            "rgb_series": rgb_series, "rgb_group": rgb_group, "rgb_z": rgb_z, "rgb_t": rgb_t,
            "rgb_dtype": rgb.dtype.name, "rgb_has_icc_profile": rgb.icc_profile is not None,
            "encoding": encoding,
            "channels": [
                {"color": color, "output_name": names[i], "output_index": panel.channel_count + i}
                for i, color in enumerate(_COLORS)
            ],
            "writer_report": result,
        }, "rgb_append_report.schema.json")
