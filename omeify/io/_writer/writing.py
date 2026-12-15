"""One private BigTIFF, with spatially interleaved payloads and standard tile indexes."""
from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from contextlib import closing
from itertools import repeat
from pathlib import Path

import numpy as np
import tifffile

from omeify.progress import ProgressLogger

from .configuration import OUTPUT_BYTEORDER, OUTPUT_COMPRESSION_CODES, WriterSettings
from .model import PreparedImage
from .pyramid import resolution, tile_count
from .streaming import groups, ordered_map, pyramid_tiles

LOGGER = logging.getLogger(__name__)


def _counts(item):
    return tuple(tile_count(shape, axes=item.spec.output_axes, plane_count=1,
                            tile_size=item.tile_size) for shape in item.level_shapes)


def _reserve_directories(path, prepared, omexml, settings):
    """Let tifffile lay out all standard tags, IFD chains and SubIFDs.

    Empty encoded tiles reserve only index entries. For single-tile uncompressed
    images tifffile requires contiguous bytes, so reserve using Deflate and set
    the actual compression tag when installing the uncompressed tile indexes.
    """
    with tifffile.TiffWriter(path, bigtiff=True, byteorder=OUTPUT_BYTEORDER, ome=False) as writer:
        for series, item in enumerate(prepared):
            levels = zip(item.level_shapes, _counts(item), strict=True)
            for level, (shape, count) in enumerate(levels):
                first = series == 0 and level == 0
                options = common_write_options(item, tile_size=item.tile_size,
                                               max_workers=settings.max_workers)
                if options["compression"] is None:
                    options["compression"] = "deflate"
                writer.write(
                    repeat(b"", count * item.spec.plane_count), shape=shape,
                    description=omexml.encode("utf-8") if first else None,
                    software=settings.software if first else False,
                    subifds=None if level else len(item.level_shapes) - 1,
                    subfiletype=1 if level else 0,
                    resolution=resolution(item.spec.pixel_size, 2**level),
                    resolutionunit="CENTIMETER", **options,
                )


def _encoder(item):
    """Use the same tifffile codec registry and settings as the directory tags."""
    policy = item.compression
    code = OUTPUT_COMPRESSION_CODES[policy.name]
    compressor = tifffile.TIFF.COMPRESSORS[code] if code != 1 else None
    predictor = tifffile.TIFF.PREDICTORS[2] if policy.predictor else None
    kwargs = dict(policy.compression_args or {})
    if policy.subsampling:
        kwargs.update(colorspace="RGB", subsampling=policy.subsampling)
    tile = item.tile_size
    dtype = item.spec.dtype.newbyteorder(OUTPUT_BYTEORDER)

    def encode(request):
        level, index, c, pixels = request
        if pixels.shape[:2] != (tile, tile):
            padded = np.zeros((tile, tile, *pixels.shape[2:]), dtype=dtype)
            padded[:pixels.shape[0], :pixels.shape[1]] = pixels
            pixels = padded
        else:
            pixels = np.ascontiguousarray(pixels, dtype=dtype)
        if predictor:
            pixels = predictor(pixels, axis=-2 if item.spec.is_rgb else -1)
        payload = pixels.tobytes() if compressor is None else compressor(pixels, **kwargs)
        return level, index, c, payload

    return encode


def _pages(page):
    yield page
    if page.pages is not None:
        for child in page.pages:
            yield child.aspage()


def _install_indexes(page, tables, channel, uncompressed, digest):
    for sub, table in zip(_pages(page), tables, strict=True):
        offsets, counts = table[channel]
        if not offsets.all() or not counts.all():
            raise ValueError("Missing TIFF tile")
        if uncompressed:
            sub.tags["Compression"].overwrite(1)
        # TiffTag handles both inline short arrays and external BigTIFF tables.
        sub.tags["TileOffsets"].overwrite(offsets.tolist())
        sub.tags["TileByteCounts"].overwrite(counts.tolist())
        digest.update(offsets)
        digest.update(counts)


def _check_indexes(path, expected):
    """Reopen before publication and check *all* positions and byte counts."""
    actual = hashlib.sha256()
    with tifffile.TiffFile(path) as tiff:
        for page in tiff.pages:
            for sub in _pages(page):
                actual.update(np.asarray(sub.dataoffsets, dtype=np.uint64))
                actual.update(np.asarray(sub.databytecounts, dtype=np.uint64))
    if actual.digest() != expected:
        raise ValueError("TIFF tile index verification failed")


def write_output(
    prepared: Sequence[PreparedImage],
    omexml: str,
    output_path: Path,
    *,
    settings: WriterSettings,
) -> None:
    """Stream native and reduced tiles into the same unpublished output."""
    _reserve_directories(output_path, prepared, omexml, settings)
    digest = hashlib.sha256()
    start = 0
    with (tifffile.TiffFile(output_path, mode="r+b") as directories,
          output_path.open("ab") as out):
        for item in prepared:
            counts = _counts(item)
            encode = _encoder(item)
            workers = getattr(item.source, "writer_read_workers", 1)
            if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
                raise ValueError("writer_read_workers must be a positive integer")
            workers = min(settings.max_workers, workers)
            progress = ProgressLogger(
                LOGGER, f"Streaming {item.display_name} and pyramid",
                sum(counts) * item.spec.plane_count, unit="tiles",
            )
            completed = 0
            for planes in groups(item, workers):
                tables = [np.zeros((len(planes), 2, n), dtype=np.uint64) for n in counts]
                with (closing(pyramid_tiles(item, planes, workers)) as tiles,
                      closing(ordered_map(encode, tiles, settings.max_workers)) as encoded):
                    for level, pos, c, payload in encoded:
                        tables[level][c, :, pos] = out.tell(), len(payload)
                        if out.write(payload) != len(payload):
                            raise OSError("Short TIFF tile write")
                        completed += 1
                        progress.update(completed)
                out.flush()
                for c, plane in enumerate(planes):
                    _install_indexes(directories.pages[start + plane], tables, c,
                                     item.compression.name == "Uncompressed", digest)
                del tables
            start += item.spec.plane_count
            progress.finish()
    _check_indexes(output_path, digest.digest())


def common_write_options(
    prepared: PreparedImage,
    *,
    tile_size: int,
    max_workers: int,
) -> dict[str, object]:
    """Return final tifffile options shared by base and pyramid levels."""

    spec = prepared.spec
    compression = prepared.compression
    options: dict[str, object] = {
        "dtype": spec.dtype,
        "photometric": spec.photometric,
        "tile": (tile_size, tile_size),
        "compression": compression.tifffile_value,
        # tifffile may add encoder-specific keys to this dictionary. Keep the
        # prepared policy immutable across base levels, SubIFDs, and series.
        "compressionargs": (
            None if compression.compression_args is None
            else dict(compression.compression_args)
        ),
        "predictor": compression.predictor,
        "metadata": None,
        "maxworkers": max_workers,
    }
    if spec.is_rgb:
        options["planarconfig"] = "contig"
        if compression.subsampling is not None:
            options["subsampling"] = compression.subsampling
        if spec.icc_profile is not None:
            options["iccprofile"] = spec.icc_profile
    return options
