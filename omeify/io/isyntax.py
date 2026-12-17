"""Philips iSyntax WSI access through the public pyisyntax regional decoder."""
from __future__ import annotations

import json
import subprocess
import sys
import weakref
from contextlib import suppress
from pathlib import Path
from threading import RLock

import numpy as np

from ..isyntax_inspection import IsyntaxInspector
from .base import RGBImage
from .dataset import PlaneReaderMixin
from .dataset_metadata import DatasetLevel, image_dataset_levels, selected_index
from .file_image import FileImage
from .image_metadata import ImageLevel, ImageMetadata, integer
from .image_source import ImageSource
from .isyntax_header import IsyntaxHeader, read_header
from .read_cache import DEFAULT_CACHE_BYTES, ReadCache


class _Decoder:
    """Own a lazy session outside the caller's address space.

    pyisyntax 0.1.7 initializes thread-local native scratch once per process.
    Even serialized calls from different threads can crash. A persistent child
    keeps all calls on its main thread, also isolating native decoder aborts.
    Only JSON control lines and fixed-size, validated RGB payloads cross the pipe.
    """

    def __init__(self, path: Path, header: IsyntaxHeader, cache_bytes: int) -> None:
        image = header.images[0]
        tile = 2 * image.block_shape_yx[0]
        # The library counts coefficient tiles, independently of the RGB cache.
        slots = min(256, cache_bytes // (6 * tile * tile))
        worker = Path(__file__).with_name("_isyntax_worker.py")
        # -P keeps the sibling isyntax.py from shadowing the installed decoder.
        self.process = subprocess.Popen(
            [sys.executable, "-P", str(worker), str(path), str(slots), str(header.size_bytes)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        self._finalize = weakref.finalize(self, self._stop, self.process)
        try:
            expected = [
                [list(level.spatial_shape[::-1]) for level in header.levels],
                [1 << level.index for level in header.levels],
                [image.ranges[0][0], image.ranges[1][0]], [tile, tile],
            ]
            if self._response() != expected:
                raise ValueError("iSyntax decoder geometry disagrees with the XML header")
        except BaseException:
            self.close()
            raise

    def _response(self) -> object:
        line = self.process.stdout.readline(4096)
        if not line.endswith(b"\n"):
            if not line and self.process.wait(timeout=3) == 74:
                raise OSError("iSyntax file is truncated or unreadable")
            raise OSError("iSyntax decoder stopped unexpectedly or returned an invalid response")
        value = json.loads(line)
        if isinstance(value, str):
            raise OSError(value)
        return value

    def read(self, level: int, y: int, x: int, h: int, w: int) -> np.ndarray:
        self.process.stdin.write(json.dumps([level, y, x, h, w]).encode("ascii") + b"\n")
        self.process.stdin.flush()
        length = h * w * 3
        if self._response() != length:
            raise OSError("iSyntax decoder returned an unexpected RGB length")
        buf = self.process.stdout.read(length)
        if len(buf) != length:
            raise OSError("iSyntax decoder returned an incomplete RGB region")
        return np.frombuffer(buf, np.uint8).reshape(h, w, 3)

    def close(self) -> None:
        self._finalize()

    @staticmethod
    def _stop(process: subprocess.Popen) -> None:
        with suppress(BrokenPipeError):
            process.stdin.close()
        process.stdout.close()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


class IsyntaxSource(ImageSource):
    """One WSI. Label and macro objects are inventory, outside the series axis."""
    z = t = None

    _input_format = "isyntax"

    def __init__(self, path: str | Path, *, series: int = 0,
                 cache_bytes: int = DEFAULT_CACHE_BYTES) -> None:
        super().__init__()
        self.path = Path(path).absolute()
        self.series_index = integer(series, "series")
        self._cache = ReadCache(cache_bytes)
        self._read_lock = RLock()
        self._decoder: _Decoder | None = None

    @property
    def backing_paths(self) -> tuple[Path, ...]:
        return (self.path,)

    def _open(self) -> None:
        if self.series_index != 0:
            raise IndexError("iSyntax has one WSI series at index 0")
        self._filename = self.path.resolve()
        self.header = read_header(self._filename)
        if not self.header.levels:
            raise ValueError(" ".join(self.header.diagnostics))
        base = self.header.levels[0]
        self._metadata = ImageMetadata(
            "YXS", base.shape, np.dtype("uint8"), image_type="rgb",
            pixel_size=base.pixel_size, levels=self.header.levels,
            icc_profile=self.header.images[0].rgb_profile(),
        )

    @property
    def native_levels(self) -> tuple[ImageLevel, ...]:
        return self.metadata.levels

    @property
    def dataset_levels(self) -> tuple[DatasetLevel, ...]:
        return image_dataset_levels(self.metadata)

    def plane_metadata(self, *, z=None, t=None, level=0) -> ImageMetadata:
        self._ensure_open()
        selected_index(None, z, name="Z")
        selected_index(None, t, name="T")
        index = self.metadata.level(level).index
        return self.metadata if index == 0 else self.dataset_levels[index].plane_metadata

    def read_plane_region(self, y0, y1, x0, x1, *, z, t, level, channels, speculative=False):
        selected_index(None, z, name="Z")
        selected_index(None, t, name="T")
        return self.read_region(y0, y1, x0, x1, level=level, channels=channels)

    def _decode(self, level: int, y: int, x: int, height: int, width: int) -> np.ndarray:
        if self._decoder is None:
            self._decoder = _Decoder(self._filename, self.header, self._cache.max_bytes)
        try:
            return self._decoder.read(level, y, x, height, width)
        except BaseException:
            self._decoder.close()
            self._decoder = None
            raise

    def _read_region(self, y0, y1, x0, x1, *, level, channels):
        height, width = self.metadata.level(level).spatial_shape
        step = 2 * self.header.images[0].block_shape_yx[0]
        # Align cache windows with the padded codec grid. A tile-sized
        # request aligned to the visible origin can touch four codec tiles.
        pad = (3 * ((1 << len(self.native_levels)) - 1)) >> level
        first_y = (y0 + pad) // step * step - pad
        first_x = (x0 + pad) // step * step - pad
        out = np.empty((y1 - y0, x1 - x0, 3), np.uint8)
        with self._read_lock:
            self._ensure_open()
            for top in range(first_y, y1, step):
                y = max(top, 0)
                h = min(top + step, height) - y
                for left in range(first_x, x1, step):
                    x = max(left, 0)
                    w = min(left + step, width) - x
                    tile = self._cache.load(
                        (level, y, x),
                        lambda y=y, x=x, h=h, w=w: self._decode(level, y, x, h, w),
                    )
                    a, b = max(y, y0), min(y + h, y1)
                    c, d = max(x, x0), min(x + w, x1)
                    out[a-y0:b-y0, c-x0:d-x0] = tile[a-y:b-y, c-x:d-x]
        return out

    def cache_info(self) -> dict[str, int]:
        return self._cache.info()

    def clear_cache(self) -> None:
        with self._read_lock:
            self._cache.clear()
            if self._decoder is not None:
                self._decoder.close()
                self._decoder = None

    def _close(self) -> None:
        self.clear_cache()

    def series_name(self) -> str:
        return "WSI"

    def series_names(self) -> tuple[str, ...]:
        return (self.series_name(),)

    def inspect(self) -> IsyntaxInspector:
        self._ensure_open()
        return IsyntaxInspector.from_source(self)


class IsyntaxReader(PlaneReaderMixin, FileImage, RGBImage):
    """Read the Philips whole-slide RGB raster in level-local coordinates."""
    input_format_description = "Philips iSyntax"

    def __init__(self, path: str | Path, *, series: int = 0,
                 cache_bytes: int = DEFAULT_CACHE_BYTES) -> None:
        super().__init__(IsyntaxSource(path, series=series, cache_bytes=cache_bytes))

    @property
    def source_byte_order(self) -> str:
        self._ensure_open()
        return "not_applicable"
