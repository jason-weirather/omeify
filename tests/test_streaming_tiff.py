"""Streaming TIFF contracts verified with real files, codecs and independent means."""
from __future__ import annotations

import hashlib
from collections import Counter
from threading import Barrier, Lock, get_ident

import numpy as np
import pytest
import tifffile

from omeify import ImageMetadata, ImageSource, MultichannelImage, OMETiffWriter, PixelSize
from omeify.io._writer import streaming, writing

SIZE = PixelSize(0.4, 0.7, "µm")


def _means(values):
    """Small-fixture reference. Edge means exclude padding, ties round to even."""
    c, h, w = values.shape
    padded = np.full((c, h + h % 2, w + w % 2), np.nan)
    padded[:, :h, :w] = values
    means = np.nanmean(padded.reshape(c, (h+1)//2, 2, (w+1)//2, 2), axis=(2, 4))
    if values.dtype.kind in "iu":
        means = np.rint(means)
    return means.astype(values.dtype)


@pytest.mark.parametrize("compression", ["Uncompressed", "LZW", "Deflate", "ZSTD"])
@pytest.mark.parametrize("dtype", ["uint8", "int16", "uint32", "float32", "float64"])
@pytest.mark.parametrize("levels", [0, 1, 5])
def test_every_tile_including_truncated_roots_and_partial_edges(
    tmp_path, compression, dtype, levels,
):
    path = tmp_path / "stream.ome.tif"
    rng = np.random.default_rng(735)
    pixels = rng.integers(-120, 123, (3, 65, 97)).astype(dtype)
    with MultichannelImage.from_array(
        pixels, axes="CYX", channel_names=["A", "B", "C"], pixel_size=SIZE,
    ) as image:
        OMETiffWriter(path, tile_size=16, pyramid_levels=levels, compression=compression,
                      max_workers=3).write(image)
        assert image.is_open
    with tifffile.TiffFile(path) as tiff:
        assert len(tiff.series[0].levels) == levels + 1
        expected = pixels
        spans = []
        for level in tiff.series[0].levels:
            np.testing.assert_array_equal(level.asarray(), expected)
            expected = _means(expected)
            for page in level.pages:
                spans.extend(zip(page.dataoffsets, page.databytecounts, strict=True))
        spans.sort()
        assert all(offset > 0 and count > 0 for offset, count in spans)
        assert all(a + n == b for (a, n), (b, _) in zip(spans, spans[1:], strict=False))
        assert sum(spans[-1]) == path.stat().st_size


class _CountingSource(ImageSource):
    def __init__(self, scratch, workers):
        self.scratch = scratch
        self.calls = []
        self.lock = Lock()
        self.barrier = Barrier(workers, timeout=10)
        self.writer_read_workers = workers
        super().__init__(ImageMetadata(
            axes="CYX", shape=(7, 67, 83), dtype=np.dtype("uint16"),
            channel_names=tuple(map(str, range(7))), pixel_size=SIZE,
        ))

    def _read_region(self, y0, y1, x0, x1, *, level, channels):
        assert not list(self.scratch.iterdir())
        if (y1-y0, x1-x0) != (1, 1):  # Verification samples are separate.
            with self.lock:
                self.calls.append((get_ident(), channels, y0, y1, x0, x1))
                synchronize = len(self.calls) <= self.writer_read_workers
            if synchronize:
                self.barrier.wait()
        y, x = np.mgrid[y0:y1, x0:x1]
        return np.stack([c*1000 + y*9 + x for c in channels]).astype("uint16")


@pytest.mark.parametrize("workers,batch", [(1, 7), (2, 7), (1, 2)])
def test_bounded_grouped_source_reads_and_no_raster_scratch(tmp_path, monkeypatch, workers, batch):
    scratch = tmp_path / "scratch"
    src = _CountingSource(scratch, workers)
    monkeypatch.setattr(streaming, "_GROUP_BYTES", 16*16*2*(4+workers)*batch)
    path = tmp_path / "stream.ome.tif"
    with MultichannelImage(src) as image:
        OMETiffWriter(path, tile_size=16, max_workers=3, compression="Deflate",
                      cache_directory=scratch).write(image)
    assert not list(scratch.iterdir())
    assert Counter(call[1:] for call in src.calls) == Counter(
        (tuple(range(c, min(7, c+batch))), y, min(y+16, 67), x, min(x+16, 83))
        for c in range(0, 7, batch) for y in range(0, 67, 16) for x in range(0, 83, 16)
    )
    threads = {call[0] for call in src.calls}
    if workers == 1:
        assert threads == {get_ident()}
    else:
        assert get_ident() not in threads and len(threads) == 2
    y, x = np.mgrid[:67, :83]
    expected = np.stack([c*1000 + y*9 + x for c in range(7)]).astype("uint16")
    with tifffile.TiffFile(path) as tiff:
        for level in tiff.series[0].levels:
            np.testing.assert_array_equal(level.asarray(), expected)
            expected = _means(expected)


@pytest.mark.parametrize("failure", ["source", "codec", "index", "corruption"])
def test_unpublished_output_is_removed_and_borrowed_source_survives(tmp_path, failure, monkeypatch):
    path = tmp_path / "existing.ome.tif"
    path.write_bytes(b"original")
    scratch = tmp_path / "scratch"
    src = _CountingSource(scratch, 2)

    def fail(*args, **kwargs):
        raise OSError("injected failure")

    if failure == "source":
        monkeypatch.setattr(src, "_read_region", fail)
    if failure == "codec":
        monkeypatch.setattr(writing, "_encoder", lambda item: fail)
    if failure == "index":
        monkeypatch.setattr(writing, "_install_indexes", fail)
    if failure == "corruption":
        original = writing._check_indexes

        def corrupt(file, digest):
            with tifffile.TiffFile(file, mode="r+b") as tiff:
                p = tiff.pages[0]
                offsets = list(p.dataoffsets)
                offsets[3] += 1
                p.tags["TileOffsets"].overwrite(offsets)
            original(file, digest)

        monkeypatch.setattr(writing, "_check_indexes", corrupt)
    with MultichannelImage(src) as image:
        with pytest.raises((OSError, ValueError), match="injected failure|index verification"):
            OMETiffWriter(path, tile_size=16, max_workers=2, cache_directory=scratch).write(image)
        assert image.is_open
    assert path.read_bytes() == b"original"
    assert set(tmp_path.iterdir()) == {path, scratch}
    assert not list(scratch.iterdir())


def test_bigtiff_index_round_trip_over_4gib(tmp_path):
    # Check address widths without allocating a multi-gigabyte fixture.
    path = tmp_path / "index.tif"
    tifffile.imwrite(path, np.zeros((16, 48), "u1"), tile=(16, 16), bigtiff=True)
    table = np.array([[[2**32+7, 2**34+1, 2**33], [11, 13, 17]]], dtype=np.uint64)
    digest = hashlib.sha256()
    with tifffile.TiffFile(path, mode="r+b") as tiff:
        writing._install_indexes(tiff.pages[0], [table], 0, False, digest)
    writing._check_indexes(path, digest.digest())
    with tifffile.TiffFile(path) as tiff:
        np.testing.assert_array_equal(tiff.pages[0].dataoffsets, table[0, 0])


def test_short_payload_write_keeps_old_destination(tmp_path, monkeypatch):
    """A short write must fail even for a tile outside the verification sample."""
    path = tmp_path / "original.ome.tif"
    path.write_bytes(b"old")
    original = type(path).open

    def open_file(self, mode="r", *args, **kwargs):
        handle = original(self, mode, *args, **kwargs)
        if mode == "ab" and self.suffix == ".partial":
            write = handle.write
            handle.write = lambda data: write(data[:-1])
        return handle

    monkeypatch.setattr(type(path), "open", open_file)
    with MultichannelImage.from_array(
        np.arange(2048, dtype=np.uint16).reshape(32, 64), axes="YX", pixel_size=SIZE,
    ) as image, pytest.raises(OSError, match="Short TIFF tile write"):
        OMETiffWriter(path, tile_size=16, compression="Deflate").write(image)
    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]
