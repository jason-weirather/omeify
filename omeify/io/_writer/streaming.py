"""Depth-first XY reduction. Keep one incomplete parent per resolution.

The public source supplies ordinary repeatable rectangles. During construction
each native rectangle is requested once per channel group. Verification may
subsequently request individual pixels. Codec threads never access the source.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import islice

import numpy as np

from .pyramid import reduce_block, yx_shape

# Target for grouped image pixels (active levels and read-ahead). One physical
# plane is the minimum unit. Indexes, reductions, codec and source memory are extra.
_GROUP_BYTES = 64 << 20


def ordered_map(function, requests, workers):
    """Bound running and completed tasks together, including on exceptions."""
    if workers == 1:
        yield from map(function, requests)
        return
    requests = iter(requests)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="omeify-tiff") as pool:
        pending = deque()
        try:
            for request in islice(requests, workers):
                pending.append(pool.submit(function, request))
            while pending:
                yield pending.popleft().result()
                for request in requests:
                    pending.append(pool.submit(function, request))
                    break
        finally:
            for task in pending:
                task.cancel()


def level_sizes(item):
    return tuple(yx_shape(shape, item.spec.output_axes) for shape in item.level_shapes)


def groups(item, workers):
    """Batch scalar channels of a 2D observation. Keep stack handles lazy."""
    count = item.spec.plane_count
    size = 1
    if hasattr(item.source, "read_group"):
        plane_bytes = item.tile_size**2 * item.spec.samples_per_pixel * item.spec.dtype.itemsize
        size = max(1, _GROUP_BYTES // (plane_bytes * (len(item.level_shapes) + workers)))
    for start in range(0, count, size):
        yield range(start, min(start + size, count))


def _native_bounds(sizes, tile):
    """Visit quadrants in order, including all roots of a truncated pyramid."""
    def visit(level, y, x):
        h, w = sizes[level]
        if y >= h or x >= w:
            return
        if level == 0:
            yield y, min(h, y + tile), x, min(w, x + tile)
        else:
            for yy in (2*y, 2*y + tile):
                for xx in (2*x, 2*x + tile):
                    yield from visit(level - 1, yy, xx)

    height, width = sizes[-1]
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            yield from visit(len(sizes) - 1, y, x)


def pyramid_tiles(item, planes, workers):
    """Yield (level, row-major index, group-relative plane, unpadded tile)."""
    tile = item.tile_size
    sizes = level_sizes(item)
    parents = [None] * len(sizes)
    readers = None if hasattr(item.source, "read_group") else item.source.plane_readers()

    def read(bounds):
        if readers is None:
            pixels = item.source.read_group(planes, bounds)
        else:
            pixels = tuple(readers[c].read_region(*bounds) for c in planes)
        return bounds, pixels

    requests = _native_bounds(sizes, tile)
    try:
        with closing(ordered_map(read, requests, workers)) as blocks:
            for (y, _, x, _), pixels in blocks:
                for level, (height, width) in enumerate(sizes):
                    pos = (y // tile) * ((width + tile - 1) // tile) + x // tile
                    for c, plane in enumerate(pixels):
                        yield level, pos, c, plane
                    if level + 1 == len(sizes):
                        break

                    # Tile edges are even. Every 2x2 mean is local to one child,
                    # including the last partial row/column at an odd image edge.
                    py, px = y // (2*tile) * tile, x // (2*tile) * tile
                    dy, dx = y // 2 - py, x // 2 - px
                    if parents[level] is None:
                        ph, pw = sizes[level + 1]
                        shape = (min(tile, ph - py), min(tile, pw - px))
                        parents[level] = tuple(
                            np.empty((*shape, *a.shape[2:]), dtype=a.dtype) for a in pixels
                        )
                    for dest, plane in zip(parents[level], pixels, strict=True):
                        small = reduce_block(plane, item.downsample, item.float32_mantissa_bits)
                        dest[dy:dy+small.shape[0], dx:dx+small.shape[1]] = small
                    if (dy == 0 and y + tile < height) or (dx == 0 and x + tile < width):
                        break
                    # Last existing quadrant. This buffer is immutable from here on.
                    pixels, parents[level] = parents[level], None
                    y, x = py, px
        if any(parent is not None for parent in parents):
            raise ValueError("Unfinished TIFF pyramid")
    finally:
        if readers is None:
            item.source.clear_cache()
        else:
            for c in planes:
                readers[c].clear_cache()
