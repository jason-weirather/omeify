# Philips iSyntax input

Omeify reads a local Philips iSyntax whole-slide image (WSI) through
`open_image`, `open_dataset`, `convert` and `crop`. Automatic detection looks
for the `DPUfsImport` XML header. Use `input_format="isyntax"` or
`--input-format isyntax` to select the format explicitly.

The reader supports one three-component WSI as the first scanned image,
with block or cluster indexing and compression method 16 or 19. Unsupported
layouts can still yield useful metadata through ordinary inspection.

## Inspect a slide

```bash
omeify inspect slide.isyntax
omeify inspect slide.isyntax --detail 2 --json -o storage.json
omeify inspect slide.isyntax --images --json
```

Use **`--images`** for the same image discovery report as TIFF, CZI and
OME-Zarr. It presents one logical image, series 0, with interleaved
`uint8` RGB pixels and the slide's usable resolutions. A photographed label
and a macro image, if present, stay out of the series and channel lists.

Use **ordinary inspection** to see what the file contains. The
[`omeify.isyntax_inspect/1` report](reports.md#philips-isyntax) separates
the visible slide raster (`series`) from the native XML objects
(`scanned_images`). For example, a slide can have one readable series and
three scanned images named `WSI`, `LABELIMAGE` and `MACROIMAGE`.

| `--detail` | Information added |
|---|---|
| 0 | File and XML sizes, interface version, data offset, slide summary, scanned images, embedded data sizes and diagnostics |
| 1 (default) | Level shapes, spacing, downsampling and offsets |
| 2 | Native dimensions, start/step/end ranges, block geometry and count, compression codes and block or cluster table size |
| 3 | Selected scalar header and scanned-image attributes |

```python
import omeify

report = omeify.IsyntaxInspector("slide.isyntax", detail=2).report
for scan in report["scanned_images"]:
    print(scan["kind"], scan["icc_bytes"], scan["table_kind"])
print(report["diagnostics"])
```

Inspection reads the header without decoding raster pixels. It can report
unsupported geometry or succeed on a file with damaged pixel data. No detail
level emits raw XML, barcode fields, ICC payloads, embedded photographs or encoded
tables. Review paths and metadata before sharing a report.

## Read pixels

```python
import omeify

with omeify.open_image("slide.isyntax") as slide:
    print(slide.shape, slide.channel_names, slide.pixel_size)
    for level in slide.levels:
        print(level.index, level.shape, level.downsample_yx, level.offset_yx)
    tile = slide.read_region(0, 256, 0, 512)
    with slide.at_level(slide.levels[-1].index) as overview:
        height, width = overview.spatial_shape
        preview = overview.read_region(0, min(height, 256), 0, min(width, 512))
```

The tile above has shape `(256, 512, 3)` in `YXS` order. Its one logical
channel is `RGB`. Bounds use half-open `y0, y1, x0, x1` coordinates on the
selected grid. The image starts at the top left of the visible slide, excluding
wavelet padding. Native XML ranges can include padding and scanner offsets.
Those offsets do not establish a physical stage position.

Each resolution step doubles the pixel spacing on both axes. The wavelet
reconstruction can shift the pixel grid. Use the [spatial transform](spatial_views.md)
to map annotations between an overview and level 0. Multiplying coordinates
by the downsample factor alone can miss that shift. For example, at level 1,
the local upper-left edge `(0, 0)` maps to `(0.5, 0.5)` in native edge
coordinates with the pinned decoder.

For dataset navigation use `dataset.plane()` or `dataset.plane(native_level=n)`.
There are no Z or T selectors. For explicit reader construction import
`IsyntaxReader` from `omeify.io`. Its `inspect()` method uses the open header.

## Export a calibrated image

```bash
omeify crop slide.isyntax --bounds 1024 512 2048 1536 -o region.ome.tif
omeify convert slide.isyntax -o slide.ome.tif
omeify convert slide.isyntax --output-format ome_zarr -o slide.ome.zarr
```

CLI crop bounds use `X0 Y0 X1 Y1` in level-zero pixels. Both writers require
calibrated X and Y spacing. If either axis lacks a usable measurement,
`slide.pixel_size` is `None`. Reads in pixels still work. Supply independently
known measurements with `--pixel-size-x`, `--pixel-size-y` and
`--pixel-size-unit` for export.

Reads return the decoded source RGB samples. Writers use the WSI's ICC
profile to convert colors to sRGB, assuming sRGB when no profile is present.
Some scanners omit the final alignment bytes of an ICC profile. Omeify
restores them only when every tag is present and the last tag ends at
the stored byte count. Inspection reports the original size and the repair.
Writers rebuild the pyramid and omit associated photographs and vendor XML.
RGB OME-TIFF defaults to lossy JPEG. Use `--compression Deflate` for lossless
encoding after color management. OME-Zarr defaults to lossless Zstd.

## Decoder and resource use

The normal installation includes [pyisyntax](https://github.com/anibali/pyisyntax)
0.1.7, the MIT-licensed Python bindings for libisyntax. Omeify reads metadata directly.
The first pixel request starts a separate decoder process for the source
session. Keeping the native handle on one thread in that process isolates
the application from native decoder failures. Reuse an open image across
tile reads and close it with a context manager.

`cache_bytes` limits the RGB blocks retained by Omeify. The decoder's own
cache, wavelet buffers, process overhead and returned arrays require
additional memory. Account for these when opening many slides concurrently.
`clear_cache()` also closes the native session. The next pixel request
starts it again.
