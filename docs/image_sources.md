# Images and sources

## Opening a file

Use the same access functions for vendor images, standard OME products and
plain TIFFs. Calls accept a string or a path-like object. Enter the returned
image or dataset as a context manager. Format detection, image interpretation
and any required image type checks use metadata. Pixels are read on demand.
Calling `describe_source` first is optional.

| Task | Public interface | Result |
|---|---|---|
| List images | `omeify.describe_source(path)` | Detached `SourceDescription` with logical images and backing files |
| Read pixels | `omeify.open_image(path, series=0)` | One 2D observation with regional reads, channels, levels and calibration |
| Change resolution or extent | [Spatial views](spatial_views.md) with `at_level()`, `resample()` and `crop()` | A borrowed Image with a transform back to native pixels |
| Navigate planes | `omeify.open_dataset(path, series=0)` | Shared session with axes and a bounded read cache |
| Normalize | `omeify.convert(path, destination)` | A verified OME product and a conversion report |

### Inspect, then select

```python
import omeify

path = "slide.qptiff"
source = omeify.describe_source(path)
for item in source.images:
    print(item.series, item.name, item.input_format, item.image_type)
    print(item.axes, item.shape, item.dtype, item.channel_names)
    print(item.pixel_size, len(item.levels), item.z, item.t)

print(source.unavailable)
print(source.backing_paths)
```

Each `ImageDescription` uses the same plane axes and shape as `open_image`.
Its `levels` describe the usable XY pyramid. Per-level scale, offset and
origin retain their existing coordinate conventions. A missing `z` or `t`
axis is `None`. For an axis with more than one position, supply a zero-based
index to open a 2D image. Use `dataset.levels` for the full multidimensional
level descriptions.

Discovery opens a metadata session per advertised series. For files with many
images, pass `series=i` to inspect just one. Use each item's original
`series` index when opening it. The primary or explicitly selected image must
be readable. Other unsupported series are reported as `(series, reason)` in
`unavailable`. Series names can identify associated images such as an SVS
thumbnail. A slide label photographed by a scanner is a color image and has
different semantics from a categorical label mask. The NDPI and
[iSyntax](isyntax.md) inspectors list associated images separately from
the images available for reading.

A viewer that only needs a series menu can query the open session directly.

```python
with omeify.open_dataset(path, series=0) as dataset:
    for i, name in enumerate(dataset.series_names):
        print(i, name or f"Series {i}", i == dataset.series_index)
```

These names follow source ordinals, including unnamed or unsupported entries.
They stay attached to dataset selections and metadata views. Listing them
does not open other series or validate their pixels. A standalone array
has one unnamed series. Use `describe_source` for full discovery.

### Read a region

```python
import omeify


def rgb_patch(path, *, series=0, z=None, t=None):
    with omeify.open_image(
        path, series=series, z=z, t=t, require_image_type="rgb"
    ) as image:
        if image.pixel_size is None:
            raise ValueError("This operation requires calibrated pixels")
        return image.read_region(0, 128, 0, 256)
```

Require the property your application actually uses. A CZI file can expose
an RGB scene or independent intensity channels. The function above rejects
the latter before reading a patch. Check dtype separately for models
that require uint8. For channel selection use `image.channel_names` and the
existing `channels=` argument of `read_region`. Bounds are half-open, in
`y0, y1, x0, x1` order at the chosen level. Cache counters are available
through `cache_info()` on both direct file readers and dataset sessions.

| `image_type` | `axes` | Logical channels |
|---|---|---|
| `rgb` | `YXS` | One channel with three color samples |
| `multichannel` | `YX` or `CYX` | One or more independent intensity channels |
| `label` | `YX` | One categorical integer raster |

### Choose a physical resolution

```python
import omeify

with omeify.open_image("slide.ndpi") as image:
    target = omeify.PixelSize(500, 750, "nm")
    level = image.best_level(pixel_size=target)
    print(level.index, level.pixel_size, level.downsample_yx)
    patch = image.read_region(0, 128, 0, 128, level=level.index)
```

The target gives **maximum pixel spacing in X, Y order**. After unit conversion
both axes must meet their limits. For the target above a level sampled at
0.5 × 0.8 µm fails the Y limit. Among qualifying levels the largest physical
pixel area minimizes the number of source pixels for a given physical field.
Ties retain the first level. The returned `ImageLevel` belongs to `image.levels`.
This works on direct reads and on a selected `dataset.plane()`.

Selection examines metadata only. It skips uncalibrated levels and never
estimates spacing from raster dimensions. If no level is calibrated or every
candidate would need upsampling, it raises `ValueError`. For independently
known calibration, use `image.with_metadata(pixel_size=...)` before selection.

Use bounds in the selected level's own pixels. A fixed 128-pixel crop covers
a different physical field at each level. Consult `downsample_yx` and
`offset_yx` for mapping to base pixel edges. Unknown alignment remains
unknown. Selection avoids upsampling but cannot guarantee lossless encoding,
equivalent optical detail or an exact output sampling interval. Use level
zero for workflows that require original acquisition samples.

For a specific output spacing, use `with image.resample(pixel_size=target) as view:`.
For the stored pixels of a chosen resolution, use `with image.at_level(level.index) as view:`.
Both expose the [same spatial API](spatial_views.md). A region read on a view
uses that view's working grid by default. An explicit `level=0` selects the
native grid of this observation.

### Navigate without reopening

```python
with omeify.open_dataset("stack.ndpi") as dataset:
    z_axis = dataset.axis_info("Z")
    for index in range(z_axis.size):
        with dataset.plane(z=index) as image:
            patch = image.read_region(0, 128, 0, 256)
            print(index, patch.shape)
```

For a source with no Z or T dimension, call `dataset.plane()`. Passing an
index for an absent axis fails. The block API retains singleton dimensions
in its normalized layout. The local TIFF adapters for vendor and
plain images read on demand. See [dataset navigation](z_t_support.md) and
[NDPI focal planes](ndpi.md#geometry-and-limits).

### How Omeify resolves input

The three entry points above share their input options with `convert`,
`crop`, `mutate`, `append_rgb`, `extract_rgb` and `probe_rgb`. Each operation still
enforces its own supported formats and pixel requirements.

| Option | CLI | Meaning |
|---|---|---|
| `input_format` | `--input-format` | Detect the format from metadata (default `auto`) or choose a specific reader family. |
| `image_type` | `--image-type` | Request an explicit interpretation where supported, such as categorical labels for suitable integer OME-TIFF data. |
| `require_image_type` | `--require-image-type` | Check the resulting input type against `rgb`, `multichannel` or `label`. A mismatch raises an error. |
| `channel_name_field` | `--channel-name-field` | Choose how to name scalar channels in QPTIFF. |

A requirement checks the source, including any supported explicit interpretation.
It never selects another series, relabels an axis or converts channel data.
For example, `extract_rgb` expects a `multichannel` input even though it
produces RGB. Explicit `image_type` overrides apply to suitable OME-TIFF
labels and supported [OME-Zarr interpretations](ome_zarr.md).
Use `inspect --images` for logical image checks in the CLI.
With no series specified, discovery checks every available image. Select
`series=i` or `--series i` to check one image in a mixed file. Ordinary
`inspect` describes the container even when no image can be opened.

```bash
omeify inspect slide.qptiff --images --series 0 --require-image-type rgb
omeify convert panel.qptiff --require-image-type multichannel \
  --channel-name-field biomarker -o panel.ome.tif
```

Read `image.input_format` and `dataset.input_format` for the resolved
source format and `image_type` for the pixel interpretation. An array
without a file format has `input_format=None`. Use `omeify.INPUT_SELECTIONS`
for application menus. To record a reproducible selection, keep the format,
path, group if applicable, series, explicit Z/T indices and any interpretation
or naming options. Include all `backing_paths` in local file identity checks,
especially for NDPIS. Built-in readers anchor local paths to the working
directory at construction so a later directory change cannot redirect a lazy
read or invalidate source protection. Discovery reports include absolute
local paths. Review these before sharing the report.

Format detection runs at construction. If a file is replaced, construct a
new reader to repeat discovery. Leave open files and stores unchanged for
the lifetime of a session. Reopening uses the original Z/T request, including
the requirement to choose an index on a non-singleton axis.

* Header signatures identify CZI, Philips iSyntax and TIFF. Supported store
  roots use the OME-Zarr reader. Only OME-Zarr supports remote input. The
  NDPIS parser checks explicit membership. An individual NDPI remains a
  single source.
* TIFF tags and recognized descriptions identify OME-TIFF and vendor
  formats. Conflicting signatures require an explicit choice. Reader
  validation errors propagate without retrying a less specific reader.
* `qptiff` uses QPI metadata and the selected series' page layout. A
  validated RGB page represents one logical color channel. Separate
  MINISBLACK pages represent scalar channels. Automatic naming prefers a
  direct Biomarker field, then Name, then a generated channel label.
  `name` and `biomarker` require that field on each channel. Neither the
  pixel layout nor the naming policy establishes a stain or scanner model.
* `tiff` handles plain TIFF and BigTIFF. Anonymous top-level pages are
  separate images in IFD order, including when they have identical sizes.
  Linked reduced SubIFDs are checked as pyramid candidates. Supported
  explicit CYX metadata groups scalar pages. Interleaved color requires
  validated RGB tags or a supported color decoder. Scalar pages must be
  MINISBLACK. Unsupported orientation, alpha, planar RGB, ambiguous
  dimensions and plain Z/T stacks are rejected.
* Three intensity channels remain three independent channels. Use
  `extract_rgb` to reconstruct RGB from deliberately selected scalar
  channels. Unknown XY calibration remains unknown during reads. Supply
  `pixel_size=` to convert an uncalibrated image.

## Image and dataset sources

Omeify retains two deliberately distinct source interfaces. An **Image** backed
by **ImageSource** represents a fixed 2D observation (YX, CYX or YXS). An
**ImageDataset** backed by **DatasetSource** describes native Z/T observations and
creates ordinary 2D Images through `dataset.plane()`. They share the same private
source-session lifecycle. Each TIFF, CZI, iSyntax or Zarr session shares its
decoder across views. File readers, array images, and procedural
images use the same regional Image API once a plane is selected. Omeify does
not import Mocktome or contain simulator-specific dispatch.

The established 2D Image API remains the smaller, more thoroughly regression-
tested interface for ordinary image work. ImageDataset adds Z/T without growing
that 2D contract. `convert` preserves the entire selected series when Z/T remain
unselected; `mutate` explicitly changes numeric values. See [report contracts](reports.md) for the
serialized fields and the [migration table](../README.md#migrating-to-031)
for changes to format and image selection.

## Z/T source sessions (0.23)

The existing Image API remains 2D. `open_dataset()` describes a complete native
OME-TIFF/OME-Zarr or CZI source and yields ordinary Images with `.plane(z=..., t=...)`.
It shares handles, metadata and cache ownership across those immutable views.
`dataset.axes`/`dataset.shape` and `read_block()` use canonical logical layouts,
while `dataset.native_axes`/`dataset.native_shape` report original storage order.
A dataset-level resolution is selected by `native_level=`; 2D Image readers
continue using `level=`. The dataset-specific array/borrowed backends implement
`DatasetSource`, not a misleading unresolved 2D `ImageSource`. Both source
contracts share only a private, metadata-neutral lifecycle. Dataset-only sources
validate native `DatasetLevel` descriptions rather than exposing a duplicate 2D
metadata record. `dataset.plane()` constructs the ordinary 2D Image bridge.
`OMETiffReader`, `OMEZarrReader`, and `CZIReader` borrow navigation from their
existing backend; none opens a second file/store for the `.dataset` property.
The [Z/T guide](z_t_support.md) documents source axes, native-level selection,
bounded block reads, optional prefetch and explicit `write_dataset()` output.
This adds no multidimensional `Image.asarray()` behavior or mutable Z/T cursor.

The [CZI guide](czi.md) describes scene selection, regional mosaic assembly,
calibration, and source-format limits for the `czi` input format.

## OME-Zarr and coordinates (0.22)

`OMEZarrReader` uses this same Image/Channel API for local directories and HTTP(S)
stores. `OMEZarrWriter` accepts the same open Image as `OMETiffWriter`.
`OMEZarrCollectionWriter` accepts `OMEImageSeries` entries; `TemporaryOMEZarrWriter`
owns temporary paths. None require a TIFF intermediate or an implicit whole-image
array. [Detailed Zarr examples and limits](ome_zarr.md).

`image.origin_yx` reports the working grid's first pixel **center** in µm or
`None` if unknown. `image.levels[n].origin_yx` describes the full stored level.
Pixel bounds use half-open **edges**. `levels[n].offset_yx` and `downsample_yx`
map level edges to base edges. Crops shift known origins, channel assembly refuses
conflicting origins, and metadata overrides preserve or explicitly replace them.
Unknown origins are not acquisition stage positions. Additional NGFF spatial
relationships block export unless the caller explicitly requests an intrinsic-only
image product. Views cannot silently remove that restriction.

## Supported patterns

| Task | Canonical library operation |
|---|---|
| Read a 2D observation | `with open_image(path, series=0) as image:` |
| Read categorical OME labels | `with open_image(path, image_type="label") as labels:` |
| Navigate Z/T | `with open_dataset(path) as dataset:` |
| Choose a calibrated resolution | `image.best_level(pixel_size=target)` |
| Describe an existing intensity array | `MultichannelImage.from_array(array, axes="CYX", ...)` |
| Describe RGB or labels | `RGBImage.from_array(...)` or `LabelImage.from_array(...)` |
| Implement a procedural backend | Subclass `ImageSource`; implement `_read_region()` |
| Use that backend | `with MultichannelImage(source) as image:` (or RGB/label wrapper) |
| Select/reorder/assemble lazy scalar channels | `MultichannelImage.from_channels(channels, ...)` |
| Add aligned RGB to a scalar panel as RED/GREEN/BLUE | `append_rgb(input_path, rgb_path, output_path, ...)` |
| Recover RGB from separate scalar RED/GREEN/BLUE channels | `extract_rgb(input_path, output_path, ...)` |
| Override calibration/names without changing pixels | `image.with_metadata(...)` |
| Use a stored level | `with image.at_level(n) as view:` |
| Sample at a specific resolution | `with image.resample(pixel_size=target) as view:` |
| Borrow a rectangle on the current grid | `with image.crop(y0, y1, x0, x1) as roi:` |
| Map annotations to native XY | `image.transform.points(xy, source="local", target="native")` |
| Read a rectangle | `image.read_region(y0, y1, x0, x1, channels=...)` |
| Materialize the working grid | `image.asarray()` or `channel.asarray()` |
| Write one image | `OMETiffWriter(path, ...).write(image)` |
| Write heterogeneous named images | `OMEMultiSeriesWriter(path, ...).write(series)` |
| Name an image in that collection | `OMEImageSeries(name, image, ...)` |
| Manage temporary-file lifetime | `with TemporaryOMETiffWriter(...) as writer:` |
| Inspect file structure | `reader.inspect()` or the format-specific `TiffInspector`, `NdpisInspector`, `CziInspector`, `IsyntaxInspector` or `ZarrInspector` |

Image metadata is available on the image itself. There is no public
`image.metadata` record duplicating those properties. `ImageMetadata` is the
provider's validated, immutable descriptor, not a second consumer API.
Physical TIFF planes are private encoder details, not an alternative provider
contract. The storage backend is not exposed through `image.source`.

## Reader cache budgets

File readers default to **512 MiB per source session**, exposed as
`omeify.DEFAULT_CACHE_BYTES`. TIFF uses this for decoded tiles/strips, CZI for
decoded native subblocks and validity masks, and iSyntax for decoded RGB blocks.
The [iSyntax decoder](isyntax.md) also has its own working memory and native cache.
OME-Zarr uses 384 MiB for decoded chunks and 128 MiB for encoded responses. This is a
retention ceiling, allocated as blocks are read. It is not reserved at open and
does not bound total process memory: output arrays, codec scratch, metadata,
Python bookkeeping and in-flight work are additional.

The source owns one budget across channels, resolutions and borrowed Z/T plane
views. Opening another independent reader creates another budget. For example,
eight active readers can retain up to 4 GiB of cache payloads at the default.
Set `cache_bytes` explicitly when worker count or the application's overall
memory budget calls for a smaller allowance. `cache_bytes=0` disables Omeify's
decoded cache and, for Zarr, encoded response retention.

Both `open_image()` and `open_dataset()` accept a cache budget.

```python
from omeify import open_dataset, open_image

# A bounded allowance for each worker in a parallel extraction job.
with open_image("slide.svs", cache_bytes=64 * 1024**2) as image:
    patch = image.read_region(0, 256, 0, 256)

# Leave more room for repeated high-plex reads when the application can afford it.
with open_image("multiplex.ome.tif", cache_bytes=1024 * 1024**2) as image:
    patch = image.read_region(0, 256, 0, 256)
    print(image.cache_info())

with open_dataset("stack.zarr", input_format="ome_zarr", cache_bytes=256 * 1024**2) as dataset:
    print(dataset.cache_info())
```

The useful cache size depends on the decoded blocks revisited before eviction.
For example, one 1024 x 1024 float32 tile occupies 4 MiB. A patch crossing four
tile positions across 30 channels touches 480 MiB even if the requested output
patch is small. A 512 MiB TIFF cache can retain those blocks; a 256 MiB cache
cannot. The same decoded working set exceeds a 512 MiB Zarr session's 384 MiB
decoded tier. Conversely, a one-pass scan with no later reuse can fill a larger
cache without becoming faster. A 512-pixel tile edge and a 512 MiB cache are
different quantities; the cache does not require a power-of-two allowance.

OME readers and datasets expose `cache_info()` for hit/load/eviction and payload
residency counters. Measure timed reads as well as counters: additional cache
hits matter only when they avoid meaningful work. `clear_cache()` evicts payloads
but does not reset the accumulated counters. Existing private writer streaming
caches retain their separate 64 MiB allowance; processing block limits and
explicit verification budgets are independent of the source-reader default.
See the [reproducible cache benchmark](development.md#read-cache-benchmark).

## 1. Read, select channels, and write

Run in a kernel with this checkout installed. These examples assume the input
has a channel called DAPI and at least two scalar channels.

```python
from pathlib import Path
from omeify import MultichannelImage, open_image, OMETiffWriter

out = Path("Scratch/omeify_library")
out.mkdir(parents=True, exist_ok=True)

with open_image("input.ome.tif") as image:
    print(image)
    print(image.channel_names)
    print(image.shape, image.axes, image.dtype)
    print(image.pixel_size)
    print(image.levels)

    height, width = image.spatial_shape
    patch = image.read_region(0, min(256, height), 0, min(256, width), channels=[0, 1])
    dapi = image.get_by_name("DAPI")
    dapi_patch = dapi.read_region(0, min(256, height), 0, min(256, width))

    # Select/reorder using lazy handles, not full-channel arrays.
    with MultichannelImage.from_channels([image[1], dapi]) as selected:
        report = OMETiffWriter(
            out / "selected.ome.tif",
            compression="Deflate",
            tile_size=512,
            overwrite=False,
        ).write(selected)

# patch and dapi_patch own their pixels and remain usable.
# image, selected, and dapi cannot perform further reads outside their lifetimes.
```

`from_channels()` assembles scalar intensity channels. It rejects RGB and
categorical labels. It checks dtype, selected-level shape, origin and
calibration, and rejects conflicting grids on sibling views of one image.
For independent images the caller must verify registration and biological
correspondence. Each new channel gets a unique local ID. Its `source_id`
retains the original declared ID, or `None` when unknown, across reordering.

The result has one `CYX` level, even for one selected channel. By default,
assembly uses each image's current grid. Select `level=N` when constructing it
to use that source resolution as the new base. Keep every parent
image open until use of the assembled image finishes. No full array is created.
Lists and tuples are both ordinary channel selections; strings are not.

An integer channel index, a unique name, and an exact OME channel ID are different
lookup operations: `image[index]`, `get_by_name(name)`, and `get_by_id(id)`.
Duplicate names are allowed but name lookup rejects ambiguity. Channel metadata is
read-only; rename with `with_metadata()` or `from_channels(channel_names=...)`.

`ImageMetadata.channel_metadata` and `channel.source_metadata` are recursively
immutable snapshots, not live views of caller-owned dictionaries. Records accept
plain Python `None`, `bool`, `int`, `float`, and `str` values, string-keyed mappings,
and lists/tuples. Mappings are copied into read-only proxies; lists/tuples become
tuples, recursively. Reusing one input container is allowed, but reference cycles,
more than 64 nested containers, non-string keys, arrays, and arbitrary objects are
rejected. Convert unsupported metadata explicitly before constructing a descriptor;
no value is silently stringified, and non-finite float declarations are not repaired.
This rule applies to channel metadata, not borrowed image pixels or ICC profiles.
The conversion/mutation reports still contain detached ordinary JSON containers.

## 2. Arrays from notebooks and other libraries

```python
import numpy as np
from omeify import MultichannelImage, OMETiffWriter, PixelSize

array = np.zeros((3, 512, 768), dtype=np.float32)
with MultichannelImage.from_array(
    array,
    axes="CYX",
    channel_names=("DAPI", "CD3", "CD20"),
    pixel_size=PixelSize(0.5, 0.5, "µm"),
    copy=False,
) as image:
    patch = image.read_region(0, 128, 0, 128)
    report = OMETiffWriter(
        "Scratch/signals.ome.tif", compression="Deflate", overwrite=False,
    ).write(image)
```

Constructors return **unopened** images, including `from_array()`. Use `with`, or
explicit `open()` and `try/finally: close()` when a notebook must keep an image
open across cells. Do not leave a live lazy viewer attached to an image whose
context has exited. File-free access does not necessarily mean lazy generation:
this example's full array already exists.

`copy=False` deliberately borrows large arrays; do not mutate or resize them
while observed. `copy=True` takes a full independent snapshot. Non-contiguous
NumPy views and memory maps work without copying the entire array by default.
Closing does not close a caller-owned memory map. A retained array is released
when its owning Python references are released, not merely because a context
ends. Masked arrays require an explicit mask/data policy upstream.

Declare `axes="YX"` for a single scalar intensity plane, and `axes="CYX"` for a
channel stack. Array size is not used to guess whether three dimensions mean RGB.
RGB and label constructors fix their respective `YXS` and `YX` layouts.

A list of separately stored arrays need not be stacked into a large copy. Wrap
each scalar array with `MultichannelImage.from_array(..., axes="YX")`, keep those
images open using `contextlib.ExitStack`, and assemble their `image[0]` handles
with `from_channels()`.

## 3. Current Mocktome outputs: mIF, H&E, and oracle labels

This is executable with Mocktome 0.4's existing eager API. It does **not** claim
that Omeify adds lazy sectioning or new `section.mif_image()` methods to Mocktome.

```python
from pathlib import Path
from mocktome import Mocktome, SpectralAcquisitionSpec, tonsil_like_recipe
from omeify import (
    LabelImage, MultichannelImage, OMEImageSeries, OMEMultiSeriesWriter,
    OMETiffWriter, PixelSize, RGBImage,
)

out = Path("Scratch/mocktome_omeify")
out.mkdir(parents=True, exist_ok=True)
recipe = tonsil_like_recipe(
    width_um=128, height_um=128, depth_um=32,
    microns_per_pixel=0.5, seed=7,
)
engine = Mocktome(recipe)
volume = engine.build_volume()
section = engine.section(volume, z_um=14, thickness_um=4)
mif = engine.render_mif(
    section, acquisition=SpectralAcquisitionSpec(seed=101, retain_spectral=False),
)
he = engine.render_he(section)
size = PixelSize(recipe.microns_per_pixel, recipe.microns_per_pixel, "µm")

with (
    MultichannelImage.from_array(
        mif.data, axes="CYX", channel_names=mif.channel_names,
        pixel_size=size, copy=False,
    ) as signals,
    RGBImage.from_array(he.rgb, pixel_size=size, copy=False) as brightfield,
    LabelImage.from_array(section.nucleus_labels, pixel_size=size, copy=False) as nuclei,
):
    report = OMETiffWriter(
        out / "mif.ome.tif", compression="Deflate", overwrite=False,
    ).write(signals)

    product_report = OMEMultiSeriesWriter(
        out / "paired_products.ome.tif", compression="Deflate", overwrite=False,
    ).write((
        OMEImageSeries("H&E", brightfield),
        OMEImageSeries("Nuclear truth", nuclei),
    ))
```

For a complete runnable example, including full small-image readback checks:

```python
from examples.mocktome_io import run_example
result = run_example("Scratch/mocktome_omeify")
```

Launch the notebook from the repository root to import `examples`. Mocktome must
be installed separately. It is not an Omeify dependency. Increase `width_um` and
`height_um` only after budgeting for Mocktome's eager intermediate arrays; wrapping
those arrays does not remove that allocation.

Oracle labels are still application truth. Omeify sees categorical integer
pixels, not cell geometry, cell counts, or projection policies. Nonzero
`background_label` is application metadata, not a standard OME-TIFF semantic tag;
record it in application provenance and supply it when reopening labels.

## 4. Implementing a genuinely regional provider

```python
import numpy as np
from omeify import ImageMetadata, ImageSource, MultichannelImage, PixelSize

class RampSource(ImageSource):
    def __init__(self):
        super().__init__(ImageMetadata(
            axes="CYX",
            shape=(2, 100_000, 120_000),
            dtype=np.dtype("float32"),
            channel_names=("X", "Y"),
            pixel_size=PixelSize(0.5, 0.5, "µm"),
        ))

    def _read_region(self, y0, y1, x0, x1, *, level, channels):
        shape = (y1 - y0, x1 - x0)
        fields = (
            np.arange(x0, x1, dtype=np.float32)[None, :],
            np.arange(y0, y1, dtype=np.float32)[:, None],
        )
        return np.stack([np.broadcast_to(fields[c], shape) for c in channels])

with MultichannelImage(RampSource()) as image:
    patch = image.read_region(20_000, 20_256, 50_000, 50_256)
    print(image.shape, patch.shape)
```

Only the requested rectangle exists. The smaller `examples/image_sources.py`
uses this mechanism to write a 3072-by-2048 procedural image and an RGB/label
multi-series file:

```python
from examples.image_sources import run_example
result = run_example("Scratch/omeify_sources", overwrite=False)
```

For a future Mocktome provider, the image's source may query a spatial index and
render intersecting geometry. That implementation belongs in Mocktome. Declare
`image_type="rgb"`, `axes="YXS"`, shape `(H, W, 3)` for H&E, or
`image_type="label"`, `axes="YX"`, integer dtype for oracle labels. Use the
matching semantic image wrapper. No TIFF byte stream is required.

Providers must implement `_read_region`, not bypass the common public validation
method. `_open()`/`_close()` are optional resource hooks. Metadata discovery must
not generate pixels. If a backend depends on local files, expose `backing_paths`
so writers can protect them from replacement, including symlink/hard-link aliases.

A source is a **fixed observation**, not a new exposure every time it is read.
Repeated reads, overlaps, reordered requests, and channel subsets must agree.
Coordinate-stable randomness, necessary filter halos, neighbor contributions,
and retained unmixing contributors are the provider's responsibility. Saving and
restoring specimen truth also belongs to the simulator, not this I/O interface.
The TIFF writer can request a group of channels in a single spatial read.
It traverses adjacent quadrants together and reduces pixels before lossy encoding.
Providers must still support repeated requests, including verification samples.

By default the TIFF writer calls the source on the calling thread. A procedural
`ImageSource` can declare `writer_read_workers = 4` to allow up to four
concurrent regional reads during construction. Opt in only if the entire
source graph is safe under concurrent reads. The writer also caps this by
`max_workers`, limits pending requests and waits for workers before clearing
caches or returning. Wrappers can conservatively retain serial reads. Encoding
has its own bounded worker pool.

The contract promises regional requests, not inexpensive generation by an arbitrary
backend. It does not impose a global cache, simulator worker pool, thread-safety
promise, automatic normalization, or a spatial registration model.

## 5. Coordinates, channels, and levels

By default, bounds are half-open **integer pixel edges in the working grid**.
For `level=N` they address the selected grid. Negative, reversed, fractional,
boolean and out-of-bounds local requests fail. Empty spatial reads return an
empty correctly shaped array without calling the backend. Returned arrays own
their data and use native byte order. Direct reads preserve signed zeros and
NaN payloads when byte swapping. See [spatial views](spatial_views.md) for
native and physical bounds, rounding, interpolation and coordinate conversions.

| Layout | Full regional result | Meaning of `channels=` |
|---|---|---|
| `CYX` | `(selected_C, H, W)` | Logical channel indices; order and duplicates retained |
| `YX` | `(H, W)` | Only logical channel zero |
| `YXS` | `(H, W, 3)` | Only logical channel zero, containing all three RGB samples |

A single-channel OME-TIFF may reopen as `YX` even when supplied as singleton
`CYX`, because TIFF readers may squeeze that axis. Its logical channel is still
scalar `YX`; use the channel handle when comparing such round trips.

**RGB sample selection is not a channel selection.** To inspect red after a bounded
read, use `rgb_patch[..., 0]`. `image[0]` is the logical RGB channel. This is now the
same for OME-TIFF, vendor RGB, and array/procedural images.

Inspect the working grid and a stored resolution separately.

```python
print(image.spatial_shape, image.pixel_size, image.level_index)
level = image.levels[1]
print(level.shape, level.axes, level.spatial_shape)
print(level.pixel_size, level.downsample_yx)
```

`image.levels` lists **usable source resolutions**, including native level zero.
Its indices and full raster shapes persist through spatial views. A crop may
only cover part of a level, and a resampled view can have its own grid between
levels. `image.spatial_shape` always describes the current working area in
`(height, width)` order. Unknown sampling remains `None`. Local reads can
succeed even when conversion to another coordinate system would fail.

`ImageLevel` contains sampling information. A 5-by-7 raster reduced 2x has
shape 3-by-4 and still has a 2x sampling step: a rounded shape ratio is **not**
that sampling step. Valid reader-declared physical calibration takes precedence.

**Conservative OME-TIFF SubIFD recovery:** when reduced TIFF pages lack usable
independent pixel sizes, the OME reader can recover a scale from the actual
per-channel `SubIFDs` (tag 330) pointers, not from a collection of similarly
sized TIFF images. Every reduced page must carry the reduced-image flag; the
full pyramid must have an **exact** constant isotropic integer reduction in X/Y
at every level. Contradictory TIFF pixel-size/scale declarations cause the
native-only fallback described below, except for the specific Bio-Formats recovery
rule. Rounded/odd-size reductions and missing
reduced-image flags can keep otherwise usable levels' scales unknown. A malformed
per-plane SubIFD link is an unsafe reduced level, not missing calibration. The conservative rule
is intentionally narrower than the range of legal OME-TIFF pyramids.

For recovered levels, `downsample_yx` and the physical `pixel_size` (when the
base level is calibrated) are calculated, but **`offset_yx=None`**: the TIFF
hierarchy does not prove the subpixel phase or pixel-edge offset. A renderer
requiring known, common-origin edges must not treat `None` as zero. No pixels
are decoded to recover metadata, and no source TIFF is changed. This reader
fallback leaves writer verification unchanged. Other TIFF/vendor readers do not use
this structural inference. Missing TIFF calibration is DEBUG-only during ordinary
opens; ordinary exact SubIFD inference is logged at INFO.

For calibrated OME-TIFF intensity levels the ordinary reader uses the
nominal common-edge grid. This convention cannot recover the original filter.
For OME-TIFF opened as labels, a reduced level has an unknown native offset.
Use `at_level()` for local reads or resample the native labels for exact ID
selection. Older Omeify annotations do not affect either path.

### Bio-Formats copied-resolution compatibility

Bio-Formats can write the native `XResolution`, `YResolution` and `ResolutionUnit`
into reduced TIFF IFDs instead of adjusting their physical pixel density. This
behavior is documented in [Bio-Formats issue #4525](https://github.com/ome/bioformats/issues/4525),
with a synthetic reproduction in 9.0.0-rc5 and older exported files. Its OME
root `Creator` normally has the form `OME Bio-Formats <version>` (see
[`FormatTools.CREATOR`](https://github.com/ome/bioformats/blob/v9.0.0-rc5/components/formats-api/src/loci/formats/FormatTools.java#L293)).
Omeify recognizes the anchored product name, with optional `OME` prefix,
case and optional hyphen or space between Bio and Formats, and a version beginning
with a digit (optional `v`); name-only declarations are accepted. No version
allowlist is used. The TIFF Software tag and arbitrary descriptive text do not
establish creator identity. Bio-Formats' `ometiff.preserve_creator` option can
retain an unrelated creator, so files without a recognized creator do not qualify
for this exception.

When ordinary validation would quarantine the reduced levels, recovery
requires the following conditions.

1. Native metadata and mapped physical planes must pass ordinary validation;
   every native IFD must additionally have usable TIFF X/Y calibration agreeing
   with the base pixel size within the existing 1e-5 relative tolerance.
2. Every mapped C/Z/T plane must have the complete direct SubIFD hierarchy,
   reduced-image flags, matching level shapes, dtype, sample layout and RGB
   profile. No raster payload is decoded for recovery.
3. A **unique** constant isotropic integer step greater than one must explain
   both axes at every level, allowing floor or ceiling rounding in consecutive
   and base-relative raster sizes. Ambiguity or a changing factor fails; no
   preference for 2x or arbitrary ratio-based estimate is used.
4. Each reduced IFD's paired physical TIFF calibration must either match the
   mapped native pair (and common base calibration) or agree with the recovered
   nominal scale, within 1e-5 relative tolerance. Genuinely absent or explicitly
   nonphysical pairs may be treated as missing. A partial, invalid or unrelated
   contradictory calibration vetoes recovery. At least one copied native pair
   must actually be present.

Only after the complete hierarchy passes does the reader disregard the copied
pairs and expose all original reduced rasters, with `downsample_yx=(step**level,)*2`
and base-calibrated nominal `pixel_size`. All recovered reduced levels retain
`offset_yx=None` and unknown origin: the downsampling kernel, sampling phase and
exact alignment are not inferred. Matching independent calibration is checked
against the nominal grid, rather than used to override it. The original pixels
and tags are unchanged. This is automatic read-side compatibility, not a CLI
option or a relaxation of the writer's verification contract. Correctly calibrated
Bio-Formats files follow the ordinary path; unrecognized or unproved defects
retain the native-only fallback. A `PyramidWarning` is emitted once per source
open, and inspection reports `recovered` / `recover_bioformats`, affected planes,
and representative written versus effective physical calibration.

### Unsafe TIFF pyramids

Metadata-only file open validates the native level independently, then checks
the reduced hierarchy. A reduced level's declared sampling must be compatible
with its full-field raster extent, allowing one reduced pixel of floor/ceiling
rounding per axis and TIFF calibration precision. A shrinking axis with a unit
sampling step is contradictory even for tiny rasters. These checks detect copied
native-resolution tags without deriving a replacement transform from shape ratios.
Only the documented Bio-Formats compatibility rule above can recover that defect.
The full-field check applies to TIFF reduced hierarchies, not general array or
NGFF grids whose explicitly declared transforms can describe cropped fields.

If reduced calibration, plane layout, dtype, or sample organization is unsafe but
native metadata validates, the reader emits **`omeify.io.PyramidWarning`** and
exposes only native level zero. All reduced levels in that hierarchy are excluded;
there is no selective renumbering or guessed substitute. The warning names the
source, affected levels, reason, and fallback. It is emitted once when a source
session opens, not for every region, channel, or borrowed plane. Python's standard
warning filters apply. Ordinary CLI commands show it without requiring `-v`.

This policy covers the shared TIFF Image, Dataset, intensity, RGB, label, and vendor
reading paths. OME mapped plane headers are checked across Z/T before publishing
the shared level inventory, so a bad reduced level on a different plane cannot
bypass the assessment. Metadata-only views inherit the usable inventory. Vendor
formats whose XML-to-IFD mapping cannot be established still raise an error.

An explicit unavailable `level=` or `native_level=` request raises an error. Its
coordinates are never silently interpreted at another resolution. Invalid native
metadata, ambiguous native plane mapping,
and pixel-decoding errors remain errors. Validation here checks headers; it does
not certify every compressed pixel payload. No pyramid is generated on open and no
source file is modified. Native reads retain their usual bounded regional decoding.
A genuinely nonpyramidal source causes no pyramid warning.

`omeify inspect` reports the **stored** levels and their safety assessment, including
the native-only fallback or Bio-Formats recovery, without emitting the ordinary
reader warning or hiding the rejected levels. Rebuild an output explicitly from native pixels with `convert`:

```bash
omeify convert input.ome.tif --input-format ome_tiff --compression Deflate -o rebuilt.ome.tif
```

Conversion constructs a fresh pyramid through the existing writer. Deflate avoids
lossy JPEG encoding; normal RGB color-management rules still apply. There is no
separate repair command. For strict pipelines that should stop at a fallback or
compatibility recovery, use Python's standard warning filter rather than a second reader policy API:

```python
import warnings
from omeify.io import PyramidWarning

warnings.simplefilter("error", PyramidWarning)
```

Source levels describe one observation, not different microscope exposures.

`level_arrays=` and `levels=` on array construction describe existing multiscale
arrays; no hidden pyramid is generated. File `.native_axes`/`.native_shape`
describe original storage only. Native TIFF directory objects belong to file
inspection, not the generic `.levels` interface.

## 6. Metadata changes and writing policy

```python
with open_image("uncalibrated.ome.tif") as raw:
    with raw.with_metadata(pixel_size=PixelSize(0.5, 0.5, "µm")) as calibrated:
        OMETiffWriter("calibrated.ome.tif", compression="Deflate").write(calibrated)
```

`with_metadata()` creates a borrowed view, not an in-place edit. It supports final
ordered channel names, physical calibration, and an RGB ICC profile. `None` keeps
the existing value. Known level scales are recalibrated; unknown scales stay
unknown. It does not infer or remove missing experimental information.

Writers take storage settings: compression, tiling, pyramid count, workers and
output precision. TIFF additionally has Software-tag, UUID
and overwrite options; Zarr has new-directory publication, not store replacement.
Image axes, dtype, channel names and calibration belong to the Image. Writing an
uncalibrated image fails; dtype conversion and intensity normalization are not
implicit. RGB writing remains uint8 and maps source ICC colors to canonical sRGB before
pyramid construction; no source ICC bytes are stored. Invalid source ICC data
fails. A missing profile assumes sRGB without altering samples. Labels require
lossless storage and nearest pyramids. Explicit float32 mantissa trimming remains available.

For TIFF output, omitted compression and tile size resolve per image: RGB uses
**lossy JPEG quality 90 / 4:2:2 and 512 × 512 tiles**, while scalar, multiplex,
and label images use lossless LZW and 1024 × 1024 tiles. This is shared by
conversion, ordinary/temporary writes, and mixed-series writes, including RGB
OME-TIFF inputs. Pass `compression="Deflate"` (or another lossless codec) for
exact RGB samples. In mixed products, per-series compression overrides the
writer setting; explicit writer settings override automatic defaults.
Existing TIFF examples that explicitly select Deflate stay lossless. Zarr
output defaults to lossless Zstd and 512-pixel spatial chunks for all supported
image types; TIFF codecs and defaults are not translated into Zarr settings.

A writer is an operation object; it opens and closes its real file resources
inside `write()`. It therefore does not need an otherwise empty outer `with`.
Temporary files do have a caller-visible lifetime:

```python
from omeify import TemporaryOMETiffWriter

with MultichannelImage.from_array(array, axes="CYX", pixel_size=size) as image:
    with TemporaryOMETiffWriter(compression="Deflate") as temporary:
        temporary.write(image)
        use_path = temporary.path
        # The path exists here; consume it before leaving the context.
```

Writers borrow images and leave them open on success or failure. They may evict
source decode caches between passes; eviction must not change pixels or close
resources. Writers rebuild output pyramids from the working grid by default.
An explicit `level=N` chooses a source level within the image's extent.
TIFF streams its pyramid into the unpublished output file. Zarr builds its
pyramid inside the staged output store. Allow disk space for that output
while an existing destination is still present.

Within each output backend, single-image and heterogeneous writers share the
encoder, metadata validation and publication policy. Both backends share image
semantics, numerical pyramid arithmetic and explicit precision handling.
`convert()` and `mutate()` now use this same Image write path. Their user-facing
operations remain distinct; CLI destinations use `--output` / `-o`.

## 7. Lifetime and ownership

An image owns its supplied backend by default. `owns_source=False` borrows an
already-open source. File-origin constructors own the file source. Spatial,
metadata and channel views borrow their parents. Enter each borrowed Image
in its own context and keep all its parents open while using it.

Closing is idempotent. Old lazy handles do not reconnect to a reopened image.
Views must be recreated for the new session. Nested contexts on the same image
or source are rejected so an inner exit cannot silently close an outer scope.
Use separate borrowing wrappers when scopes genuinely differ.

No implicit `__array__` conversion exists. Whole-image reads are explicit methods.
A viewer requires an open source for future requests; a returned NumPy patch does
not. Keep source contexts around live viewers/analyses, or close them explicitly
when the interactive work is finished.

## 8. Migration from 0.17

| Removed/changed | Current form |
|---|---|
| `writer.write(array)` with writer-side image metadata | Semantic `.from_array(...)`, then `.write(image)` |
| `writer.write_image(image)` | `.write(image)` |
| Public `write_source` / `PlaneReaderSource` | External `ImageSource` implementation, wrapped as Image |
| `write_ometiff(...)` | `OMETiffWriter(path, ...).write(image)` |
| `OMEImageSeries.from_array/from_source/from_image` | `OMEImageSeries(name, image, ...)` |
| Public `ArraySource`, `OMETiffSource`, `ReaderImageSource` adapters | Named array constructors, file readers, or external `ImageSource` |
| `reader.as_image()` | Reader already is an Image |
| `image.metadata`, `image.source` | Image's direct metadata/read API; provider descriptor is separate |
| `channel.array` | `channel.asarray()` |
| `level_descriptors`, native TIFF `.levels` | `.levels` is always `ImageLevel` descriptors |
| `level_shape(n)`, `pixel_size_at_level(n)`, `level_downsample(n)` | `levels[n].shape`, `.pixel_size`, `.downsample_yx` |
| `level_count`, `is_pyramidal` | `len(image.levels)`, `len(image.levels) > 1` |
| `logical_channel_count`, `logical_channel_names`, `size_c` | `channel_count`, `channel_names`, `sample_count` |
| `is_rgb`, `is_label` | `image_type == "rgb"` / `"label"` |
| Writer `output_path` attribute | `writer.path` |
| `analyze_dtype_mutation(source, channel_names=..., source_dtype=...)` | `analyze_dtype_mutation(image, ...)`; metadata comes from the image |
| `reader.series_count` | `len(reader.series_names)` |
| `reader.inspection` / `inspection_report` | `reader.inspect()` / `reader.inspect().report` |
| `reader.tiff`, `reader.series`, physical `plane_readers` | Explicit file inspection; ordinary pixels use Image reads |
| Implicitly open `.from_array()` | Context manager or explicit `.open()` |
| `channels=[2, 0]` on RGB | Read logical channel 0, select RGB samples in returned patch |

Source-native axes remain available as `native_axes` and `native_shape` on file
readers. Generic axes/shape always describe the normalized product. Conversion
report fields still distinguish source layout from normalized layout.

Before upgrading downstream tools, search their call sites for the removed APIs
in the table above. Migrate callers and dependency bounds together rather than
adding shims here. Enabling file-free workflows also requires keeping the Image
open for every stage that rereads it; changing a writer call alone is not enough.

### Saving the selected observation

An open file image or an ordinary dataset plane exposes an immutable
`image.source_selection` with the resolved `input_format`, `series`, `group`,
`z`, `t` and dataset `native_level`. A metadata or spatial view preserves
that parent selection. It contains no file path, credentials or session ID.
It can be saved after the image closes. Arrays and derived selections
without a direct file mapping, including reindexed dataset subsets, return
`None`. Never substitute a default series when the selection is unknown.

These fields locate an observation. Keep pixel interpretation, channel
mapping, working-grid operations and calibration overrides separately.
A cropped or resampled view still needs its own reconstruction. A nonzero
`native_level` must be supplied to `dataset.plane` on replay.
