# Spatial views

Use a stored overview to locate tissue, sample a region at a model's preferred
spacing, and return detections in the original image's pixels. All three steps
use the ordinary [Image API](image_sources.md). You can try the complete
[synthetic example](../examples/spatial_views.py) from the repository root
with `python -m examples.spatial_views`. It requires no input file.

## Choose a working grid

**Native** coordinates belong to level 0 of the selected 2D observation.
**Local** coordinates belong to the current view. Opening an image makes
these coincide. A crop moves the local origin. Selecting a stored level or
resampling changes the grid. The native coordinates stay fixed.

| Goal | Operation |
|---|---|
| Find the coarsest stored resolution meeting both spacing limits | `level = image.best_level(pixel_size=target)` |
| Read its pixels once | `image.read_region(y0, y1, x0, x1, level=level.index)` |
| Work at a stored resolution | `with image.at_level(level.index) as view:` |
| Request a precise sampling interval | `with image.resample(pixel_size=target) as view:` |
| Restrict the field of view | `with image.crop(y0, y1, x0, x1) as roi:` |

### Find a region on an overview

Suppose level 1 is an aligned 4× reduction of a slide sampled at 0.25 µm
per pixel. The following selection spans 32 × 40 µm in Y, X order.

```python
import omeify

with (
    omeify.open_image("slide.ndpi") as image,
    image.at_level(1) as preview,
    preview.crop(8, 40, 16, 56) as roi,
    roi.resample(pixel_size=omeify.PixelSize(0.5, 0.5, "µm"),
                 allow_upscale=False) as working,
):
    print(working.spatial_shape)         # (64, 80)
    print(working.transform.offset_yx)   # (32.0, 64.0)
    print(working.transform.scale_yx)    # (2.0, 2.0)

    patch = working.asarray()            # Only the working region
    detail = working.asarray(level=0)    # Same region, 128 × 160 native pixels
    native_xy = working.transform.points((10, 5), source="local", target="native")
    print(native_xy)                     # (84.0, 42.0)
```

The example assumes a specific pyramid. Always check `image.levels` for the
source in hand. A slide can have 4×, 16× and 64× reductions, or none at all.
For a dataset, first select a [2D observation](z_t_support.md#source-axes-and-native-pyramid-levels).
A coarse `dataset.plane(native_level=n)` can have a different Z sampling and
establishes its own base raster.

### Read tiles at a fixed physical size

For a 128 µm square at 0.5 µm per pixel, request a 256 × 256 local rectangle.
Here the input is a calibrated image covering at least 128 µm on both axes.

```python
import omeify

with (
    omeify.open_image("slide.svs") as image,
    image.resample(pixel_size=omeify.PixelSize(500, 500, "nm")) as view,
):
    tile = view.read_region(0, 256, 0, 256)
    same_tile = view.read_region(0, 128, 0, 128, coordinates="physical", rounding="exact")
    native_box = view.transform.bounds((0, 256, 0, 256), source="local", target="native")
```

For a native-pixel annotation, pass its original bounds directly with
`coordinates="native"`. `level` controls the returned resolution and
`coordinates` controls how to interpret the bounds. For a fixed-size model
input, plan adjacent tiles in local pixels. Rounding two independently
transformed native boxes outward can include the same boundary pixel twice.

## Check two working grids

Use `image.require_aligned(mask)` before pairing pixels by row and column.
Both images must be open. Their current height and width must match exactly,
and both must provide physical X and Y pixel sizes. Each spacing is compared
in µm with relative tolerance `1e-9` and zero absolute tolerance. The method
returns `None` on success and raises `ValueError` for missing or incompatible
calibration or a shape mismatch. It reads no pixels and performs no resampling.

```python
import omeify

with (
    omeify.open_image("slide.ome.tif") as image,
    omeify.open_image("mask.ome.tif", image_type="label") as mask,
):
    image.require_aligned(mask)
```

The check ignores channels, data types, origins and links to parent images.
Two crops of different tissue can pass. Confirm separately that the inputs
represent the same field and are registered. A lower-resolution mask covering
the same area needs explicit resampling before this check can pass.

## Image properties and methods

| Property | Meaning |
|---|---|
| `image.shape`, `image.spatial_shape` | Full working shape in `image.axes` order and its `(height, width)` |
| `image.extent_yx` | Unrounded height and width in working pixels, including any partial final cell |
| `image.pixel_size` | Working pixel spacing as `PixelSize(x, y, unit)` or `None` |
| `image.origin_yx` | Physical position of the working grid's first pixel center in µm, if known |
| `image.levels` | Compatible source `ImageLevel` descriptors, with stable indices and full shapes |
| `image.level_index` | Stored grid index, also on a crop of that grid. Resampled grids report `None` |
| `image.source_level` | Source level used to decode working pixels |
| `image.transform` | Immutable `omeify.SpatialTransform` relating working and native coordinates |

An omitted `level` or `level=None` uses the working grid for regional reads,
`asarray()`, channel reads, `MultichannelImage.from_channels()` and writers.
An integer always selects that source index. `view.at_level(1)` still means
level 1 after `image.at_level(2)`. Local bounds then use the selected grid's
pixel coordinates, starting from the upper-left of the retained region.

A cropped region must fit and align exactly when switching to a stored grid.
If its edges land between pixels, choose an explicit rounding policy on the
desired grid before cropping, or use `resample()` to keep the field of view.
A whole stored level can still be read locally when its scale or offset is
unknown. Cross-grid operations that require missing geometry fail.

When a native calibration and a level scale are known, the working spacing
uses their product. This keeps coordinate conversions consistent even when
a reduced level reports a slightly rounded spacing. The source descriptors
remain available in `image.levels`. A known offset also allows Omeify to carry
a declared native pixel-center origin to that working grid.

### Adapting an open image in another library

Treat the supplied image as the working raster. Take dimensions, calibration
and reads from the same grid. A 640 × 1024 image sampled at 0.25 µm becomes
320 × 512 at 0.5 µm after a half-scale resample. Its `levels[0]` still
describes the original 640 × 1024 raster. Combining those dimensions with
the new calibration would double both physical lengths.

```python
def first_tile(image):
    height, width = image.spatial_shape
    bounds = (0, min(height, 256), 0, min(width, 256))
    pixels = image.read_region(*bounds)
    return pixels, image.pixel_size, image.transform
```

If the caller requests a stored level, enter `with image.at_level(n) as grid`
and pass `grid` to the same code. This also checks that the cropped field
aligns with the requested level. For an adapter that needs to outlive an
individual call, `image.with_metadata()` borrows the current view and pins
the parent session. Keep the parent open until all its consumers finish.

For a native-only operation, check both `image.transform.is_native` and
`image.extent_yx == image.transform.native_shape_yx`. A top-left crop can
retain identity coordinates while covering only part of the image. The
OME-TIFF writer requires the complete native grid to copy existing ROIs.
It cannot verify that independently supplied annotations belong to the
same sample. Transform annotations explicitly when their grid changes.

If a sampler already interpolates native windows, keep its current sampling
policy during the reader migration. Switching to a stored pyramid or changing
filters can change model inputs even at exactly the same physical spacing.
Test the pixels and their native bounds before adopting a new sampling policy.

### Resampling

Supply exactly one positive target to `image.resample()`.

| Argument | Interpretation |
|---|---|
| `pixel_size=PixelSize(0.5, 0.75, "µm")` | Requested physical spacing in X, Y order. Requires calibration |
| `scale=0.5` or `scale=(0.5, 2)` | Magnification relative to the current grid, scalar or Y, X. The pair halves the height and doubles the width |
| `spatial_shape=(256, 384)` | Exact output height and width. Compute the per-axis spacing to fit the region |

For `pixel_size` and `scale`, the requested step is retained. Shape rounds
up to cover the extent and a partial final pixel uses the available samples.
Successive resampling uses the unrounded extent. A 5-pixel side reduced by
two has 3 output pixels and an extent of 2.5. Restoring the spacing returns
5 pixels. For the exact footprint of the retained field, use the extent
when converting continuous edges.

```python
height, width = view.extent_yx
physical_box = view.transform.bounds(
    (0, height, 0, width), source="local", target="physical",
)
```

Use `view.spatial_shape` for integer array dimensions. Native and physical
requests must fall within the retained field before rounding.

Additional keyword arguments govern how samples are obtained.

- `source_level=None` chooses the coarsest suitable source with known alignment
  that can cover the area without requiring enlargement. If none suffices and
  enlargement is allowed, the finest available source is used. Set
  `source_level=0` to sample the native raster explicitly. A stored reduction
  may have been filtered or compressed differently from the native data.
  [Best-level selection](image_sources.md#choose-a-physical-resolution)
  checks spacing alone, so its result can differ from the decoder choice.
- For OME-TIFF labels on a native-based view, automatic resampling reads the
  native raster to preserve the exact nearest ID at each requested center.
  This can increase I/O. A stored nearest reduction takes every other native
  pixel starting at index zero. At 2× its first center is half a native
  pixel above and to the left of the first center on a new half-scale grid.
  Use `image.at_level(1)` to access that stored grid directly. An explicit
  `source_level` still requires a grid that covers the requested field.
- `allow_upscale=True` permits enlargement beyond source detail. Set it to
  `False` to reject enlargement on either axis relative to the chosen source.
  Moving from an overview to available finer data is still allowed.
- `interpolation="auto"` uses area averaging on shrinking axes and linear
  interpolation on enlarging axes for intensities and RGB. Explicit options
  are `"area"`, `"bilinear"` and `"nearest"`. Labels accept only `"auto"` or
  `"nearest"` and always preserve discrete IDs. The output keeps its dtype.
  Weighted integer results round to nearest, ties to even, within dtype limits.

The view composes spatial operations before reading. Each tile uses the same
global grid as a whole-view read, including its necessary interpolation
neighbors. Cropping an existing view selects its pixels. Cropping **before**
resampling limits the source region available to interpolation. Returning to
an aligned native grid can recover the original pixels while the source stays
open. A new image built from a materialized patch or a reopened export starts
from the data in that product.

### Write a view

`omeify.OMETiffWriter(path).write(view)` and `omeify.OMEZarrWriter(path).write(view)`
both use the working pixels and spacing. The output pyramid is rebuilt from
that base. Pass `level=0` to write the same aligned crop at native resolution,
or `level=n` for another stored grid. This also applies to each
`omeify.OMEImageSeries(name, view, level=n)` in a collection.

RGB interpolation operates on the source sample values and retains their
ICC interpretation. Writers resolve the requested grid first, then map its
RGB pixels to canonical sRGB before constructing the output pyramid.
Storage settings, including the default lossy RGB TIFF compression, follow
the [writer policy](image_sources.md#6-metadata-changes-and-writing-policy).

## Coordinate conversions

Specify both `source` and `target` on `image.transform`. Use `"local"` or
`"native"` for pixel grids and `"physical"` for **µm from the native upper-left
edge**. Physical coordinates always use `transform.physical_unit` (`"µm"`),
even when `PixelSize` uses another unit. This origin is independent of
`image.origin_yx` and stage positions.

- `points(xy, *, source, target, anchor="edge")` maps continuous **(x, y)**.
  Pixel coordinates start at the upper-left edge. With `anchor="center"`,
  integer pixel coordinates name centers on both input and output grids.
  Physical coordinates keep the same origin. Fractions retain subpixel geometry.
- `indices(xy, *, source, target)` maps integer pixel centers or continuous
  physical points to the containing pixel on a local or native grid. A shared
  edge belongs to the pixel on its right or below. Both XY methods accept a
  pair or arrays of shape `(..., 2)` and return a tuple or NumPy array, respectively.
- `bounds(box, *, source, target, rounding="cover")` maps half-open **(y0, y1,
  x0, x1)** rectangles. Physical targets stay continuous. Pixel outputs use
  the rounding policy below. Coordinate conversion never clips to the image.

| Rounding | Pixel bounds |
|---|---|
| `"cover"` | Round outward to include the whole requested area |
| `"inside"` | Round inward to keep only complete pixels |
| `"nearest"` | Round each edge to the closest integer, ties toward the larger integer |
| `"exact"` | Require all converted edges to lie on integer pixel boundaries |

`read_region()` and `crop()` take the same `rounding` options when converting
bounds from native or physical coordinates. Local bounds remain strict integer
edges. Reads must fit the view and crops must be nonempty.

`transform.native_shape_yx` and `transform.native_pixel_size` describe the
original observation. In each axis, `native_edge = local_edge * scale + offset`
using `scale_yx` and `offset_yx`. `is_native` tests identity of this mapping.
A crop starting at (0, 0) on level 0 still has native coordinates. Without
calibration, work in pixels or supply a known `with_metadata(pixel_size=...)`
before requesting physical measurements.

## Migrating an image consumer from 0.28

1. Use `image.spatial_shape` for loop bounds. `image.levels[0].spatial_shape`
   describes the entire native raster, including on a crop.
2. Omit a hard-coded `level=0` when the intent is to honor the caller's view.
   Keep it when native detail is required.
3. Keep the parent contexts open through the last read or write. Returned
   arrays and the immutable transform can be kept independently. Save the
   transform with annotations if they must map back to the original image.
