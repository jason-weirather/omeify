# Cropping and regions

Crop supplied pixel-coordinate rectangles or GeoJSON polygons through Omeify's
verified image writers. Geometry can come from an annotation application, a
notebook, or another program; the crop workflow validates it against the selected
image and records the exported coordinates and channel mapping.

**Save the crop report if you need to map a TIFF crop back to its source.**
Use `--output-json FILE` or keep the dictionary returned by `crop()`. OME-TIFF
exports retain the series names and pixel calibration. Source coordinates,
polygon digests and channel mappings stay in the report.

## Inspect GeoJSON

Use a local UTF-8 annotation file as the input to `inspect`. Detection uses
the content, so QuPath exports named `.json` work too. To select the parser
explicitly, use `--input-format geojson`. Only `inspect` accepts this format.

```bash
omeify inspect annotations.geojson
omeify inspect annotations.geojson -d 2 --json -o inventory.json
omeify inspect annotations.geojson --against slide.svs -d 2
omeify inspect annotations.geojson --against slide.svs --square --padding 512 --pad-outside
```

| Detail | Information added |
|---|---|
| 0 | Document type, feature count, overall XY bounds, declared Omeify grid if present, compatibility and diagnostics |
| 1 (default) | Geometry, name and classification counts, missing labels, vertices and interior rings |
| 2 | One-based feature index, name, classification, geometry, bounds, pixel dimensions and individual findings |
| 3 | Feature IDs, properties and extra document and feature fields. Review for identifying information before sharing. |

Bounds are computed from geometry in level-zero pixels. Omeify ignores stored
`bbox` values when calculating extents. Width and height use outward-rounded
edges before padding or squaring. Vertex counts omit each polygon ring's repeated
closing position. Classification counts use `properties.classification.name`
or a string in `properties.classification`. Crop grouping still uses the name.

The inspector shares the crop parser's input grouping and limits of 8 Mi
characters and 4,096 regions. An empty collection, point or line can be
inspected even though it cannot supply a polygon crop. Standalone inspection
exits successfully if it can produce a report. Check `crop_compatible` to
distinguish a supported crop from an inventory of unsupported annotations.

### Check against an image

`--against IMAGE` opens the same selected plane as `crop`, without reading the
raster. Use `--series` (default 0), `--group`, `--z-index`, `--t-index` and
the image interpretation options as appropriate for that source. Use
`--against-format` to override image detection. The report checks calibration
and compares any declared Omeify image dimensions and series with the target.
Coordinates in an unmarked file are assumed to be level-zero XY pixel edges.
A pass cannot verify slide identity, registration, polygon topology, or whether
a later write will succeed.

For a preview of the actual crop, pass the same `--square`, `--padding`,
`--clip` or `--pad-outside` options to both commands. The image summary
counts requested extents **before** trimming or filling. A partially overlapping
crop can pass with `--pad-outside`. An entirely off-slide canvas fails.
At detail 2, `location` describes overlap and `crop_bounds` gives the planned
integer XYXY edges after edge handling, or null if no crop can be planned.
These checks use bounding rectangles. They do not estimate tissue coverage.

**With an image, a failed compatibility check writes the report and exits
with status 1.** Invalid input or an unreadable image can instead fail
without a report. Look at the top-level result for document-wide conditions,
including a mismatched coordinate guard or missing calibration. Individual
features can fit even when the document fails.

```python
from omeify import GeoJSONInspector

check = GeoJSONInspector(
    "annotations.geojson", against="slide.svs", detail=2,
    square=True, padding=512, pad_outside=True,
)
print(check.render_text())
for feature in check.report["features"]:
    if feature["location"] != "inside":
        print(feature["index"], feature["name"], feature["location"], feature["crop_bounds"])
```

## OME-Zarr crop products (0.22)

The same crop command accepts `--input-format ome_zarr` and the Zarr source selectors.
`--output-format ome_zarr` writes an ordered image collection at a **new directory**.
`--shatter by_index|by_name` retains the existing grouping rules and uses the
`.ome.zarr` suffix. Known physical origins shift with the crop. The Zarr
collection retains its `omeify.crop_provenance/3` record. Both that record and
the `omeify.crop/8` operation report include the selected source Z/T plane
(`source_z`, `source_t`) and the requested Zarr group (`source_group`, null
for TIFF inputs). See [OME-Zarr](ome_zarr.md) for examples and publication rules.

## Crop known coordinates

```bash
omeify crop slide.ome.tiff -o Scratch/regions.ome.tiff \
  --bounds 10000 5000 12048 7048 -v
```

This writes exactly `Scratch/regions.ome.tiff`, a 2048 by 2048 rectangle. CLI bounds are
**X0 Y0 X1 Y1**, integer, half-open, in the selected series' **level-zero pixels**.
They are not `x,y,width,height`, physical units, or pyramid-level coordinates.
No spatial resampling occurs. GeoJSON polygons are rasterized at pixel centers
inside the enclosing rectangle, with black/white background outside. RGB pixels
may be color-managed to sRGB. Irregular, actually masked RGB TIFF output defaults to **lossless
Deflate** to avoid JPEG edge bleeding; exact integer-edged rectangles retain
the regular JPEG default. An explicit `--compression JPEG` remains lossy.

`--input-format` defaults to `auto`. Use `--require-image-type rgb` when a
crop must come from an RGB source. Supported formats match `convert`, including
[Philips iSyntax](isyntax.md). `--series` defaults to zero. All channels of the selected series are
exported unless a channel selection is supplied. For TIFF destinations, scalar/label output retains lossless LZW /
1024-pixel tiles; ordinary unmasked RGB output retains JPEG quality 90 /
4:2:2 / 512-pixel tiles. Masked RGB defaults to Deflate / 512-pixel tiles;
explicit codec choices always win. Zarr destinations default to lossless Zstd and
512-pixel spatial chunks. Each output pyramid is rebuilt from the cropped base.

Physical pixel calibration is preserved and remains required for export.
`--pixel-size-x`, `--pixel-size-y`, and optionally `--pixel-size-unit` supply an
explicit override. Use `--image-type label` to interpret a suitable OME
integer raster as categorical labels. The writer preserves label IDs with
lossless storage and nearest-neighbor pyramids. Storage, workers and
verbosity options appear in `crop --help`.


### Select and rename channels while cropping

By default, `crop` exports **all logical channels** from the chosen image series.
To keep fewer channels, use repeatable `--channel NAME|INDEX` in **output order**;
intermix `--named-channel OUTPUT_NAME NAME|INDEX` to select and rename in one step:

```bash
omeify crop slide.ome.tiff -o selected.ome.tiff --bounds 100 200 612 712 \
  --channel DAPI --named-channel CD8a CD8 --channel 3

# Rename channels without filtering any out (same mapping syntax as convert/mutate).
omeify crop slide.ome.tiff -o renamed.ome.tiff --geojson regions.geojson \
  --rename-channels-json renames.json --rename-channels-by name

# Select, reorder, and rename with a JSON mapping of original source indices.
omeify crop slide.ome.tiff -o roi.ome.tiff --bounds 100 200 612 712 \
  --channel 2 --channel 0 --rename-channels-json renames.json \
  --rename-channels-by index
```

A bare CLI decimal (`0`, `1`, `2`, ...) selects a **zero-based index**. Other
unprefixed values select an **exact, case-sensitive source name**. Explicit
`index:2` and `name:0` disambiguate indices and literally numeric channel names;
noncanonical index spellings such as `index:02` are rejected. Ambiguous duplicate
source names must be selected by index. Multiple selections, including duplicates,
are deliberate and are never sorted or deduplicated. `--named-channel` and
`--rename-channels-json` are mutually exclusive, rather than having a hidden
precedence policy. JSON rename keys use the full original source indices/names,
not newly assigned output positions, and `--rename-channels-by` is required.

A label raster or interleaved RGB image has **one logical channel**, index zero.
You can rename it, but cannot select individual RGB samples or duplicate it as
separate logical channels. Spatial cropping, shape masking, and channel filtering/renaming are
lazy borrowed views; none loads the full slide. Masking changes only pixels
outside the selection boundary to the requested fill value. Any selected channel set applies to **every ROI** in a combined or
shattered product, including OME-Zarr output.

The report's ordered `channel_mapping` records `source_index`, `source_name`,
`output_index`, and `output_name`, including for all-channel exports.
OME-Zarr collections also store this mapping in the crop provenance.

## Shape-aware GeoJSON crops and padding

An OME raster must have rectangular dimensions, but a polygon can control which
**pixels** survive inside that rectangle. By default, `crop --geojson` selects
pixels whose centers lie within the GeoJSON exterior and outside its interior
rings (holes). MultiPolygon parts are unioned, with holes removed **from their
own part only**. Nothing is resampled or blended at the boundary.

```bash
# Mask outside the exact shape, with white background for RGB / H&E.
omeify crop slide.he.ome.tiff -o tumor.ome.tiff --geojson tumor.geojson \
  --shatter by_name

# Force a black background; include a 32px margin around every polygon.
omeify crop slide.ome.tiff -o regions.ome.tiff --geojson regions.geojson \
  --mask-background black --padding 32 --shatter by_index

# Restore the earlier full-bounding-box behavior (no polygon mask).
omeify crop slide.ome.tiff -o context.ome.tiff --geojson regions.geojson \
  --mask-background keep

# Keep an off-slide polygon/margin extent and pad missing source pixels.
omeify crop slide.ome.tiff -o padded.ome.tiff --geojson regions.geojson \
  --padding 32 --pad-outside
```

`--mask-background` accepts `auto` (default), `black`, `white`, and `keep`.
Auto resolves to **255 white** for uint8 RGB, **zero black** for scalar images,
and the declared background ID for categorical labels. Explicit white is the
maximum representable integer value, or literal `1.0` for floating data; arbitrary
float intensities are not display-normalized, so `1.0` may not look white.
White is rejected for categorical labels because it could invent label IDs.
`keep` leaves all pixels within the enclosing rectangle intact. When padding
outside the physical image, that missing region still receives auto background.

`--padding N` extends the output rectangle by N level-zero pixels on every side;
the margin retains source pixels with `keep` and gets the fill value otherwise. By default, an extent
crossing the source image fails. `--clip` trims the output to the source image;
`--pad-outside` preserves the requested extent and fills absent source pixels.
These two policies are mutually exclusive. An entirely off-slide ROI still fails.
The reported crop offset may be negative with `--pad-outside`. A known
physical origin shifts accordingly in memory and in OME-Zarr output.

Shape masking and padding are performed **lazily per writer-requested block**.
Whole-slide masks and intermediate TIFFs are never materialized. The report
records the mask policy, padding, fill value, a SHA-256 digest of the validated
polygon coordinates, the resolved `input_format` and the source `image_type`.
Keep the original GeoJSON or request translated annotations with `--output-geojson`.

## Square crops and local GeoJSON

```bash
omeify crop slide.ome.tiff -o crops/roi.ome.tiff --geojson annotations.geojson \
  --square --padding 512 --mask-background keep --pad-outside \
  --shatter by_index --output-geojson --output-json crops/report.json
```

`--square` works with both `--bounds` and `--geojson`. Omeify rounds the bounds
outward to pixel edges, expands the shorter dimension equally on both sides
(any extra pixel goes right or down), then adds padding. For example, a
600 × 401 pixel envelope gains 99 rows above and 100 below. With 512 pixels
of padding on each side the result is 1624 × 1624. The square is in level-zero
pixels even when X and Y have different physical spacing.

Use `--mask-background keep` for surrounding tissue. The default mask still fills
everything outside the original ROI, including expanded margins. At slide edges,
`--pad-outside` preserves the full canvas. A `--clip` request that would make a
square non-square fails before any images are written.

`--output-geojson` works independently of `--square`. Each output series has
its own coordinate system and gets a separate one-feature FeatureCollection
beside the TIFF or Zarr store. For example, with two ROIs named Tumor,

| Mode | Image | Companion GeoJSON |
|---|---|---|
| Combined | `roi.ome.tiff` | `roi-series-00.geojson`, `roi-series-01.geojson` |
| `by_index` | `roi-01.ome.tiff`, `roi-02.ome.tiff` | `roi-01.geojson`, `roi-02.geojson` |
| `by_name` | `roi-Tumor.ome.tiff` | `roi-Tumor-series-00.geojson`, `roi-Tumor-series-01.geojson` |

Single-series products use the image stem alone. Multi-series suffixes use
the zero-based series within each product. The report records the exact path
in `outputs[i].regions[j].geojson_path`. Each file installs atomically after
its image. A later failure leaves completed files in place. Use a distinct
output stem or directory to avoid collisions with the input GeoJSON.

Each annotation contains only the ROI that defined that crop. Every vertex
is translated by subtracting the final `source_offset_xy`, including negative
offsets. `--bounds` supplies the original rectangle. Holes, multipart structure,
feature IDs and properties are retained. Clipping trims only the raster, so
vertices can remain outside the exported canvas. Source bounding boxes are
dropped. The `omeify` context records the local image size and series for reuse
with `crop`. Review properties for sensitive information before sharing.

```python
from omeify import crop

report = crop(
    "slide.ome.tiff", "crops/roi.ome.tiff", geojson="annotations.geojson",
    square=True, padding=512, mask_background="keep", pad_outside=True,
    shatter="by_index", output_geojson=True,
)
print(report["outputs"][0]["regions"][0]["geojson_path"])
```

## Crop GeoJSON

```bash
omeify crop slide.ome.tiff -o Scratch/regions.ome.tiff --geojson regions.geojson -v
omeify crop slide.ome.tiff -o Scratch/regions.ome.tiff --geojson regions.geojson --shatter by_index
omeify crop slide.ome.tiff -o Scratch/regions.ome.tiff --geojson regions.geojson --shatter by_name
```

Exactly one of `--bounds` or `--geojson` is required. Without `--shatter`,
`-o` / `--output` is the **exact destination filename**, not a directory. One or
many ROIs go into that one file. No extension, index, or other suffix is added. Prefer an explicit `.ome.tif` or `.ome.tiff` filename for viewers.
Crop prints a short completion line by default; progress goes to stderr.
Use `--output-json FILE` to save its full report, `--output-json -` for JSON-only
stdout, or `-vvv` for the diagnostic report. See the
[current report contracts](reports.md).

Supported inputs are a Feature, FeatureCollection, bare Polygon/MultiPolygon,
polygon GeometryCollection, or a Feature array. `--geojson -` reads stdin.
GeoJSON positions are `[x,y]`, with origin at the top left of the full-resolution
image, x rightward, y downward. This is the
[QuPath image-coordinate convention](https://qupath.readthedocs.io/en/stable/docs/advanced/exporting_annotations.html),
**not geographic RFC 7946 longitude/latitude**. Geographic CRS declarations,
3D positions, null geometries, points, and lines are not supported.

Every object becomes one rectangular output raster whose interior pixels are
**masked by the actual polygon geometry**. The enclosure is cropped tightly by
default, or enlarged by `--padding`. Interior holes are filled with background;
disjoint multipart geometries retain separate islands within one raster. A
multipart Feature stays one ROI; a top-level GeometryCollection supplies one ROI
per member. The parser checks finite, closed rings but does not validate every
possible polygon topology or repair self-intersections.

Example:

```json
{
  "type": "FeatureCollection",
  "features": [
    {"type": "Feature", "properties": {"name": "left"},
     "geometry": {"type": "Polygon", "coordinates": [
       [[100,100],[700,100],[700,600],[100,600],[100,100]]
     ]}},
    {"type": "Feature", "properties": {"name": "right"},
     "geometry": {"type": "Polygon", "coordinates": [
       [[900,100],[1500,100],[1500,600],[900,600],[900,100]]
     ]}}
  ]
}
```

With `-o Scratch/regions.ome.tiff`, the default writes **one file** containing
series 0 named `01 - left` and series 1 named `02 - right`. Each ROI remains an
independent image, retaining its own dimensions and pyramid; ROIs are not packed
into a channel stack, stitched into a mosaic, or enclosed in one union rectangle.

**Input order is authoritative.** The first GeoJSON member becomes series 0,
the second becomes series 1, and so on. Names, Feature IDs, `properties.index`,
spatial location, and area do not sort the output. The prefix in a series name
is its **one-based input index**, padded to at least two places, with more digits
when the total ROI count requires them. `properties.name` supplies the label; a bare geometry may carry `name`.
Classification labels are not substituted for names. An unnamed region gets
`NN - ROI`. Duplicate annotation names remain separate, uniquely indexed series.

### Explicit file splitting

`--shatter` takes one required value and writes only the split files, not an
additional combined file:

| Mode | Files for the example above | Contents |
|---|---|---|
| No `--shatter` | `regions.ome.tiff` | All ROIs in input order |
| `--shatter by_index` | `regions-01.ome.tiff`, `regions-02.ome.tiff` | One ROI per file, regardless of names |
| `--shatter by_name` | `regions-left.ome.tiff`, `regions-right.ome.tiff` | One file per name; equal names share a file |

Name grouping compares names after stripping surrounding whitespace. Unnamed
objects receive individual files using their padded input indices. Groups follow
their first occurrence, with members retained in original input order. For example,
`right, left, right` becomes two files: the `right` file contains input ROIs 1 and
3, and the `left` file contains ROI 2. Their series names retain those **global
input indices**, while `output_series` is zero-based within each output file.

A supplied `.ome.tiff`, `.ome.tif`, `.tiff`, or `.tif` extension is preserved;
shatter inserts its suffix immediately before it. With a bare prefix, shatter
adds `.ome.tiff`. Thus `sample.he.ome.tiff` becomes `sample.he-01.ome.tiff`,
not `sample.he.ome.tiff-01.ome.tiff`. No path is derived from a region name except
in explicit `by_name` mode.

Unsafe filename characters become hyphens **only in `by_name` mode**. Distinct
names that collide after sanitization or case folding are rejected, including
collisions with an unnamed object's index. Empty unsafe names or names with more
than 120 UTF-8 bytes after sanitization are rejected too. Omit shatter or select
`by_index` to avoid making filenames depend on those names. Series labels retain
the annotation text rather than the filename slug.

Float geometry bounds round outward: floor the minima, ceil the maxima. By default,
out-of-image bounds fail; `--clip` trims them and `--pad-outside` keeps the intended
canvas with background beyond the source image.
An empty intersection always fails. Every ROI and all destination paths are
preflighted before writing pixels. Overwrite is on by default; `--no-overwrite`
refuses existing entries, including dangling symlinks. Input image/GeoJSON aliases
and colliding output paths are protected. Each file installs atomically, but a
shattered batch is not a multi-file transaction: completed files remain after a
later I/O failure. The default combined file is installed as a single atomic
product. Existing unrelated files, including old shattered outputs, are not deleted.

OME-TIFF stores each ROI label in the standard `Image/@Name` field, including
for single-ROI files. The report records the source series, `source_size`
as `[width, height]`, and `coordinate_system` as `level0_pixels`. Each entry in
`outputs[i].regions` contains the requested and exported bounds, input index,
output series, names and `source_offset_xy`. To map a local point back to the
source, add this offset to its local pixel coordinates. For example, a crop
beginning at `[500, 200]` places local `[7, 9]` at source `[507, 209]`.

### Privacy when sharing crops

ROI names appear in OME series names in **all** shatter modes.
`--shatter by_name` also uses them in filenames. Rename sensitive labels in
the GeoJSON before exporting. Review channel names and pixels separately.
The operation report includes file paths, coordinates and source names.
OME-Zarr crop metadata also includes coordinates, source names and any
selected group path.

See [metadata minimization](../README.md#metadata-minimization-and-miti-alignment).

## Crop 0.20 migration

The new default is deliberately **one requested file**, replacing name-based
file splitting. The `--naming` option and Python `naming=` argument are removed;
no compatibility alias can silently retain the old default. Use
`--shatter by_name` / `shatter="by_name"` for the former name-grouped export or
`--shatter by_index` / `shatter="by_index"` for per-ROI files.

Python's second parameter is now `output_path` rather than `output_base`.
Positional calls still work, but without shatter they write the exact requested
path. Change bare prefixes to complete filenames for combined output.

The current report is `omeify.crop/8`. When reading new TIFF crop reports,
use `outputs[i].regions` and the top-level `channel_mapping` directly.
`outputs[i].write_report.provenance` is null for TIFF crops. Existing files
and reports remain unchanged.

## Python use

```python
from pathlib import Path

from omeify import open_image, OMETiffWriter, crop

with open_image("slide.ome.tiff") as image:
    # Library crop follows read_region's Y0,Y1,X0,X1 ordering, unlike CLI XYXY.
    with image.crop(5000, 7048, 10000, 12048) as roi:
        OMETiffWriter("one-roi.ome.tiff", compression="Deflate").write(roi)

regions = Path("regions.geojson")
report = crop("slide.ome.tiff", "Scratch/regions.ome.tiff", geojson=regions)
# Optional per-ROI files, still using the same writer and source coordinates:
split_report = crop(
    "slide.ome.tiff", "Scratch/split.ome.tiff", geojson=regions, shatter="by_index",
)

# Select and optionally rename without materializing a whole-slide array.
selected_report = crop(
    "slide.ome.tiff", "Scratch/selected.ome.tiff", geojson=regions,
    channels=["DAPI", (2, "CD8a")],
)
# Leave every channel in place and rename just one by original source index.
renamed_report = crop(
    "slide.ome.tiff", "Scratch/renamed.ome.tiff", geojson=regions,
    rename_channels={2: "CD8a"}, rename_channels_by="index",
)
```

`Image.crop` borrows a **rectangle** from the working image. Its default bounds
are nonempty, in-bounds integer pixel edges on that grid. Use
`coordinates="native"` for the original image's pixels or
`coordinates="physical"` for µm from its upper-left edge. See
[spatial views](spatial_views.md) for rounding and level selection. The
file-level `crop(..., geojson=...)` workflow also supports polygon masking.

The cropped Image inherits type, dtype, channels, calibration and the source
RGB ICC for the writer's sRGB conversion. It retains source level numbers
and the mapping back to native pixels through `roi.transform`. Keep the parent
open until the view closes. Stale views cannot reconnect to a later session.

Writers rebuild pyramids from the cropped raster. Keep the transformation
with any annotations you want to map back to the original. The file-level
`crop()` workflow records source offsets in its operation report.

## Focused tests

```bash
python -m pytest -q tests/test_crop.py tests/test_geojson_inspection.py tests/test_report_contracts.py
```

Tests cover lazy crop lifetimes, exact pixel slices, combined/shattered ordering,
literal output filenames, indexed series labels, grouping, path preflight,
polygon masking and padding, channel mappings, and validated report contracts.
Crop readback uses the normal local OME schema dependency and real image codecs.
