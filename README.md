# omeify

**Predictable OME-TIFF and OME-Zarr image I/O for microscopy.**

TIFF readers validate pyramid metadata before exposing reduced resolutions.
Known Bio-Formats copied-resolution tags can be recovered automatically with a
visible `PyramidWarning` when a unique integer pyramid scale is established.
Other unsafe reduced geometry triggers a warning and native-only fallback when
native metadata is valid; explicit excluded-level reads still fail.
`image.levels` and `dataset.levels` list usable resolutions. `omeify inspect` keeps
the complete stored hierarchy and describes the issue and reader action. Use
`omeify convert` to rebuild from native pixels. See
[unsafe TIFF pyramids](docs/image_sources.md#unsafe-tiff-pyramids) for scope and limits.

Omeify is a command-line tool and Python library for **inspecting, converting,
cropping, RGB reconstruction, concatenating, and deliberately modifying** microscopy images. It reads
supported vendor TIFFs, CZI, Philips iSyntax, OME-TIFF, and OME-Zarr, and writes calibrated, pyramidal
**OME-TIFF** or **OME-Zarr** with consistent pixel interpretation, controlled
metadata, and verified construction. OME-TIFF is the default output.

Microscopy metadata can carry loose text in vendor descriptions, scanner fields,
file paths, and annotations, sometimes including patient or specimen identifiers.
Copying it uncritically can propagate that information into later derivatives.
Omeify **rebuilds output metadata from a documented, constrained set of fields**
instead of forwarding arbitrary source descriptions alongside the pixels.
**Controlling this propagation is an essential step in deidentification pipelines**,
but not deidentification on its own: retained channel and ROI names, explicitly
supplied provenance, and image pixels still require review. RGB output uses
a fixed sRGB profile instead of copying the scanner's ICC metadata.

The goal is a dependable home base for images from different instruments and
workflows. Omeify produces documented profiles of open formats, not private
Omeify files: an OME-aware application such as **QuPath** can use a compatible
OME-TIFF without installing Omeify.

[Installation](#installation) · [Quick start](#quick-start) ·
[Commands](#command-line) · [Migration](#migrating-to-031) ·
[Supported inputs](#supported-file-conversions) ·
[OME-TIFF contract](#the-ome-tiff-home-base) ·
[OME-Zarr contract](#the-ome-zarr-home-base) ·
[Metadata and MITI](#metadata-minimization-and-miti-alignment) ·
[Python library](#python-library) · [Spatial views](docs/spatial_views.md) ·
[Charter](CHARTER.md) · [Reference][reference]

## Read an image from a notebook or application

Use `open_image` to read a region of a single observation. The same call
works on supported TIFF, BigTIFF, OME-TIFF, SVS, QPTIFF, CZI, iSyntax, NDPI, NDPIS and
OME-Zarr inputs. Omeify resolves the file format from metadata and the image
type from the selected image. A model that needs RGB can state that directly.

```python
import omeify

with omeify.open_image("slide.svs", require_image_type="rgb") as image:
    print(image.input_format, image.image_type, image.axes, image.shape, image.pixel_size)
    print(image.channel_names)
    patch = image.read_region(0, 128, 0, 256)
```

`describe_source(path)` lists available images without reading pixels.
`open_dataset(path)` gives a viewer one session for navigating levels and
focal planes. Check `image.image_type` for RGB, multichannel or label semantics
and `image.axes` for the array layout. Three separate intensity channels stay
separate. [Image access and format selection](docs/image_sources.md#opening-a-file)
covers selection, calibration and ambiguity.

```bash
omeify inspect slide.qptiff --images --json
omeify convert slide.qptiff -o slide.ome.tif
```

### Choose a physical resolution

```python
import omeify

with omeify.open_image("slide.svs") as image:
    level = image.best_level(pixel_size=omeify.PixelSize(0.75, 0.75, "µm"))
    print(level.index, level.pixel_size)
    patch = image.read_region(0, 128, 0, 256, level=level.index)
```

For a pyramid sampled at 0.25, 0.5 and 1 µm per pixel, this selects 0.5.
Both axes must be at least as fine as requested. The returned patch uses
the stored spacing. See [physical level selection](docs/image_sources.md#choose-a-physical-resolution)
for the selection rules.

### Read at an exact spacing and keep native coordinates

A model that expects 128 µm tiles at 0.5 µm per pixel needs a 256 × 256
working grid per tile. On a calibrated slide, establish the grid once and
use local integer bounds for each tile.

```python
import omeify

with (
    omeify.open_image("slide.ndpi") as image,
    image.resample(pixel_size=omeify.PixelSize(0.5, 0.5, "µm")) as view,
):
    print(view.spatial_shape, view.pixel_size, view.source_level)
    tile = view.read_region(0, 256, 0, 256)
    native_xy = view.transform.points((80, 40), source="local", target="native")
```

Use `image.at_level(2)` to work with a stored overview. Use `crop()` to
restrict the field, and `resample()` for an arbitrary spacing, scale or shape.
These operations return ordinary lazy images. Only requested pixels and
the samples needed to compute them are read. For annotations already in
original pixels, pass `coordinates="native"` to `read_region()` or `crop()`.

### Migrating to 0.31

This release removes the old CLI flag, Python keyword and specialized
selectors. Most callers can omit the format entirely. A workflow that
expects particular pixels should also specify `--require-image-type`
or `require_image_type=` in Python.

| Through 0.30 | From 0.31 |
|---|---|
| `--type FORMAT` | `--input-format FORMAT` |
| Crop `--labels` or `labels=True` | `--image-type label` or `image_type="label"` |
| `input_type=` and `item.input_type` | `input_format=` and `item.input_format` |
| `reader.input_type_description` | `reader.input_format_description` for display, `reader.input_format` for program logic |
| `qptiff_he` | `--input-format qptiff --require-image-type rgb` |
| `qptiff_mif` | `--input-format qptiff --require-image-type multichannel --channel-name-field name` |
| `qptiff_fusion` | `--input-format qptiff --require-image-type multichannel` with automatic channel naming |
| `tiff_rgb` | `--input-format tiff --require-image-type rgb` |
| `scn_he` | `--input-format scn` |
| `indica_mif` | `--input-format indica` |

The plain TIFF reader supports multiple images and reduced levels. Its RGB
check applies to the selected image. Applications that require exactly one
page without SubIFDs can still use `omeify.io.TiffRGBReader`. For QPTIFF,
`name` requires a direct Name field on every channel. The default `auto`
uses Biomarker, then Name, then a generated name. See the
[report fields](docs/reports.md#input-formats-and-image-types-in-031) when updating JSON consumers.

**Migrating to 0.29** · Omit `level` to read or write the current view.
Explicit `level=0` requests the native grid for the retained area.
`image.levels` describes the source pyramid even after cropping. Iterate
over `image.spatial_shape` for the working dimensions. See the
[spatial views guide](docs/spatial_views.md) for physical coordinates,
pixel centers, rounding and a [runnable example](examples/spatial_views.py).

**Migrating to 0.28** · Use `omeify.open_image(path)` for ordinary reads,
`omeify.open_dataset(path)` for navigation and `omeify.describe_source(path)`
for discovery. Format-specific readers now live in `omeify.io`. Change
`from omeify import OMETiffReader` to `from omeify.io import OMETiffReader`
if you need the explicit constructor. Writer imports are unchanged.

## Architecture

```mermaid
flowchart TD
    A["Notebooks and downstream applications"]
    A --> B["describe_source"]
    A --> C["open_image"]
    A --> D["open_dataset"]
    B --> E["Resolve input format"]
    C --> E
    D --> E
    E --> F["TIFF and vendor formats"]
    E --> G["CZI"]
    E --> T["Philips iSyntax"]
    E --> H["OME-Zarr"]
    F --> U["Resolve and check image type"]
    G --> U
    T --> U
    H --> U
    U --> I["Regional pixel access and caching"]
    I --> J["ImageDataset"]
    I --> K["Image"]
    J -->|"Select plane"| K
    K --> L["Stored level, crop or resample"]
    L --> Q["Working image"]
    Q --> R["Spatial transform"]
    Q --> S["Region and channel reads"]
    K --> M["Image writers"]
    Q --> M
    J --> M
    M --> N["OME-TIFF"]
    M --> O["OME-Zarr"]
    N --> P["Verification and reports"]
    O --> P
```

Discovery stops at metadata. Images read requested regions on demand.
For acquisition-specific details see [Hamamatsu slides and sets](docs/ndpi.md),
[Philips iSyntax slides](docs/isyntax.md), [CZI scenes](docs/czi.md) and
[Z/T navigation](docs/z_t_support.md).

## Installation

Omeify requires **Python 3.12 or newer** and **NumPy 2.1 or newer**. A normal
installation includes TIFF, CZI, iSyntax, and OME-Zarr support, including reading Zarr
over HTTP(S).
From this repository checkout:

```bash
python -m pip install .
omeify version
```

The package-index release may lag this checkout; use the revision matching the
API documented here. **0.24.3** is the source compatibility checkpoint for
Python 3.11 and NumPy 1.x; **0.21.0** remains the Python 3.10 checkpoint. Install
this checkout in a fresh environment when an analysis stack still needs those older
numerical dependencies.

For development, install `python -m pip install -e '.[dev]'` and run
`python -m pytest -q`. [Development checks](docs/development.md) documents the
supported environments and independent interoperability tests.

## Command line

Each command has a distinct job:

| Command | Purpose |
|---|---|
| `omeify inspect` | Inspect image metadata or GeoJSON annotations. Check crop bounds against an image without decoding pixels. |
| `omeify convert` | Reconstruct the selected image/series in OME-TIFF or OME-Zarr; preserve its Z/T extent and scalar intensity scale by default. |
| `omeify crop` | Export pixel-coordinate rectangles or GeoJSON regions, optionally selecting/relabeling channels. |
| `omeify append-rgb` | Add an aligned color image to a scalar panel as three more channels in the same image. |
| `omeify extract-rgb` | Reconstruct a real RGB image from three named scalar channels, with explicit bit-depth/background policies. |
| `omeify concat` | Combine selected, optionally renamed **OME-TIFF image series** in a chosen order. |
| `omeify mutate` | Intentionally change floating-point image values or float32 precision, with a report. |
| `omeify version` | Show the package version; `--json` also reports image-I/O dependency versions. |

`convert`, `crop`, `append-rgb`, `extract-rgb`, and `mutate` can write either output format with
`--output-format ome_tiff|ome_zarr`. `concat` writes OME-TIFF only.

OME ROI annotations are **omitted by default** in `convert` and `mutate`, keeping
image products metadata-minimized. To retain linked ROI geometry and plane
assignments, use `--preserve-rois` with **OME-TIFF input and output**:

```bash
omeify convert input.ome.tif -o kept.ome.tif --preserve-rois
omeify mutate float.ome.tif -o kept-float.ome.tif \
  --float32-mantissa-bits 11 --preserve-rois
```

Preservation requires unchanged X/Y/Z/T/C geometry; partial Z/T selections and
ROI-linked external annotations are not supported. The operation refuses unsafe
preservation rather than silently dropping or misplacing annotations. Source ROI
names and geometry may be sensitive. OME-Zarr output has no equivalent ROI
preservation contract in this release; `--preserve-rois` there is rejected.
`inspect` reports ROI, shape and image-reference counts without decoding masks or
listing every ROI by default.

### Quick start

Inspect a slide, turn it into a standardized OME-TIFF, then inspect the output:

```bash
omeify inspect slide.svs
omeify convert slide.svs -o slide.ome.tif --no-overwrite
omeify inspect slide.ome.tif
```

To write OME-Zarr instead, choose the output format explicitly:

```bash
omeify convert slide.ome.tif -o slide.ome.zarr \
  --output-format ome_zarr
```

### Reading imperfect OME-TIFFs

`omeify inspect` shows the original declarations. Use
`omeify inspect fields.ome.tif --images` to list reader-visible images. When
fields are stored as separate series, `convert` selects series 0 by default.
To export a different field, use its zero-based index.

```bash
omeify convert fields.ome.tif --series 2 -o field-2.ome.tif
```

If the header lists surplus single-sample channels and the local TIFF planes
confirm the complete scalar mapping declared by `SizeC`, `SizeZ`, `SizeT` and
`TiffData`, Omeify warns and uses neutral names such as `Channel 1`. It omits
the conflicting channel identities and per-plane acquisition records, including
times and positions. Independent X/Y calibration remains usable. Ambiguous
plane assignments still fail. Converted files undergo the usual output checks.

You can read uncalibrated pixels. If a conversion needs missing X/Y calibration,
supply both measured values in µm per pixel or specify `--pixel-size-unit`.
For example, for a known 0.65 µm square pixel, use the following command.

```bash
omeify convert raw.ome.tif -o calibrated.ome.tif --pixel-size-x 0.65 --pixel-size-y 0.65
```

### Choose a format or require an image type

`--input-format` defaults to `auto`. Use an explicit format to select a
reader when the metadata is ambiguous. Use `--require-image-type` to check
the resolved image before writing. A mismatch fails without reinterpreting
the samples. A three-channel intensity image therefore fails an RGB check.

```bash
omeify convert slide.czi -o slide.ome.tif --require-image-type rgb
omeify convert panel.qptiff -o panel.ome.tif --require-image-type multichannel
omeify convert scan.tif -o scan.ome.tif --input-format tiff
```

`--image-type` remains a separate, explicit interpretation override for
[supported inputs](docs/image_sources.md#how-omeify-resolves-input).
`convert` preserves the source's numerical type and intensity scale.
Lossy output compression and sRGB color conversion can change RGB values.
Existing OME-TIFF and supported OME-Zarr images can also be converted into
a fresh, normalized output.

### Select and rename channels during conversion or mutation

`convert` can export a complete image with only selected logical channels, without
requiring spatial crop bounds. Repeat `--channel SOURCE` to select/reorder by exact
name or zero-based index, and intermix `--named-channel OUTPUT_NAME SOURCE` to
rename an occurrence. The same selectors work with `mutate`, which still requires
an explicit numerical mutation. Omitted selectors retain all channels.

```bash
omeify convert multiplex.ome.tiff -o subset.ome.tiff \
  --channel DAPI --named-channel T_cells CD3 --channel 5

omeify mutate float.ome.tiff -o subset-int.ome.tiff \
  --channel DAPI --channel CD3 --dtype uint16 --range-mode auto
```

Order is exactly the command-line order. `name:0` means a literally numeric
channel name; `index:0` or bare `0` means the first logical channel. Duplicate
source names require indices. `--named-channel` conflicts with the JSON rename
mapping; plain `--channel` can be combined with it (keys refer to the original
source). RGB/labels cannot be split into samples. Both commands also apply the
selection to complete Z/T stacks, streaming selected channels and retaining the
ordinary geometry and output policy. Explicit selection mappings are recorded in
operation reports. `--preserve-rois` rejects any change to channel order/count,
so OME ROI `TheC` references cannot silently move to different markers.

### Z-axis calibration for conversions

If the selected output has **more than one Z section**, `convert` and `mutate`
require either known physical Z spacing from the source or an explicit user
choice. A missing value is **not** silently assumed to be ordinal. The two
supported declarations are:

```bash
# Known physical step. The separate Z unit defaults to µm when omitted.
omeify convert input.zarr --z-spacing-size 500 \
  --z-spacing-unit nm -o calibrated.ome.tiff

# Intentionally index-only Z: preserve all sections, with no physical Z scale.
omeify convert input.zarr --z-spacing-ordinal \
  -o ordinal.ome.tiff
```

`--z-spacing-size` is a deliberate override, even if the source has a physical
spacing. The output canonicalizes known physical spacing to µm; ordinal output
omits `PhysicalSizeZ`/`PhysicalSizeZUnit` in TIFF and the Z-axis physical unit
in Zarr. Both workflows preserve T, C, and all unselected Z sections. Selecting
one Z section needs no Z spacing. `--z-spacing-ordinal` cannot override a source
that already provides usable physical spacing. The operation report records
`input.z_spacing_policy` as `source`, `override`, `ordinal`, or `not_applicable`,
and records the caller's explicit size/unit in `input.z_spacing_override` when
one was supplied.
The Python `convert()`/`mutate()` arguments are `z_spacing_size`,
`z_spacing_unit`, and `z_spacing_ordinal`; the low-level dataset view retains its
existing canonical `z_spacing_um` representation. These flags are not a substitute
for studying an acquisition's actual physical sampling or irregular plane positions.

### Supported file conversions

| Input | `--input-format` | Image representation |
|---|---|---|
| Plain TIFF or BigTIFF | `tiff` | YX, declared CYX or RGB |
| Akoya QPTIFF, including Fusion | `qptiff` | RGB or planar channels |
| Indica Labs/HALO mIF TIFF | `indica` | Planar channels |
| Hamamatsu slide or individual signal | `ndpi` | RGB or one scalar channel |
| Hamamatsu image set | `ndpis` | Ordered scalar channels |
| Aperio SVS | `svs` | RGB |
| [Philips iSyntax](docs/isyntax.md) | `isyntax` | One RGB whole-slide image with native resolutions |
| Leica SCN brightfield | `scn` | RGB |
| OME-TIFF | `ome_tiff` | Scalar, multiplex, RGB, or explicitly interpreted labels |
| ZEISS CZI | `czi` | Selected scene: scalar, multiplex, or RGB; regular Z/T stacks |
| OME-Zarr | `ome_zarr` | Selected scalar, multiplex, RGB, or label image |

Source support is intentionally specific, not a promise to convert every TIFF or
all variations of a vendor format. `--series` selects an image where supported;
for CZI it is the zero-based ordinal of sorted scene IDs. CZI and both OME inputs
accept `--z-index` and `--t-index` to restrict a conversion;
with no Z/T selectors the complete selected series is retained. OME-Zarr also
accepts `--group`. The [Z/T guide](docs/z_t_support.md) describes scopes. See [supported inputs and calibration][supported-inputs]
for the exact rules and the [CZI guide](docs/czi.md) for format-specific limits.
Ordinary `inspect` can describe metadata from layouts that `convert` does not support.

### Convert a plain RGB TIFF

For an ordinary tagged RGB TIFF or BigTIFF, require RGB and save a
calibration report.

```bash
omeify convert slide.tif --require-image-type rgb -o slide.ome.tiff \
  --output-json slide.conversion.json
```

The reader uses standard `XResolution`, `YResolution`, and `ResolutionUnit`
tags. Pixels per inch or centimeter become **µm per pixel** in the output;
X and Y are handled independently. To override that calibration, supply both
axes (the unit defaults to µm):

```bash
omeify convert slide.tif --require-image-type rgb -o slide.ome.tiff \
  --pixel-size-x 0.178364 --pixel-size-y 0.178364
```

Missing, invalid, or unitless TIFF calibration requires an override. The reader
does not infer pixel size from vendor `ImageDescription` text such as `MPP` or
`3dh_PixelSizeX`. The conversion report records the original numeric TIFF tags,
whether calibration came from those tags or an explicit override, and the
effective pixel size in µm.

Use `--series` to select among independent top-level images. Linked reduced
SubIFDs are checked as pyramid candidates. Tiled and stripped RGB storage,
including JPEG-decoded YCbCr, use the shared regional reader. Omeify rebuilds
output pyramids. RGB output uses JPEG by default. Choose
`--compression Deflate` for lossless encoding of the decoded, color-managed
pixels. See [generic TIFF limits and calibration](docs/reference.md#generic-rgb-tiff).

### Inspect annotations before cropping

```bash
omeify inspect regions.geojson
omeify inspect regions.geojson --against slide.ome.tif -d 2
omeify inspect regions.geojson --against slide.ome.tif --square --padding 512 \
  --pad-outside -d 2 --json -o check.json
```

The default summary counts geometry types, names and classifications.
With `--against`, Omeify checks the selected image grid and reports which
crop extents cross the slide edges. It writes the report and exits with
status 1 if the check fails. See [GeoJSON inspection](docs/regions.md#inspect-geojson)
for the Python API, detail levels and limits.

### Crop an image or a set of regions

```bash
# CLI bounds are X0 Y0 X1 Y1, in full-resolution pixels.
omeify crop slide.ome.tif -o one-region.ome.tif --bounds 10000 5000 12048 7048

# QuPath-style pixel-coordinate GeoJSON can describe several regions.
omeify crop slide.ome.tif -o regions.ome.tif --geojson regions.geojson
```

By default, every region becomes a separately named **image series in one
output**; `-o` names that exact output, not a prefix. Use `--shatter by_index` to
write one file per region, or `--shatter by_name` to group regions into files by
name. GeoJSON polygons now mask pixels outside their true shapes, including
holes and disjoint MultiPolygon parts, inside their minimal rectangular raster.
`--mask-background keep` restores the former full-bounding-box behavior.
OME-Zarr collections use the same ordered-region model.

For a square crop per annotation with surrounding tissue and a matching
GeoJSON in local pixel coordinates, use

```bash
omeify crop slide.ome.tif -o crops/roi.ome.tif --geojson regions.geojson \
  --square --padding 512 --mask-background keep --pad-outside \
  --shatter by_index --output-geojson --output-json crops/report.json
```

The first pair is `crops/roi-01.ome.tif` and `crops/roi-01.geojson`.
`--square` expands the shorter side before padding. Use `--mask-background keep`
to retain tissue throughout the square. The [cropping guide](docs/regions.md#square-crops-and-local-geojson)
covers grouped series and mapping points back to the slide.

Select a subset of logical channels, reorder them, or assign new channel names in
one crop without making an intermediate image:

```bash
omeify crop slide.ome.tif -o two-markers.ome.tif --bounds 0 0 2048 2048 \
  --channel DAPI --named-channel CD8a CD8
```

`--channel SOURCE` and `--named-channel OUTPUT_NAME SOURCE` can be intermixed
and repeated in output order. `SOURCE` is an exact channel name or a zero-based
index; use `name:0` for a channel literally named `0`. With no selection flags,
all channels are retained. For renaming without selecting, `crop` also supports
the same `--rename-channels-json` and `--rename-channels-by name|index` options
as `convert`. For a polygon, `--mask-background auto` (the default) writes white
outside RGB/H&E and black outside scalar signals. Use `--mask-background black|white|keep`
explicitly when needed. `--padding N` adds a margin on all sides. `--pad-outside`
allows the crop to extend beyond the scanned image (otherwise use `--clip` to trim).
The crop report records the source series, the selected
Z/T plane, the requested Zarr group (where applicable), and the ordered source
to output channel mapping. Save it with `--output-json FILE` for source
coordinates. OME-TIFF retains ROI series names and omits the crop JSON.
RGB is one indivisible logical channel, not three
separate color planes. See the [cropping guide](docs/regions.md).

### Append registered H&E to a fluorescence panel

Use the registered **color** H&E on the mIF pixel grid. The two images must
have the same width, height and physical pixel sizes. Check the registration
before appending. Omeify reads corresponding tiles without resampling.

```bash
omeify append-rgb panel.ome.tif he.registered.ome.tif -o panel.with-he.ome.tif \
  --output-json panel.with-he.json
omeify extract-rgb panel.with-he.ome.tif -o he.recovered.ome.tif --encoding native
```

The new image keeps the panel dtype and all original level-zero values
and channel names in order. The final three channels are `RED`, `GREEN` and
`BLUE`. Use `--red HE_R --green HE_G --blue HE_B` on both commands to choose
different names. The writer rebuilds the pyramid from the combined image.

Choose the same `--encoding` on both commands. Only the appended colors change.

| Encoding | Where the RGB bytes go | Example for 128 |
|---|---|---|
| `native` (append default) | 0–255, including on uint16 and float32 panels | 128 or 128.0 |
| `uint16` | 0–65535, on panels that can represent the full range | 32896 |
| `unit` | 0–1, on floating-point panels | ≈0.502 |

See the [command reference](docs/reference.md#omeify-append-rgb) for
supported dtypes, color profile handling, and Python examples.

### Recover an RGB image from separate color channels

Some multiplex OME-TIFFs store a displayed RGB image as three independent
`RED`, `GREEN`, `BLUE` scalar channels alongside fluorescence markers. Those
channels are **not** an OME RGB image. `extract-rgb` deliberately assembles
an interleaved uint8 `YXS` image without loading the complete slide:

```bash
omeify extract-rgb multiplex.ome.tiff -o recovered.he.ome.tiff --name "H&E"
# Preview five small samples of the stored byte pattern without writing.
omeify extract-rgb multiplex.ome.tiff --probe
```

The extraction default, `--encoding auto`, expects integer values in 0–255.
For uint16 panels it first checks the three chosen channels. If any sample
exceeds 255 it takes the high byte across the entire image, reversing both
×256 and ×257 expansions. Specify `native` to skip that scan for known
0–255 data, or `high-byte` to force the legacy behavior. On floating-point
panels, specify `unit` or `uint16` explicitly for scaled values.
All-zero RGB triples stay black unless you choose `--background white`.

The output uses **lossless Deflate** and Omeify's automatic RGB SubIFD pyramid
(512-pixel tiles) by default. For smaller, lossy H&E files, select the same
verified JPEG writer used by `convert` directly, without an intermediate TIFF:

```bash
omeify extract-rgb multiplex.ome.tiff -o recovered.he.ome.tiff \
  --background white --compression JPEG --jpeg-quality 90 --jpeg-subsampling 422
```

JPEG is opt-in and changes decoded samples; Deflate remains the default.
The output retains pixel calibration, and the versioned operation report records
the chosen channels, bit-depth mapping and background policy, with JPEG settings
in the nested writer report. Other formats can be selected using `--input-format` and
`--output-format`; OME-Zarr remains lossless. This is a transforming operation,
**not** `convert`.

### Concatenate OME-TIFF series

```bash
omeify concat \
  --series slide.cells.ome.tif 0 \
  --named-series "Nuclei" slide.cells.ome.tif 1 \
  --named-series "Appearance" slide.regions.ome.tif 0 \
  -o slide.combined.ome.tif --no-overwrite
```

`concat` combines **complete OME Images**, not channels or mosaics. The order of
`--series` and `--named-series` arguments is the output order; the indices are
zero-based and output names must be unique. Different dimensions, pixel types,
and physical resolutions are allowed, with each image kept as its own series.
Full-resolution decoded pixels are rewritten with lossless compression; RGB
samples are first mapped to sRGB if the input carries another ICC profile.
Pyramids are rebuilt. The operation does not register or align images.
`concat` currently writes OME-TIFF only.

### Make an intentional numeric change

```bash
# Input must contain supported floating-point pixels.
omeify mutate float-image.ome.tif -o compact.ome.tif \
  --dtype uint16 --range-mode auto \
  --no-overwrite --output-json compact.mutation.json
```

`mutate` also supports deliberate float32 mantissa trimming using
`--float32-mantissa-bits N`. Its integer `auto` mapping may rescale each channel
independently, so it is **not** a neutral conversion or cohort normalization.
Keep these numerical changes separate from ordinary `convert`.
[Mutation options][commands] documents the mappings and precision policy.

### Progress in Python and Jupyter

Pass `verbose=True` to show progress for a single call. For example, after
registering H&E to the panel grid, run this notebook cell.

```python
from omeify import append_rgb

report = append_rgb(
    "panel.ome.tif", "he.registered.ome.tif", "panel.with-he.ome.tif",
    verbose=True,
)
```

The same option works with `convert`, `crop`, `concat`, `mutate`, `extract_rgb`
and the writers' `write` and `write_dataset` methods. It defaults to `False`.
Omeify uses tqdm for notebook or terminal bars and leaves your logging settings
alone. Each bar tracks a stage such as scanning a channel, streaming TIFF tiles
or writing a Zarr level. Wait for the call to return before using the verified
output. The returned report is unchanged.

### Reports and command help

Writing commands use **`-o` / `--output`** for their destination and print a
short completion message by default. Use `-v` for progress, `-vv` for diagnostics,
or `-vvv` for the full report. `--output-json FILE` saves a full structured
report, while `--output-json -` writes JSON-only stdout. `inspect` prints its
report by default; `--json` and `-o` control its representation and destination.

Use `omeify COMMAND --help` for installed options and the [report guide](docs/reports.md)
for the report schemas. TIFF destinations can be replaced after verification by
default; `--no-overwrite` refuses replacement. **OME-Zarr output always requires
a new local directory**, regardless of overwrite flags. Reports can contain
source paths and identifying metadata, so review them before sharing.

## Why use omeify instead of tifffile directly?

Omeify uses [tifffile] for TIFF I/O. Use tifffile directly when you need to
control a TIFF's low-level structure and metadata yourself. Use Omeify when you
want a supported source to follow the same rules for pixel layout, calibration,
channel identity, metadata minimization, pyramids, and safe writing every time.
You need not recreate vendor-specific plane mappings or OME-XML generation in
each analysis script.

Its two output formats remain open standards. The **home base** is a clear,
narrower construction contract, rather than a new format or a requirement to
use an Omeify reader downstream.

## The OME-TIFF home base

**Every OME-TIFF written by Omeify follows these rules.** Pixel values,
compression, and content can differ, but the construction is predictable.

| Aspect | Omeify's output contract |
|---|---|
| Container | Self-contained, little-endian BigTIFF with OME 2016-06 XML. Each export establishes an independent local grid. |
| Image layout | Grayscale (`YX`), multiplex channel stacks (`CYX`), or interleaved RGB (`YXS`). RGB is three samples within one logical channel, not three fluorescence channels. |
| Pixel types | Scalar images support 8-, 16-, and 32-bit signed or unsigned integers and 32- or 64-bit floats. RGB requires `uint8`. |
| Pixel values | `convert` preserves scalar dtype and intensity scale; RGB is mapped to sRGB, which can change color samples. Lossless encoding retains output values; JPEG is lossy. `mutate` makes requested numerical changes. |
| Calibration | X and Y physical pixel sizes are required and stored in **µm**. Multi-Z `convert`/`mutate` additionally require physical Z spacing or an explicit ordinal declaration. No missing measurement is invented. |
| Pyramids | Tiled SubIFDs are rebuilt, not copied from the source. Intensity images default to 2× mean reduction; declared label images use nearest-neighbor reduction. |
| Metadata | Fresh, controlled OME-XML instead of arbitrary vendor descriptions; crop outputs also retain region names and source-image coordinates. |
| Verification | Generated metadata, TIFF organization, canonical ICC bytes, encoding, and sampled pixels are checked before the temporary output replaces the destination. |

By default, reduced-resolution levels are built until the image fits in one
tile. **RGB OME-TIFF** defaults to JPEG quality 90, 4:2:2 chroma sampling, and
512 × 512 tiles. **Grayscale, multiplex, and label images** default to lossless
LZW and 1024 × 1024 tiles. These defaults apply to CLI and Python writers;
explicit settings take precedence. Choose a lossless codec such as
`--compression Deflate` to avoid JPEG loss after sRGB conversion.

The contract governs construction, **not scientific accuracy**. Calibration can
be faithfully recorded without having been correctly measured at acquisition.
See [storage and compression][jpeg-policy] and [verification][verification].

## The OME-Zarr home base

Omeify's canonical OME-Zarr output is **NGFF 0.5 on Zarr v3**. It uses fresh,
allowlisted JSON metadata, calibrated spatial coordinates, 512-pixel spatial
chunks, and lossless Zstd level 3 by default. Pyramids are rebuilt through the
same image model as TIFF. Zarr output is lossless by default even for RGB,
unlike the TIFF JPEG default.

The reader supports selected **OME-Zarr 0.4, 0.5, and 0.6** images, including
local stores and HTTP(S) roots. S3 reads are available with the optional
`omeify[s3]` installation; neither HTTP(S) nor S3 writes are supported. A reader
can select a 2D image or an explicit Z/T plane, but this is not arbitrary scene
registration or a complete implementation of every NGFF spatial relationship.
For 0.6 images with additional spatial context, export requires deliberate
`--intrinsic-only` selection rather than silently dropping that context.

OME-Zarr output is staged, validated, and published as a **new local directory**;
an existing store is never replaced. The writer currently produces unsharded
chunks, although supported sharded input can be read. The
[OME-Zarr guide](docs/ome_zarr.md) has remote examples, coordinate rules,
compatibility boundaries, and the output-version rationale.

## Metadata minimization and MITI alignment

Microscopy files may contain names, paths, specimen identifiers, vendor XML,
and other acquisition metadata that do not belong in every derived image.
Omeify builds **new OME-XML or NGFF JSON** from a controlled set of fields instead
of copying those descriptions wholesale. This limits the paths through which
unreviewed free text can spread into downstream image products, while keeping
metadata needed to interpret the pixels.

Its OME-TIFF minimum-information policy draws on:

[Schapiro D, Yapp C, Sokolov A, et al. **MITI Minimum Information guidelines for highly
multiplexed tissue images.** *Nature Methods.* 2022;19:262-267.
doi:10.1038/s41592-022-01415-4.](https://doi.org/10.1038/s41592-022-01415-4)

MITI covers the broader imaging study, including biospecimen, reagent,
instrument, acquisition, processing, and analysis records. Omeify addresses a
**narrower image-header contract**: retain what is necessary to interpret the
pixels, and leave other experimental records alongside the image rather than
inventing them in the header. This is MITI-guided construction with a deliberate,
explicitly declared ordinal-Z exception, **not a claim of exact compliance with
MITI's published multi-Z calibration requirement or study-wide MITI compliance**.

### What can cross from the source?

| Source information | Omeify policy | Why |
|---|---|---|
| Pixel dtype and raster dimensions | Preserved by `convert` for the selected data | Defines the numeric image being interpreted. |
| Channel names | Read from recognized source fields and optionally renamed | Retains logical channel identities without guessing biomarkers. |
| Physical pixel size | Taken from supported calibration declarations or an explicit override | Required for quantitative spatial interpretation. |
| RGB ICC profile | Interpreted to convert RGB pixels to sRGB, then discarded | Output carries only Omeify's fixed, audited sRGB profile, never source ICC metadata. |
| Vendor descriptions, filenames, scanner fields, dates, user names, unrelated free text | Not copied into generated OME-XML or NGFF JSON | Avoids an uncontrolled metadata passthrough. |
| `Plane/@ExposureTime`, `Plane/@PositionXYZ` | Deliberately omitted | Detector and microscope-stage measurements belong in separate acquisition records. |
| Biospecimen, reagent, acquisition, processing, and analysis metadata | Not inferred or manufactured | Belongs in deliberate accompanying study records. |

### What does Omeify put in OME-TIFF?

This inventory is governed by the [charter amendment process](CHARTER.md#metadata-changes-require-a-charter-amendment).
An export contains the calibrated result. Source coordinates, pyramid filters
and processing history stay outside the default TIFF header. Use
`image.require_aligned(other)` to check matching working YX dimensions and
physical pixel sizes. [Spatial views](docs/spatial_views.md) retain the
mapping back to an open source.

**Migration from 0.31.2.** TIFF readers ignore older private XY, Z/T and
sampling records. Existing pixel data and standard calibration remain readable.
Keep the original source or a separate mapping if you need to place the output
in its parent frame. Reopening TIFF cannot recover those translations.

The generated header is checked against
`omeify/schemas/miti_ome_tiff_header.schema.json`. The minimum includes:

| Header value | Omeify policy | Purpose |
|---|---|---|
| `Image ID`, `Pixels ID` | Generated | Unambiguous internal OME references without copying source IDs. |
| `BigEndian`, `DimensionOrder`, `Interleaved` | Required and storage-checked | Describes the pixel layout. |
| `PhysicalSizeX`, `PhysicalSizeY`, units | Required | Carries physical calibration. |
| `PhysicalSizeZ`, `PhysicalSizeZUnit` | When known or explicitly supplied; both omitted only for declared ordinal multi-Z conversion | Never labels section indices as physical distances. |
| `TimeIncrement`, `TimeIncrementUnit` | When known | Regular T interval; no invented playback rate. |
| `Plane/@DeltaT`, `DeltaTUnit` | Retained when provided, per T/C/Z observation | Captures actual timing, including irregular acquisition. Not required when TimeIncrement suffices. |
| `SizeX`, `SizeY`, `SizeC`, `SizeZ`, `SizeT` | Required | Declares image dimensions. |
| `Type`, `SignificantBits` | Required and sample-checked | Declares pixel representation and precision. |
| Channel `ID`, `Name`, `SamplesPerPixel` | Required | Identifies logical channels and RGB sample grouping. |
| `TiffData IFD`, `PlaneCount` | Required and checked | Maps logical OME planes to stored TIFF directories. |
| `Image/@Name` | Omitted normally; named in multi-series output | Provides intentional series identity without arbitrary source names. |
| Root `UUID` | Generated by default; optional | Supplies a file-level identifier. |
| Root `Creator` | Generated from the Omeify version | Identifies the software constructing the header. |
| Empty `LightPath` | Generated without acquisition claims | Meets the supported OME channel structure without inventing instrument details. |
| Pyramid `MapAnnotation` | Generated when reduced levels exist | Describes the rebuilt resolution hierarchy. |
| ICC profile | A fixed sRGB profile is generated for every RGB image | Source profile data cannot pass into the output. |
| Preserved ROI elements | Only when explicitly requested with `preserve_rois` | Retains selected source ROI geometry and links. |
| Collection provenance | Only when a caller supplies `provenance=` to the multi-series writer | Embeds caller JSON under the existing Omeify provenance namespace. |

Passing the header check establishes these minimum fields, not a privacy
certificate. In particular, **metadata minimization is not deidentification**:
retained channel/ROI names, caller-supplied provenance, source coordinates,
and pixels (including burned-in labels) still need independent review before
sharing. `inspect` exposes original metadata; it does not minimize or rewrite
it. Use `omeify inspect image.ome.tiff --show-miti` to append the actual
curated header fields and values to the regular inspection tree and MITI check.
The [metadata retention and sharing policy](docs/reports.md#metadata-retention-and-sharing)
describes these boundaries for both output formats.

## Python library

The same **Image API** can open files, wrap arrays, or read from external
regional image providers. Images describe their channels, shape, dtype, pixel
size, and pyramid levels; readers return only requested regions rather than
implicitly materializing whole slides.

File-reader caches default to **512 MiB per source session**, filled on demand
and shared across its channels, levels and plane views. Set `cache_bytes=` on
the reader or `open_dataset()` to choose a different allowance, including `0`
to disable retention. Independent readers each have their own budget; this is
not a total RAM limit. See [reader cache budgets](docs/image_sources.md#reader-cache-budgets)
for TIFF/Zarr allocation and parallel-worker examples.

### Write an image, then read a region

This example creates a synthetic multiplex image, saves a calibrated OME-TIFF,
and reads a DAPI patch back. Use a new filename when rerunning because
`overwrite=False` refuses to replace the example output.

```python
from pathlib import Path

import numpy as np
from omeify import MultichannelImage, open_image, OMETiffWriter, PixelSize

path = Path("omeify-demo.ome.tif")
values = np.arange(2 * 256 * 384, dtype=np.uint32).reshape(2, 256, 384)
pixels = (values % 4096).astype(np.uint16)

with MultichannelImage.from_array(
    pixels,
    axes="CYX",
    channel_names=("DAPI", "CD3"),
    pixel_size=PixelSize(0.5, 0.5, "µm"),
) as image:
    report = OMETiffWriter(
        path, compression="Deflate", tile_size=128, overwrite=False,
    ).write(image)

with open_image(path) as image:
    print(image.axes, image.shape, image.channel_names, image.pixel_size)
    dapi_patch = image.get_by_name("DAPI").read_region(0, 128, 0, 128)

np.testing.assert_array_equal(dapi_patch, pixels[0, :128, :128])
```

Image metadata belongs to the **Image**; compression, tiles, and publication
settings belong to the **writer**. Constructors such as `.from_array()` return
unopened images, so use a context manager or explicit `open()` / `close()`.
Regional patches own their returned pixels. Keep parent images open for
the lifetime of borrowed channels and spatial views. `.asarray()` deliberately requests a whole image.

`RGBImage.from_array(...)` and `LabelImage.from_array(...)` represent explicit
RGB and categorical images; three scalar channels are never guessed to be RGB.
`MultichannelImage.from_channels(...)` assembles lazy channel views, and
`image.with_metadata(...)` supplies deliberate calibration or naming changes.
`OMEMultiSeriesWriter` and `OMEZarrCollectionWriter` write named heterogeneous
image collections; callers can implement `ImageSource` to generate only requested
rectangles without building an intermediate TIFF.

[Images and sources][image-sources] describes the shared API, ownership,
coordinates, and external providers. The [Python reference][python-api] and
[Zarr examples](docs/ome_zarr.md#python-access) cover the individual writers.

## Interoperability with QuPath and other applications

OME-TIFF output targets ordinary OME-aware consumers, including **QuPath**,
**Bio-Formats**, and **tifffile**. Omeify's explicit channel mapping, calibrated
tiled planes, and SubIFD pyramids are meant to make images usable outside the
Python library. The receiving application still needs to support the selected
dtype, compression, and image/series layout; no universal viewer certification
is implied. See [QuPath's TIFF guidance][qupath-formats] and the
[OME-TIFF specification][ome-tiff-spec].

**RGB is not an H&E declaration.** QuPath can recognize RGB pixels while
classifying the image as Fluorescence. For known H&E images, choose Brightfield
(H&E) when needed. Omeify does not invent stain identities or acquisition
metadata, and the receiving application's display choice does not alter stored
pixels. Use lossless compression to avoid further RGB changes after sRGB
conversion; the [JPEG policy][jpeg-policy]
documents encoding choices and older-file considerations.

## Reproducibility and verification

Omeify promises **documented construction, explicit transformations, and
recorded checks**, not byte-identical output across runs or versions. TIFF
writers validate generated OME-XML against a local OME XSD and the minimum
header policy, then verify structure, calibration, encoding, and representative
pixels. Zarr writers validate metadata and arrays, check their planned dense
chunk inventory, and decode representative pixels before publication.

Pixel checks are **sampled**, including checks at reduced levels. They are not
an exhaustive pixel audit or proof of correct input interpretation, specimen
quality, or physical microscope calibration. Keep original acquisition data,
processing parameters, reports, and `omeify version --json` with the study.

Both backends work in bounded image regions. Omeify streams native tiles and
their reduced levels into one unpublished BigTIFF without scratch rasters.
TIFF writes are checked before atomic replacement, and Zarr creates a new verified
store without replacing an existing directory. See [verification][verification],
[TIFF I/O and failure behavior][io-behavior], and
[Zarr safe writing](docs/ome_zarr.md#safe-writing-and-verification).

## Scope and further documentation

Ordinary Image writing uses scalar (`YX`), multiplex (`CYX`), and RGB (`YXS`)
observations. Explicit `write_dataset()` and scoped convert/mutate operations
also write regular Z/T stacks; RGB still requires three `uint8` samples.
Registered scenes and multi-file TIFF are not supported. Omeify does **not** perform segmentation, registration, stain
normalization, object measurements, or scientific quality assessment.

For deeper details:

- [Command-line and Python reference][reference]: input formats, mutations,
  storage options, and complete parameter descriptions.
- [OME-Zarr guide](docs/ome_zarr.md): versions, selected planes, remote reads,
  geometry, and compatibility limits.
- [Images and sources][image-sources]: channels, arrays, image providers, and
  API migration.
- [Reports and metadata retention](docs/reports.md): report schemas, output
  behavior, privacy boundaries, and report migrations.
- [Cropping and regions](docs/regions.md): coordinate conventions,
  GeoJSON, polygon masking, and file splitting.
- [Development and release checks](docs/development.md): test environments and
  packaged-wheel verification.

This README describes the current pre-1.0 contracts rather than a promise of
backward compatibility with every earlier release.

## License

Apache License 2.0. See [LICENSE][license].

[tifffile]: https://github.com/cgohlke/tifffile
[qupath-formats]: https://qupath.readthedocs.io/en/stable/docs/intro/formats.html#tiff
[ome-tiff-spec]: https://docs.openmicroscopy.org/ome-model/6.2.2/ome-tiff/specification.html
[reference]: https://github.com/jason-weirather/omeify/blob/main/docs/reference.md
[supported-inputs]: https://github.com/jason-weirather/omeify/blob/main/docs/reference.md#supported-inputs
[commands]: https://github.com/jason-weirather/omeify/blob/main/docs/reference.md#command-line-reference
[python-api]: https://github.com/jason-weirather/omeify/blob/main/docs/reference.md#python-api
[jpeg-policy]: https://github.com/jason-weirather/omeify/blob/main/docs/reference.md#compression-policy
[verification]: https://github.com/jason-weirather/omeify/blob/main/docs/reference.md#validation-and-verification
[io-behavior]: https://github.com/jason-weirather/omeify/blob/main/docs/reference.md#io-scratch-space-and-failure-behavior
[image-sources]: https://github.com/jason-weirather/omeify/blob/main/docs/image_sources.md
[license]: https://github.com/jason-weirather/omeify/blob/main/LICENSE
