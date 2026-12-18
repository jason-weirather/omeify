# Omeify reference

Detailed options, library recipes, and implementation policies for the current
Omeify image contract. Start with the [README](../README.md) for both OME
home bases, quickstarts, the tifffile comparison, and the
[metadata/MITI tables](../README.md#metadata-minimization-and-miti-alignment).
For the common Image interface, regional providers, lifetime rules, and migration,
see [Images and sources](image_sources.md).

[Installation](#installation) · [Supported inputs](#supported-inputs) ·
[Output layout](#canonical-ome-tiff-output) · [CLI](#command-line-reference) ·
[Python API](#python-api) · [Verification](#validation-and-verification) ·
[I/O and failure behavior](#io-scratch-space-and-failure-behavior)

## Z/T source sessions (0.23)

[Z/T source sessions](z_t_support.md) is the reference for `open_dataset()`,
`ImageDataset`, source-axis metadata, immutable plane Images, shared cache,
optional prefetch, explicit stack scopes and `write_dataset()`.
Existing Image methods below remain two-dimensional.

## Installation

Omeify requires **Python 3.12 or newer** and **NumPy 2.1 or newer**.
TIFF, CZI, iSyntax, and Zarr support, including HTTP(S) Zarr reads, are ordinary
dependencies, not separate installation modes. Keep legacy Python 3.11 /
NumPy 1.x environments on the **0.24.3** source revision and Python 3.10 on
**0.21.0**. See
[development and release checks](development.md) for supported test environments.

From a repository checkout:

```bash
python -m pip install .
```

For development:

```bash
python -m pip install -e '.[dev]'
pytest
ruff check .
```

The package is licensed under Apache-2.0. The authoritative package version is the static
`[project].version` value in `pyproject.toml`. Source/editable imports first read the
expected neighboring file after confirming `[project].name == "omeify"`. A wheel
uses installed distribution metadata when that source file is absent; `0+unknown`
means neither authoritative source was available.

## Removed optional interpretation integration

This checkout removes the `intelligence` installation extra, Sheetbend integration,
`inspect -i` / `-q`, `--intelligence-*`, `--visual`, and inspection's `--geojson`
and preview/ROI options. `TiffInspector.summarize_metadata()` and the
`omeify.intelligence`, `omeify.visual_intelligence`, and model-preview helper
modules are removed, together with their response schemas. There are no forwarding
aliases. Ordinary `inspect`, its JSON reports, and `crop --geojson` remain available.
TIFF inspection reports now use `schema_version="4.2"` without an `intelligence`
member; Zarr inspection remains `omeify.zarr_inspect/2`. See [report contracts](reports.md).

## OME-Zarr (0.22)

The [OME-Zarr reference](ome_zarr.md) describes the native reader/writer stack,
all three readable metadata versions, shared command workflows, HTTP(S) access,
Z/T/group selection, coordinate annotations, and the canonical 0.5 output profile.
The TIFF-specific storage reference below continues to apply to TIFF output only.

## Supported inputs

Omeify detects the input format by default. Use `--input-format` or
`input_format=` to select a reader family explicitly. A single family
can support several pixel layouts. The [image guide](image_sources.md#how-omeify-resolves-input)
explains format detection, interpretation overrides and image type checks.
Use `omeify inspect input.tif --images --json` for the unified report.

### Planar multiplex images

| Input | `--input-format` | TIFF output layout | Default TIFF compression |
|---|---|---|---|
| Plain TIFF or BigTIFF | `tiff` | `YX` or declared `CYX` | LZW |
| Akoya planar QPTIFF, including Fusion | `qptiff` | `CYX` planar | LZW |
| Indica Labs/HALO mIF TIFF | `indica` | `CYX` planar | LZW |
| Hamamatsu fluorescence | `ndpi` or `ndpis` | `CYX` planar, uint8 or uint16 | LZW |
| Planar OME-TIFF | `ome_tiff` | `CYX` or `YX` | LZW |
| CZI scalar/multichannel scene | `czi` | `CYX` or `YX`; `TCZYX` or `TZYX` stack | LZW |

Planar output uses one grayscale top-level IFD per physical plane,
`SamplesPerPixel=1`, and `Interleaved=false`. Supported scalar dtypes are `uint8`, `uint16`,
`uint32`, `int8`, `int16`, `int32`, `float32`, and `float64`.

### Brightfield RGB images

| Input | `--input-format` | TIFF output layout | Default TIFF compression |
|---|---|---|---|
| Plain TIFF or BigTIFF | `tiff` | `YXS` interleaved RGB | JPEG |
| Akoya RGB QPTIFF | `qptiff` | `YXS` interleaved RGB | JPEG |
| Hamamatsu brightfield | `ndpi` | `YXS` interleaved RGB | JPEG |
| Aperio SVS | `svs` | `YXS` interleaved RGB | JPEG |
| [Philips iSyntax](isyntax.md) | `isyntax` | `YXS` interleaved RGB | JPEG |
| Leica SCN brightfield | `scn` | `YXS` interleaved RGB | JPEG |
| Interleaved RGB OME-TIFF | `ome_tiff` | `YXS` interleaved RGB | JPEG |
| CZI uint8 RGB scene | `czi` | `YXS` interleaved RGB; `TZYXS` stack | JPEG |

RGB output is restricted to interleaved `uint8` data with three contiguous samples. The OME model
uses `SizeC=3`, one logical `Channel` with `SamplesPerPixel=3`, `Interleaved=true`, and one physical
TIFF plane.

OME-Zarr uses `--input-format ome_zarr` with the same image API, plus explicit `group`,
Z and T selectors. Its output is not TIFF plane storage and uses the
[Zarr profile](ome_zarr.md#canonical-output-profile). The `component` input profile
and `AkoyaComponentTiffReader` are retired without a compatibility alias.

For Hamamatsu, use [NDPI and NDPIS](ndpi.md) to read a single observation.
Multi-focus images require an explicit `--z-index`.

Philips iSyntax exposes the whole-slide image as series 0. Use
`omeify inspect slide.isyntax --detail 2` to examine its storage and inventory
any associated label and macro images. Only the slide is available for reads and export.

CZI uses the same image/dataset interfaces with local scene-relative coordinates.
It is an input format; outputs remain OME-TIFF or OME-Zarr. The [CZI guide](czi.md)
defines scene numbering, calibration, missing-region handling, native RGB dtype
limits, and unsupported acquisitions.

Akoya QPTIFF names come only from direct `Name`/`Biomarker` fields in the
recognized QPI description, with the namespace of that description. For
scalar channels the default `auto` policy prefers `Biomarker`, then `Name`,
then a generated label. Use `--channel-name-field name` or
`--channel-name-field biomarker` to require a particular field.
Unrelated descendant/extension fields are never searched for names. Duplicate
or structured scalar declarations fail instead of selecting the first value.

### Generic RGB TIFF

For RGB conversion from classic TIFF and BigTIFF, the supported layout
has three contiguous `uint8` samples, no alpha/extra samples, and
`Orientation=TOPLEFT` (or an absent orientation tag, whose standard default
is top-left). Photometric RGB and JPEG-compressed YCbCr are supported.
The shared TIFF decoder converts JPEG YCbCr to RGB once. Raw/Deflate
YCbCr and other color spaces are rejected.

Select an independent top-level image with `--series`. Omeify checks linked
reduced SubIFDs for usable pyramid levels. The same reader supports scalar
and declared planar intensity images. `--require-image-type rgb` checks
the selected image and leaves its channel identity as a single logical
`RGB` channel. The image may have any stain.

For applications that specifically require a single top-level page without
SubIFDs, `omeify.io.TiffRGBReader` retains that stricter structural check.

Calibration comes from both positive, finite `XResolution` and `YResolution`
values with an explicitly present physical `ResolutionUnit`:

| TIFF unit code | Automatic calibration for each axis |
|---|---|
| `2` (inch) | `25400 / resolution` µm/pixel |
| `3` (centimeter) | `10000 / resolution` µm/pixel |
| `1`, absent, or invalid | Unknown; conversion requires an explicit override |

The existing TIFF helper rounds derived values to six significant digits.
There is no pixel-size plausibility threshold: these are declared physical
quantities, not proof of a scanner measurement. Unlike inspection's reporting
of TIFF's default inch unit, this reader requires an explicit physical unit
before using resolution tags as calibration. It never parses `MPP` or other
vendor-description values.

```bash
# Read calibration from standard TIFF tags.
omeify convert slide.tif --require-image-type rgb -o slide.ome.tiff

# Override both axes; these values default to µm per pixel.
omeify convert slide.tif --require-image-type rgb -o slide.ome.tiff \
  --pixel-size-x 0.178364 --pixel-size-y 0.178364 \
  --output-json slide.conversion.json
```

An override takes precedence even when TIFF calibration is present; it also
rescues missing or invalid tags. `--pixel-size-unit` can specify another supported
length unit. The shared writer normalizes the result to µm, writes matching TIFF
resolution tags, and rebuilds the pyramid without resampling the base raster
merely to change units. The optional conversion report's
`input_file.calibration` records source selection, original numeric TIFF tags,
and effective µm pixel sizes; see [calibration provenance](reports.md#generic-rgb-tiff-calibration).
The same input can use `--output-format ome_zarr`.

### Reading legacy OME-TIFF SubIFD pyramids

`OMETiffReader` accepts valid third-party OME pyramids without requiring the
extra metadata generated by Omeify's writer. In particular, an older OME-TIFF
may have full-resolution `PhysicalSizeX/Y` and proper TIFF `SubIFDs`, but no
usable TIFF `XResolution/YResolution` for the reduced levels. The OME reader
recovers **only an unambiguous integer scale** from verified, directly linked
reduced IFDs with the same exact reduction factor in X and Y at every level.
Valid explicit per-level pixel sizes take priority; a disagreement disables
ordinary inference. The documented [Bio-Formats copied-resolution compatibility
rule](image_sources.md#bio-formats-copied-resolution-compatibility) is a narrow,
warning-emitting exception for known copied native tags and a uniquely supported
nominal integer hierarchy, including floor/ceiling-rounded sizes.

This is a narrow *reader interpretation*, not retroactive MITI compliance or a
claim that the acquisition's sampling phase has been measured. Inferred levels
have `offset_yx=None`, even though their `downsample_yx` and derived
`pixel_size` may now be available. Programs needing exact correspondence of
pixel centers must examine the data or require explicitly known offsets.
Non-SubIFD and vendor images are unaffected. Nothing is written or
reformatted; writer metadata and verification requirements are unchanged.

### Physical pixel calibration

Both generated output formats require usable X and Y physical pixel sizes.

- Akoya QPTIFF readers use `PixelSizeMicrons` from the QPI description.
- Akoya mIF and Fusion multiplex calibration is checked across every full-resolution channel page.
- Indica mIF uses standard TIFF `XResolution`, `YResolution`, and `ResolutionUnit` tags.
- Generic RGB TIFF uses those same standard TIFF tags, with an explicit inch or
  centimeter unit, unless both X/Y pixel sizes are overridden.
- Hamamatsu NDPI uses TIFF X/Y resolution. NDPIS requires matching member grids.
- Aperio SVS uses `MPP` and warns before falling back to TIFF resolution tags.
- Philips iSyntax uses the whole-slide X and Y scale factors and units in the XML header.
- Leica SCN brightfield uses X/Y TIFF resolution tags, cross-checked against the SCN
  `<view>` physical extent when present. A calibrated `<view>` supplies a fallback
  when standard TIFF calibration is absent; disagreements larger than 1% fail.
- OME-TIFF uses OME physical-size metadata, then falls back to TIFF resolution tags only when
  both OME X and Y calibration values are absent.

For multi-page inputs, calibration present on one page may apply to pages where those tags are
absent. Any other page that explicitly provides usable calibration must agree. Partial OME
physical-size metadata is not combined with TIFF tags; supply an explicit override instead.
OME-XML 2016-06 defines µm as the default unit when a numeric PhysicalSizeX/Y is present
but its corresponding unit attribute is omitted. The reader honors that schema default;
inspection still records the absent source attribute, and Omeify writers emit explicit units.
An absent numeric PhysicalSizeX/Y never gains a value from this rule.

TIFF resolution values are interpreted as pixels per physical unit, converted to micrometers for
inch or centimeter source units, and rounded to six significant digits to avoid carrying rational
encoding noise into OME metadata. This reader normalization is separate from the
inspection consistency check, which uses the original rational tags without that rounding.

At the OME serialization boundary, omeify expresses every supported physical pixel size in
**µm** while preserving the physical quantity. For example, `500 nm`, `0.0005 mm`, and `0.5 µm`
all serialize as `PhysicalSizeX="0.5" PhysicalSizeXUnit="µm"`. Unit aliases such as `um` and
Greek-mu `μm` are normalized to the micro sign spelling `µm`. This is a metadata representation
policy, not a resampling or calibration change. TIFF `XResolution`/`YResolution` remain encoded
independently using the writer's existing centimeter density convention.

When no usable calibration remains, provide an explicit override:

```bash
omeify convert uncalibrated.ome.tif --output calibrated.ome.tif \
  --pixel-size-x 0.5068 \
  --pixel-size-y 0.5068 \
  --pixel-size-unit µm
```

## Canonical OME-TIFF output

### Container and plane layout

Omeify writes little-endian BigTIFF. The generated OME-XML therefore declares
`BigEndian="false"`. Converting a big-endian source changes the byte encoding, not the numeric
sample type or value.

Every full-resolution physical plane is a top-level IFD. Reduced resolutions are tiled SubIFDs
marked as reduced-resolution images. A planar `CYX` image has one physical plane per channel. An
interleaved RGB image has one physical plane containing three samples. Pyramid SubIFDs are not
additional OME planes.

`SignificantBits` normally records the full storage width of the output dtype, such as 8 for
`uint8`, 16 for `uint16`, and 32 for ordinary `float32`. When float32 mantissa precision is
explicitly trimmed, `Type` remains `float` while `SignificantBits` records the IEEE-754 bits left
meaningful by that transform: one sign bit, eight exponent bits, and the requested retained
fraction bits. For example, retaining 11 float32 fraction bits writes `SignificantBits=20` while
providing 12 bits of binary significand precision. The distinction matters: this remains float32
storage with the float32 exponent range; it is not a 20-bit acquisition or a 20-bit integer image.

### Pyramid policy

The writer rebuilds each reduced level from the preceding level.
When `--downsample` is omitted, `convert` chooses the reduction from the
resolved image type.

- RGB and intensity images default to `mean`, a deterministic local 2×
  mean with nearest-even integer rounding. You can also choose `nearest`.
- Categorical labels use `nearest` to preserve label IDs. Explicit
  `--downsample mean` fails on labels because averaging can invent IDs.

For a known integer OME-TIFF mask, declare the categorical interpretation
with `--image-type label`. Use `--require-image-type label` alone to
validate an already identified label image.

```bash
omeify convert objects.ome.tif -o labels.ome.tif --image-type label
```

Automatic pyramid construction continues until the image fits within one output tile. Use
`--pyramid-levels` or the corresponding writer argument to request an exact number of reduced
levels. RGB downsampling is applied independently to all three samples while preserving `YXS`.

When `tile_size` is omitted or `None`, the shared writer chooses **512 × 512 for
RGB** and **1024 × 1024 for scalar, multiplex, and label images**. This applies
to the base and every reduced level, independently for each multi-series image.
An explicit `--tile-size N` / `tile_size=N` overrides automatic selection; in
multi-series output it applies to all series. Lossless RGB still defaults to
512-pixel tiles. Automatic RGB pyramids therefore continue until both dimensions
fit in 512 pixels; explicit pyramid-level counts remain authoritative.

512 is a viewer-oriented compromise, **not an OME-TIFF requirement**. Compared
with smaller tiles it reduces tile records and codec calls for broad reads, while
remaining substantially smaller than 1024-pixel tiles for regional access. It does
not guarantee smaller files or faster access for every workload. The
[OME-TIFF specification][ome-pyramid-spec] recommends tiling large planes without
mandating 512. The pyramid's resolution steps remain 2x; storage tile size is not
a downsampling factor.

[ome-pyramid-spec]: https://docs.openmicroscopy.org/ome-model/6.2.2/ome-tiff/specification.html#sub-resolutions

### Compression policy

Omitted compression (Python `compression=None`) is resolved by the shared
writer from each image's declared type: **JPEG for RGB, lossless LZW otherwise**.
This policy applies to CLI conversion, Python `convert()`, `OMETiffWriter`,
`TemporaryOMETiffWriter`, and every `OMEMultiSeriesWriter` series. It includes
RGB OME-TIFF input, not just SVS and H&E QPTIFF. Three scalar channels are not RGB.

The RGB JPEG defaults are:

- quality `90`
- 4:2:2 chroma sampling, represented to tifffile as `(2, 1)`
- explicit YCbCr JPEG components (`compressionargs={"outcolorspace": "YCBCR", ...}`)
  with TIFF `PhotometricInterpretation=YCbCr` (`6`) and matching sampling tags

4:2:2 preserves the spatial sampling of luma while halving each chroma
component's horizontal sampling. The logical decoded image remains RGB `YXS`
with unchanged dimensions and calibration. JPEG is lossy and does not preserve
exact input samples, including when re-encoding a previously compressed scan.

**Changed in 0.18.3:** generic RGB library writes and RGB OME-TIFF conversions
previously defaulted to LZW; they now use the RGB policy above. Request `LZW`,
`Deflate`, `ZSTD`, or `Uncompressed` explicitly for exact RGB values. Existing
explicit compression, quality, sampling, and tile settings are never replaced.
Label images remain lossless, and scalar JPEG is never chosen automatically.

Available JPEG sampling choices are `444`, `422`, `420`, and `411`. Explicit
`444` keeps all three RGB components at full resolution using true RGB JPEG
and TIFF `PhotometricInterpretation=RGB` (`2`), retaining the color fix. All
subsampled choices use explicit YCbCr with matching TIFF tags. No sampling
request is silently changed. The tile size must satisfy JPEG sampling alignment.

For multi-series output, precedence is **per-series compression override, then
writer compression override, then automatic image-type default**. An explicit
lossy codec for a label series is rejected, not silently replaced. Global report
`options.compression` and `options.tile_size` retain `None` when automatic; each
`series` entry reports its actual compression, tile size, and pyramid shapes.
Single-image/conversion reports record the resolved tile size in `pyramid` and
the effective codec/quality/sampling in `options`.

The ordinary single-image writer permits JPEG only for `uint8` RGB. The multi-series writer also
permits JPEG for explicitly selected non-label `uint8` visualization series. Label series always
require lossless compression.

#### RGB JPEG interoperability

Before 0.18.2, Omeify passed `photometric="rgb"` and `(1, 1)` sampling to
[tifffile][tifffile-jpeg-source] without choosing the JPEG output color space.
That photometric argument describes the input array; tifffile normally encodes
JPEG as YCbCr and writes the corresponding TIFF tag. A YCbCr TIFF with 4:4:4
sampling can select a special correction path in
[Bio-Formats' TIFF parser][bioformats-tiff-source]; its
[JPEG codec][ome-jpeg-source] may then perform a second color conversion after
Java ImageIO has already returned RGB. A white background can become magenta.
This is not normal JPEG quantization or a stain-vector problem.

The shared writer now requests **actual RGB JPEG encoding** for `444`, not a
header-only relabel of YCbCr data. Source arrays and the logical OME channel
model stay RGB. Mean pyramids are still built from uncompressed RGB samples,
then every final base/SubIFD uses the same explicit encoder policy. Lossless
RGB remains TIFF RGB; scalar JPEG previews remain grayscale; label images
remain lossless. RGB pixels are transformed to sRGB (when necessary) before JPEG encoding and
pyramid construction. Quality remains 90 by default, but the RGB encoding can change file
size and lossy quantization relative to the previous YCbCr encoding.

Verification now requires the exact photometric for the selected encoding on
**every base plane and SubIFD**, rather than accepting either RGB or YCbCr.
This checks the storage policy; it is not a general assertion that every viewer
or saved QuPath project will choose the intended biological image type.
[QuPath's image-type selection][qupath-image-type] is a separate user preference
or estimate. Omeify does not infer H&E, fluorescence, illumination, or stain
vectors from a generic RGB array. For known H&E, choose Brightfield (H&E) in
QuPath when necessary. Re-export older affected files from the original source;
upgrading the writer does not alter existing TIFFs.

Run the focused color regressions (small synthetic RGB swatches, all four
sampling choices, public conversion/CLI/single/temporary/multi-series routes):

```bash
python -m pytest -q tests/test_rgb_jpeg.py tests/test_rgb_defaults.py
```

The end-to-end writes require the normal `imagecodecs` and `ome-schema`
dependencies. They check physical tags, independent expected colors, raw JPEG
tile decoding, and Omeify/tifffile reads at every level. Missing required codecs or
the XSD fail the tests; they are not optional integrations and are never replaced
by a substitute validator or codec.

An optional integration test uses the **real Java Bio-Formats OME-TIFF reader**,
including its JPEG decoder, without adding Java to Omeify's runtime dependencies:

```bash
OMEIFY_BIOFORMATS_JAR=/path/to/bioformats_package.jar \
  python -m pytest -q tests/test_rgb_jpeg.py -k bioformats
```

Supply an existing [Bio-Formats package JAR][bioformats-downloads] and Java 11+.
The test does not download software, run QuPath's GUI, or replace Bio-Formats
with a local approximation. Without the environment variable, it is skipped.

[tifffile-jpeg-source]: https://github.com/cgohlke/tifffile/blob/v2026.5.15/tifffile/tifffile.py
[bioformats-tiff-source]: https://github.com/ome/bioformats/blob/develop/components/formats-bsd/src/loci/formats/tiff/TiffParser.java
[ome-jpeg-source]: https://github.com/ome/ome-codecs/blob/master/src/main/java/ome/codecs/JPEGCodec.java
[qupath-image-type]: https://qupath.readthedocs.io/en/stable/docs/starting/first_steps.html#setting-the-image-type
[bioformats-downloads]: https://downloads.openmicroscopy.org/bio-formats/

### UUID, Software tag, and ICC profile

The OME root UUID is generated by default and may be omitted with `--omit-uuid` or
`display_uuid=False`.

The TIFF `Software` tag defaults to `omeify <version>`. Applications using omeify as a Python
library may supply `software=` to identify the product generator. The command line intentionally
does not expose this override. Changing the TIFF Software tag does not change the OME root
`Creator`, which continues to identify the omeify version that generated the OME metadata.

Every RGB image written by Omeify contains one fixed, audited sRGB ICC profile,
with exactly the same bytes in TIFF and Zarr. Source ICC profiles are used only
to transform pixels to sRGB through LittleCMS/Pillow; their binary contents are
never copied. An absent source profile is interpreted as sRGB without changing
samples. Malformed or unsupported profiles fail before publication. A valid
non-sRGB profile changes numerical RGB values even with lossless compression.
Color management is regional, precedes pyramids, and is recorded in the image
or series report. This controls ICC-derived metadata propagation; it does not
inspect pixels for identifying text. See [metadata retention](reports.md#metadata-retention-and-sharing).

## Command-line reference

Omeify uses explicit subcommands:

```text
omeify convert   Normalize a supported source into OME-TIFF or OME-Zarr
omeify concat    Combine explicitly selected OME-TIFF Images into one OME-TIFF
omeify mutate    Create an explicitly pixel-mutated OME-TIFF or OME-Zarr
omeify crop      Export rectangles into an ordered OME image collection
omeify append-rgb   Add registered RGB samples as three scalar channels to a panel
omeify extract-rgb  Recover uint8 interleaved RGB from three scalar color channels
omeify inspect   Inspect images or GeoJSON and check crop extents against an image
omeify version   Show package and dependency versions
```

The former pre-subcommand form is not accepted or forwarded.

`convert` and `mutate` drop embedded source OME ROI annotations by default. The
optional `--preserve-rois` flag copies linked OME 2016-06 ROI objects and their
Z/T/C plane selectors without decoding shape masks, and verifies the output
references before publication. It is supported only for OME-TIFF to OME-TIFF
operations retaining the source X/Y/Z/T/C dimensions. Subsetting planes,
changing format to OME-Zarr, unresolved ROI references, and ROI annotation
references requiring external metadata fail explicitly. A selected image without
ROIs still converts normally. Python uses `preserve_rois=True`. This is explicit
source-metadata retention, not deidentification.

`convert` and `mutate` take one positional `INPUT_PATH` and require an output
file through `--output FILE` or `-o FILE`:

```bash
omeify convert input.ome.tif -o output.ome.tif
omeify mutate input.ome.tif -o output.ome.tif --dtype uint16
```

The former positional destination is no longer accepted. Omitting the output
option is a usage error before image processing begins; `--output-json` cannot
substitute for it. That option remains an optional report destination, separate
from the image product. `inspect` retains its optional `--output` / `-o` report file
and defaults to stdout.

Image-writing commands now default to a short completion line. `-v` enables compact
progress (tqdm on a terminal), `-vv` line-oriented diagnostics, and `-vvv` a full
report unless `--output-json` is supplied. All three commands, including crop,
accept `--output-json FILE` or `--output-json -` for a single JSON stdout document.
`--no-overwrite` protects explicitly named reports too. See [report contracts and
failure semantics](reports.md) for path protection, schema identifiers, and migration.

### `omeify convert`

Akoya mIF QPTIFF:

```bash
omeify convert input.qptiff --output output.ome.tif \
  --require-image-type multichannel --channel-name-field name \
  --compression LZW \
  --tile-size 1024 \
  --downsample mean
```

Akoya Fusion multiplex QPTIFF, preferring `Biomarker` and falling back to `Name`:

```bash
omeify convert fusion.qptiff --output fusion.ome.tif \
  --input-format qptiff \
  --channel-name-field auto
```

Use `--channel-name-field name` or `--channel-name-field biomarker` to require that exact source
field. Both values remain available in the conversion report. Only the selected, optionally
renamed value becomes the minimized OME channel name.

Indica Labs/HALO mIF TIFF:

```bash
omeify convert halo-mif.tif --output halo-mif.ome.tif \
  --input-format indica
```

The Indica reader uses the `<indica>` ImageDescription for channel names and
full-resolution IFD mappings. The writer rebuilds the pyramid.

Select the full-resolution 20× brightfield image at series 1 in a two-image
Leica SCN file.

```bash
omeify convert slide.scn --output slide-20x.ome.tif \
  --input-format scn --series 1 --no-overwrite -v
```

The `scn` reader requires Leica SCN XML. It reads `<collection>/<image>` in
document order and follows the explicit `<dimension ifd=... r=...>` pyramid
mapping for each image. It accepts only a single
8-bit RGB brightfield plane per resolution (Z=0, C=0). Additional channels/Z
planes, label IFDs and fluorescence series are unsupported. Each tissue region
remains separate. The reader accepts JPEG YCbCr input only
through TIFF's JPEG-to-RGB decoder, without a second color conversion or ICC
transform. Source 4:4:4 JPEG does **not** override Omeify's ordinary 4:2:2 JPEG
output default. TIFF output remains quality 90, 4:2:2, 512-pixel tiles, with
rebuilt pyramids; use `--compression Deflate` for lossless output relative to the
decoded source. SCN view offsets and extents, expressed in nanometers, produce
slide-local pixel-center origins when calibrated. The original barcode, device,
acquisition and scanner XML are not copied into generated OME metadata.

Aperio SVS with an explicit JPEG policy:

```bash
omeify convert slide.svs --output slide.ome.tif \
  --jpeg-quality 92 \
  --jpeg-subsampling 444
```

Only the selected image/series is converted. Series 0 is the default. Use
`--series` when inspection shows the desired image elsewhere. Both OME inputs accept `--z-index` and `--t-index`. Zarr additionally accepts
`--group`. `convert` preserves the complete selected series, including Z/T,
when no dimensional selection is supplied. `--z-range` and `--t-range` select
half-open subsets; omitted dimensions retain their full extent. Selecting both
indices explicitly produces an ordinary 2D image. A multi-Z output with no
physical Z sampling requires `--z-spacing-ordinal` or a physical
`--z-spacing-size VALUE [--z-spacing-unit UNIT]`; the unit defaults to µm.
The former `--z-spacing-um` option is removed, not aliased. Known source Z spacing
needs no declaration; an explicit size overrides it. See the [Z/T contract](z_t_support.md)
and [Zarr reading contract](ome_zarr.md#reading-contract) for details.

#### Ordered channel selection (convert and mutate)

Both `convert` and `mutate` accept the same repeatable `--channel SOURCE` and
`--named-channel OUTPUT_NAME SOURCE` flags as `crop`. They may be intermixed
freely, preserving option occurrence order. `SOURCE` is an exact case-sensitive
name or a zero-based index; `name:0` selects a literal numeric channel name.
Selectors refer to original source channels before any JSON renaming.

```bash
omeify convert source.ome.tiff -o selected.ome.tiff \
  --channel DAPI --named-channel CD8a CD8 --channel 3
omeify mutate float.ome.tiff -o compact.ome.tiff \
  --dtype uint16 --channel CD8 --channel DAPI
```

Selection is lazy and applies to all retained Z/T planes. Mutation computes
independent channel mappings from the selected subset, not discarded channels.
Omitting selectors retains all channels. Duplicate name lookup is rejected;
repeated index selections are permitted for scalar images. RGB/labels are one
logical channel, never individual color samples. `--named-channel` and a JSON
rename mapping are mutually exclusive; ordinary `--channel` can use the mapping.
`--preserve-rois` requires original C count and ordering, even when the final
channel count coincidentally matches after reordering. Selection mappings
(`source_index`, `source_name`, `output_index`, `output_name`) are recorded in
`options.channel_mapping` for 2D reports or `input.channel_mapping` for stack
reports. These are not embedded source metadata and still warrant review before
sharing diagnostic reports.

Python `convert(..., channels=["DAPI", (2, "CD8a")])` and
`mutate(..., channels=[1, 0], dtype="uint16")` use exact strings for names,
integer indices, and `(selector, output_name)` pairs for renaming.

#### Channel renaming

Renaming is explicit and has one authoritative key mode.

Name mode interprets JSON keys as normalized source channel names:

```json
{
  "DAPI": "DNA",
  "CD3": "CD3e"
}
```

```bash
omeify convert input.ome.tif --output output.ome.tif \
  --rename-channels-json renames.json \
  --rename-channels-by name
```

Index mode interprets JSON keys as zero-based integer strings:

```json
{
  "0": "DNA",
  "1": "PanCK",
  "2": "CD3"
}
```

```bash
omeify convert input.ome.tif --output output.ome.tif \
  --rename-channels-json renames.json \
  --rename-channels-by index
```

The selected mode is authoritative. A source channel literally named `"0"` remains a name in name
mode. Malformed or mixed mappings fail rather than being guessed.

Common conversion options:

```text
-o, --output PATH          Required TIFF file or NEW Zarr directory
--input-format FORMAT      auto (default) or an explicit input format
--output-format FORMAT     ome_tiff (default) or ome_zarr
--image-type TYPE          Interpret compatible data as rgb, multichannel or label
--require-image-type TYPE  Check that the resolved input has this type
--channel-name-field KEY   Scalar QPTIFF naming policy (auto, name, biomarker)
--series N                 Declared source image/series; default 0
--channel NAME|INDEX       Repeatable channel selection in output order
--named-channel NEW SRC    Select and rename one channel in output order
--group PATH               Zarr image group within the store
--z-index N, --t-index N    Restrict an OME axis; unselected axes stay complete
--z-spacing-size VALUE     Physical step between Z sections (overrides source)
--z-spacing-unit UNIT      Override unit, default µm; requires --z-spacing-size
--z-spacing-ordinal        Declare multi-Z output to be index-only if uncalibrated
--intrinsic-only           Explicitly discard additional Zarr spatial context
--compression NAME         TIFF: JPEG for RGB, LZW otherwise; Zarr: ZSTD
--jpeg-quality N           JPEG quality from 1 through 100; default 90
--jpeg-subsampling MODE    444, 422, 420, or 411; default 422
--tile-size N              TIFF: 512 RGB / 1024 scalar; Zarr: 512
--pyramid-levels N         Exact reduced-level count; automatic when omitted
--downsample METHOD        Defaults to nearest for labels and mean otherwise
--cache-directory PATH     TIFF compatibility directory (no raster scratch)
--workers N                Writer workers (backend-specific encoding/concurrency)
--omit-uuid                TIFF-only omission of optional OME root UUID
--output-json FILE|-        Write the complete report, or JSON-only stdout
-v                         Compact stages and progress
-vv                        Timestamped debug logging and tracebacks
-vvv                       Also print the full report unless --output-json is supplied
```

TIFF JPEG options, cache directories and UUID flags are not Zarr settings.
Explicit incompatible options fail rather than silently being ignored. Zarr
writing requires a new local destination regardless of general TIFF overwrite
permission. [Zarr examples](ome_zarr.md#convert-mutate-crop-and-inspect).

### `omeify concat`

Concatenate any ordered sequence of complete OME-TIFF Images using zero-based
input series indices. These options are repeatable and can alternate without
losing command-line ordering:

```bash
omeify concat \
  --series sample.tissue.ome.tif 0 \
  --named-series "Nuclear segmentation" sample.cells.ome.tif 1 \
  --series sample.regions.ome.tif 2 \
  --named-series "Appearance" sample.regions.ome.tif 3 \
  -o sample.combined.ome.tif --no-overwrite
```

`--series PATH INDEX` retains the existing source OME Image name. An unnamed
series receives `Series <index>`; names must be unique, and
`--named-series NAME PATH INDEX` sets an explicit output name. A series may be
selected multiple times, but each output name must still be distinct. The
command requires at least one selection and one exact `-o` destination path.

All inputs must be supported OME-TIFF Images with X/Y calibration. Different
physical scales, shapes, channel counts, origins and dtypes are allowed. Series
are not rescaled, aligned, registered, stitched, merged into channels, or
reinterpreted as biological objects. Lossless TIFF compression is mandatory for
all series, **including RGB**. `LZW` is the default; `Deflate`, `ZSTD`, and
`Uncompressed` are optional. Previously JPEG-compressed inputs preserve their
*decoded* samples, not the original JPEG bytes. Float32 values and the source
OME `SignificantBits` declaration are preserved without additional rounding.

Source pyramid SubIFDs cannot simply be appended as file bytes while generating
one new valid OME Image/TiffData mapping. Omeify rebuilds them with its existing
bounded, verified writer. Single-channel integer images use nearest-neighbor
pyramids to avoid synthesizing potential label IDs. Other images use mean.
A rebuilt overview can differ from an earlier overview even if the base
pixels are identical. Each output series has its own local coordinate system.

The destination is checked against all input paths, symlinks and hard links;
`--no-overwrite` refuses preexisting outputs, while default TIFF replacement
is atomic after validation. `--tile-size`/`--pyramid-levels`/`--workers` customize construction,
`--output-json FILE|-` exports the existing multi-series report, and `-v`
controls progress. There is no separate runtime or new dependency.

### `omeify mutate`

`mutate` owns explicit pixel-value changes. It never edits the input in place, and exactly one
mutation must be selected:

- `--dtype uint8|uint16` performs the existing float-to-unsigned-integer mutation.
- `--float32-mantissa-bits N` keeps float32 storage but rounds the stored fraction to `N` bits.

Integer dtype mutation scans the source by bounded regions, selects one fixed mapping per
full-resolution channel, and reports the anticipated quantization loss:

```bash
omeify mutate halo-float.tif --output compact.ome.tif \
  --input-format indica \
  --dtype uint16 \
  --range-mode auto \
  --output-json compact.mutation.json
```

Float32 precision mutation is intended for processed floating-point rasters whose computational
precision exceeds the meaningful precision of the measurement. The recommended starting point for
processed Akoya PhenoImager HT data is 11 retained fraction bits:

```bash
omeify mutate halo-float.ome.tif --output halo-float-compact.ome.tif \
  --float32-mantissa-bits 11 \
  --compression LZW \
  --output-json halo-float-compact.mutation.json
```

`--float32-mantissa-bits 11` retains 12 bits of binary significand precision. The output remains
float32 and keeps the float32 exponent range, while lower fraction bits are rounded using nearest,
ties-to-even rounding. Base pixels are precision-trimmed before encoding, rebuilt pyramid levels
are rounded to the same precision, and OME `SignificantBits` is written as 20
(1 sign + 8 exponent + 11 retained fraction bits). This is lossy by design and belongs in `mutate`,
not fidelity-preserving `convert`.

For integer dtype mutation, the three range modes have distinct meanings:

- `auto` first evaluates unit-preserving nearest-integer rounding. It accepts that mapping when the
  rounded range fits and the source has strong integer-lattice evidence or the measured normalized
  RMSE stays within `--auto-max-normalized-rmse`. Otherwise it preserves zero and maps the exact
  observed maximum to the target maximum. No finite source value is clipped.
- `preserve` explicitly applies nearest-integer rounding without rescaling. It fails when the
  rounded range does not fit the requested dtype.
- `full` maps the exact observed minimum and maximum to the full target range. It can represent
  negative values, but it changes the numeric zero and must be selected deliberately.

The mapping is always:

```text
output = clip(rint((source - offset) / quantum), dtype range)
```

`rint` uses nearest-even rounding. The inverse approximation is
`source ≈ output * quantum + offset`.

The integer dtype mutation report records, per channel:

- exact minimum, maximum, zero count, negative count, and non-finite counts
- deterministic percentiles and integer-lattice diagnostics
- exact unit-rounding error and the automatic loss-budget decision
- selected offset and source-units-per-code quantum
- the reason for the selected mapping
- theoretical and sampled error, normalized RMSE, clipping count, and code usage

Automatic per-channel scaling preserves ordering within a channel but changes raw comparability
between independently scaled channels or slides. A cohort that requires common intensity units
should reuse fixed mappings instead of selecting a new automatic mapping per slide.

Important mutation options:

```text
-o, --output FILE               Required destination OME-TIFF file
--dtype TYPE                    Convert to uint8 or uint16; exclusive with mantissa trimming
--float32-mantissa-bits N       Retain N float32 fraction bits; range 0..22
--range-mode MODE               auto, preserve, or full; integer dtype mutation only
--compression NAME              LZW, Deflate, ZSTD, or Uncompressed
--output-json PATH              Write the structured mutation report
```

### `omeify crop`

Crop now writes **one OME-TIFF at the exact `--output` / `-o` path** by default,
with one named series per ROI in GeoJSON input order. Use `--shatter by_index` for
one file per ROI or `--shatter by_name` to group equal names into separate files.
`--naming` was removed in 0.20; Python uses `crop(..., output_path=..., shatter=...)`.
See [cropping and regions](regions.md) for filename rules, indexed
series labels, coordinates, clipping, streaming, provenance, and migration examples.

Channel selection and renaming are available for both TIFF and Zarr outputs:

```bash
omeify crop slide.ome.tiff -o region.ome.tiff --bounds 100 200 612 712 \
  --channel DAPI --named-channel CD8a CD8

omeify crop slide.ome.tiff -o renamed.ome.tiff --bounds 100 200 612 712 \
  --rename-channels-json renames.json --rename-channels-by index
```

The repeatable `--channel SOURCE` and `--named-channel OUTPUT_NAME SOURCE`
flags can be intermixed, preserving CLI occurrence order. Unprefixed decimal
sources are zero-based indices; all other unprefixed sources are exact names.
Use `name:0` or `index:0` to force interpretation. Omit both flags to keep all
channels, even when using the separate rename JSON mapping. Output channel names
and original source indices/names are recorded in the crop report
(`omeify.crop/8`). Only the Zarr crop collection embeds `omeify.crop_provenance/3`.

GeoJSON polygons now mask **pixels outside their exact shape**, including
holes and MultiPolygon gaps, inside the required rectangular OME raster.
`--mask-background auto` uses white RGB and black scalar (the label background ID
for labels), `--mask-background black|white` overrides the fill, and
`--mask-background keep` restores the former unmasked bounding rectangle.
`--square` expands the shorter dimension before `--padding N` adds pixels on all
sides. Use `--pad-outside` to keep a square at the slide edge. `--output-geojson`
writes a translated annotation beside the image for each output series.
The default rejects extents
outside the source; `--clip` trims them, while `--pad-outside` retains those
pixels with background fill. Masked RGB TIFF defaults to lossless Deflate to
avoid JPEG blending at the mask edge unless an explicit codec overrides it.
Masks are evaluated per requested image block, not materialized as entire slides.
The crop report records geometry digests, padding and fill choices.

Python `crop(..., channels=["DAPI", (2, "CD8a")])` uses exact names for strings,
zero-based integers for indices, and `(source, output_name)` pairs for explicit
one-channel renames. Alternatively, `rename_channels={2: "CD8a"}` and
`rename_channels_by="index"` apply the same global mapping as conversion. RGB and
labels each remain one logical channel during cropping.

### `omeify append-rgb`

Pass the scalar panel first and an already registered uint8 RGB image second.
Use the color H&E warped onto the panel's grid. A grayscale alignment signal
or a colored QC overlay cannot supply the original H&E colors.

```bash
omeify append-rgb panel.ome.tif he.registered.ome.tif -o mixed.ome.tif \
  --output-json mixed.append.json
omeify extract-rgb mixed.ome.tif -o he.recovered.ome.tif --encoding native
```

The output is one `CYX` image with the panel's dtype, calibration and original
channels in order, followed by `RED`, `GREEN` and `BLUE`. Use `--red HE_R`,
`--green HE_G` and `--blue HE_B` on both commands to choose different names.
The new names must be distinct and unused. Use `concat` to keep separate images
in a multi-series file.

Choose the same `--encoding` on both commands. The setting affects only
the three color channels. For example, the default stores 127 as 127.0
on a float32 panel, independent of the fluorescence intensity range.

| Encoding | Stored sample for byte `b` | Panel dtype | Recovery |
|---|---|---|---|
| `native` (append default) | `b` (0–255) | uint8, uint16, uint32, int16, int32, float32, float64 | Exact integer in 0–255 |
| `uint16` | `b × 257` (0–65535) | uint16, uint32, int32, float32, float64 | Divide by 257 and round |
| `unit` | `b / 255` (0–1) | float32, float64 | Multiply by 255 and round |

Both inputs need matching Y/X dimensions and physical pixel sizes. When both
origins are known, they must also agree. Check registration separately.
Omeify reads matching regions without resampling.
Select one 2D plane per input. Use `--input-format`, `--series`, `--group`,
`--z-index` and `--t-index` for the panel and `--rgb-input-format`, `--rgb-series`,
`--rgb-group`, `--rgb-z-index` and `--rgb-t-index` for the RGB image.
The writer defaults to lossless LZW for OME-TIFF and Zstd for OME-Zarr.
It rebuilds the pyramid from the combined base image. Use
`--pyramid-levels 0` for base resolution alone.

`append-rgb` uses the decoded RGB samples directly. Scalar channels cannot
carry an RGB ICC profile. The report records `rgb_has_icc_profile`, and
`extract-rgb` treats the recovered samples as sRGB. For a slide with a
different color space, use `convert` with lossless compression to produce
sRGB before appending if you want to preserve the displayed colors.

This Python example stores colors in 0–1 on a float32 panel and recovers
the original 8-bit samples.

```python
from omeify import append_rgb, extract_rgb

colors = dict(red="HE_R", green="HE_G", blue="HE_B", encoding="unit")
report = append_rgb(
    "panel.float32.ome.tif", "he.registered.ome.tif", "mixed.ome.tif", **colors
)
extract_rgb("mixed.ome.tif", "he.recovered.ome.tif", **colors)
```

### `omeify extract-rgb`

Recover a true single-channel OME RGB image (`YXS`, uint8, three interleaved
samples) from `RED`, `GREEN`, and `BLUE` *scalar* source channels. This operation
is separate from `convert` because reducing uint16 to uint8 and replacing
missing-value sentinels deliberately changes values. Three arbitrary scalar
channels are never implicitly treated as RGB.

```bash
omeify extract-rgb mixed.ome.tiff -o recovered.ome.tiff --name "H&E"
omeify extract-rgb mixed.ome.tiff --probe
# Numeric/renamed channels are supported (zero-based indices).
omeify extract-rgb mixed.ome.tiff -o recovered.ome.tiff \
  --red index:4 --green index:5 --blue index:6 --encoding high-byte
# Opt in to treating original black (0,0,0) pixels as white background.
omeify extract-rgb mixed.ome.tiff -o recovered.ome.tiff --background white
```

Channel names are exact and case-sensitive; `--red`, `--green`, and `--blue`
accept source names, plain zero-based numeric indices, or `name:0` for a
literally numeric name. Indices must identify distinct scalar channels.
Use a `multichannel` source with at least three compatible scalar
channels, for example a planar OME-TIFF, CZI, QPTIFF or NDPIS set. Source
channels must already be registered. The command performs no alignment
or color calibration.

The extraction default `--encoding auto` uses `native` for all supported
dtypes except uint16, where it checks just the three selected channels at
base resolution. Any value above 255 selects `high-byte` for the entire
image. Otherwise it uses `native`. On large uint16 panels, specify the
known encoding to skip this extra pass. For float panels with scaled colors,
specify `unit` or `uint16` explicitly. Out-of-range or nonfinite samples
fail validation. `native` also rejects fractional values.

For older uint16 files, `high-byte` takes `value >> 8` and exactly reverses
both ×256 and ×257 expansion. Select it explicitly for dark high-byte data
whose values all fall below 256. `rounded` and `low-byte` are the uint16-only
equivalents of `uint16` and `native`, respectively. `--probe` samples five
small windows and cannot guarantee the encoding.

By default, `--background keep` preserves all-zero source RGB triples as
`(0,0,0)`. Opt-in `--background white` converts only those exact triples to
`(255,255,255)`. This assumes black means missing/background and does not infer
missingness from stains or near-zero intensities. The OME writer assumes sRGB
for the reconstructed samples, generating its canonical
ICC profile; scalar source channels do not supply an RGB color profile.

For OME-TIFF, output defaults to **lossless Deflate** with **automatic pyramids**
and 512-pixel tiles. **Explicit `--compression JPEG`** uses the normal RGB JPEG
writer directly, with quality 90 and 4:2:2 chroma subsampling by default:

```bash
omeify extract-rgb mixed.ome.tiff -o recovered-jpeg.ome.tiff \
  --encoding high-byte --background white --compression JPEG \
  --jpeg-quality 90 --jpeg-subsampling 422
```

JPEG is lossy: pixel values can change in the base image and overviews. It uses
the established JPEG color-space policy and TIFF verification, not an interim
Deflate image or an independent encoder. `--jpeg-quality` accepts 1..100 and
`--jpeg-subsampling` accepts `444|422|420|411`; they affect only TIFF JPEG.
Use `--pyramid-levels 0` to disable pyramids. For OME-Zarr, the image uses
canonical NGFF 0.5, lossless Zstd and a new store directory. JPEG is not
supported for Zarr; explicit TIFF JPEG options with Zarr output are rejected.
`-v` controls progress, and `--output-json FILE|-` exports the validated
`omeify.extract_rgb/2` report including the nested writer verification and
resolved JPEG settings. Source/report output-path safety remains unchanged.

Python API:

```python
from omeify import extract_rgb, probe_rgb

sample = probe_rgb("mixed.ome.tiff")
report = extract_rgb(
    "mixed.ome.tiff", "recovered.ome.tiff",
    encoding="high-byte", name="H&E",  # Keep black by default; lossless Deflate.
)
# Direct JPEG output, with no intermediate Deflate TIFF:
report = extract_rgb(
    "mixed.ome.tiff", "recovered-jpeg.ome.tiff",
    encoding="high-byte", background="white", name="H&E",
    compression="JPEG", jpeg_quality=90, jpeg_subsampling="422",
)
```

### `omeify inspect`

For a [GeoJSON inventory](regions.md#inspect-geojson), pass the annotation file
as the positional input. Use `omeify inspect annotations.geojson --against slide.svs -d 2`
to check crop extents. The GeoJSON report uses `omeify.geojson_inspect/1`.
The following examples and detail levels apply to TIFF.

Ordinary inspection reads TIFF directories and metadata without materializing the complete raster. It works
for any TIFF layout understood by tifffile, not only conversion inputs.

```bash
omeify inspect image.tif
omeify inspect image.tif --detail 2
omeify inspect image.tif --detail 3 --max-text-length 500
omeify inspect image.tif --json --output inspection.json
omeify inspect image.ome.tif --show-miti
```

`--show-miti` appends a table of the actual curated OME header fields to the
ordinary text tree, which already shows the MITI header profile PASS/FAIL.
It reports absent optional fields explicitly and shows at most 32 individual
per-plane `DeltaT` values before indicating how many more exist. The normal
`--detail 3` dump can show all original Plane elements. This mode performs no
raster reads, does not expand the JSON report schema, and requires OME-TIFF
text inspection: it rejects Zarr and `--json`.
A foreign OME header may contain additional acquisition metadata; the table
shows the selected allowlist, not a claim that everything was preserved by
conversion. Inspecting an unconverted source is not itself minimization.

Detail levels are cumulative:

```text
0  file and series summaries
1  pyramid levels plus OME image, dimension, channel, and calibration metadata
2  TIFF pages and lightweight frames
3  TIFF tags and parsed XML or text ImageDescription values
```

The JSON representation is defined by:

```text
omeify/schemas/tiff_inspection.schema.json
```

Inspection summarizes top-level OME ROI counts, contained shape counts, and
Image ROIRef counts, without decoding pixels or expanding per-ROI paths. The
MITI additional-metadata list is bounded to 64 distinct paths plus a truncation
count; unexpected non-ROI metadata remains visible. The normal report's
`ome.rois` object records `count`, `shapes` and `image_references`.

Inspection reports TIFF-tag-derived and OME-declared calibration separately. For OME-TIFF,
channel names, dimensions, dimension order, and OME physical sizes are parsed from OME-XML rather
than guessed from TIFF pages. Series metadata is associated through local `TiffData` ranges and
full-resolution geometry, not an assumption that TIFF series and OME Image indices coincide.
Ambiguous or incomplete associations remain unassigned. Readers use this same association and
refuse an unassigned selected series rather than guessing channel identities or calibration.
Metadata-only OME Images do not occupy TIFF-series positions; `series_names` follows TIFF-series
order. Reader-owned opens do not follow external OME companion-file references. Inspection also
reports the bundled MITI-header assessment and additional OME metadata outside omeify's minimized vocabulary.

#### Stored and usable pyramid levels

Inspection describes the levels stored in the file, including reduced levels that
ordinary readers reject. A successful inspection can therefore report a broken
pyramid. It does not silently replace the stored description with the reader's
fallback view, and a pyramid finding alone does not make `inspect` exit with an
error.

Each series includes a structured pyramid assessment in JSON and a short summary
in text, including at detail 0. It reports the number of stored levels, the levels
usable by normal reads, the reasons for any rejection, and the resulting reader
action. At detail 1 and above, the usual level listings retain the original stored
indices, dimensions and storage metadata.

A reduced level whose calibration contradicts its full-image pyramid geometry is
unsafe for physical-coordinate use. Except for the documented Bio-Formats
compatibility recovery, if native-resolution pixels and their mapping are
independently valid, ordinary readers warn and expose only level zero. Recoverable
Bio-Formats pyramids are marked `recovered` with the written and effective
sampling evidence and retain their usable reduced levels. An
explicit request for an excluded reduced level fails: native pixels cannot be
silently returned in place of a differently sized coordinate grid. The stored
pyramid remains unchanged. `omeify convert` can build a replacement pyramid from
native pixels; no separate repair operation is required.

Missing calibration and contradictory calibration are different findings. A
nonpyramidal image is valid and does not need a missing-pyramid warning. Unknown
sampling or alignment phase remains unknown unless supported metadata or the
existing exact SubIFD inference establishes it. The writer-specific recovery can
establish nominal scale, not phase. Rounded dimension ratios are useful for
checking possible declared or inferred integer sampling; they are not exact
sampling transforms. Metadata checks do not verify every compressed pixel block or certify
microscope calibration accuracy.

#### Deterministic calibration agreement

Every inspection, including detail 0, compares **full-resolution
X/Y** calibration where a local OME Image can be mapped unambiguously to the series' physical
IFDs. The result is stored in `report["calibration"]`, defined by the packaged
`omeify/schemas/calibration.schema.json` contract (version 1.0), and rendered under each series.

TIFF `XResolution` and `YResolution` are **pixels per length**; OME `PhysicalSizeX` and
`PhysicalSizeY` are **length per pixel**. TIFF's centimeter encoding and OME's µm encoding are
compatible: 20,000 pixels/cm equals 0.5 µm/pixel. Omeify writes TIFF
`ResolutionUnit=CENTIMETER` while canonicalizing OME `PhysicalSizeX`/`PhysicalSizeY` to explicit
`µm`. The different unit spellings describe the same physical calibration and are checked after
conversion to a common unit.

The check converts both axes independently to µm/pixel using original TIFF rational values.
Its documented tolerance is **1e-5 relative (10 parts per million), with zero absolute tolerance**:
`abs(a - b) <= 1e-5 * max(abs(a), abs(b))`. This accommodates the existing six-significant-digit
source normalization; it is not an estimate of microscope measurement uncertainty.

| Result | Meaning |
|---|---|
| `consistent` | Every checked base-plane X/Y value agrees and all base-plane entries were checked. |
| `mismatch` | At least one comparable X or Y value differs beyond the numerical tolerance. It does not decide which declaration is correct. |
| `partial` | Some comparisons agree, but other values or entries cannot be compared. |
| `not_comparable` | There is no usable comparison, for example no OME header, missing/nonphysical units, or an ambiguous mapping. It does **not** mean the image is uncalibrated. |

The check reads real IFDs behind lightweight frames rather than inheriting their keyframe's
calibration. It does not fill missing values from another axis or page. An absent TIFF
`ResolutionUnit` uses TIFF's **inch** default and is flagged as defaulted; explicit unit 1 gives
no absolute scale. Absent physical-size units in OME **2016-06** use its **µm** default and are
flagged too. This does not add missing attributes to the source or make omeify's explicit-unit
MITI-header requirement pass. Unknown units remain non-comparable.

This is deliberately a base-plane check. SubIFDs have different sampling scales and are never
compared directly against base OME sizes. It does not infer a resampling factor for arbitrary
third-party pyramids from rounded dimensions. The shared writer independently verifies its
known base and `2**level` pyramid scales against the intended pixel size before atomic install,
including odd-sized images. Internal agreement cannot prove the original acquisition calibration
was correct.

Inspection bounds this check to **4,096 base-plane entries per file**, not per series, and an
**8,388,608-character OME-XML limit** (bytes for byte-valued XML). The report retains page counts, skipped comparisons,
original rational values, normalized lengths, unit-default flags, mapping reasons, per-axis
relative differences, and scan-limit flags. Incomplete coverage never becomes `consistent`.
Unresolved companion UUIDs are not followed or matched by filename. These checks do not perform
full OME mapping validation, read raster pixels, edit images, or change inspection's exit status:
a valid diagnostic report can describe a mismatch. Writer verification, in contrast, rejects a
mismatch before installing the output.

> **Inspection is not deidentification.** Text and JSON reports may contain source paths,
> filenames, TIFF tags, vendor XML, scanner fields, or other identifying values. Review them before
> sharing.

XML comments and processing instructions are retained as diagnostic nodes without being mistaken
for OME model elements. Ordinary text rendering escapes terminal/control and bidirectional
formatting characters while preserving scientific Unicode such as µm. JSON retains the original
source strings; display escaping is not deidentification.

### `omeify version`

```bash
omeify version
omeify version --json
```

The JSON form includes the Python, tifffile, imagecodecs, NumPy, Click, lxml, jsonschema, and
`ome-schema` versions.

## Python API

### Conversion

```python
from omeify import convert

report = convert(
    "input.qptiff",
    "output.ome.tif",
    require_image_type="multichannel",
    channel_name_field="name",
    rename_channels={"FITC": "PanCK"},
    rename_channels_by="name",
    compression="LZW",
    tile_size=1024,
)
print(report["options"]["input_format"])   # qptiff
print(report["input_file"]["image_type"])  # multichannel
```

Python index mappings use integer keys:

```python
report = convert(
    "fusion.qptiff",
    "fusion.ome.tif",
    input_format="qptiff",
    channel_name_field="auto",
    rename_channels={0: "DNA"},
    rename_channels_by="index",
)
```

Writer APIs receive final ordered channel names and do not accept rename mappings. Source naming
policy remains separate from OME serialization.

### Mutation

Integer dtype mutation:

```python
from omeify import mutate

report = mutate(
    "source.ome.tif",
    "compact.ome.tif",
    input_format="ome_tiff",
    dtype="uint16",
    range_mode="auto",
)

for channel in report["dtype_mutation"]["channels"]:
    print(channel["channel_name"], channel["mapping"])
```

Float32 precision mutation:

```python
report = mutate(
    "source.ome.tif",
    "compact-float.ome.tif",
    input_format="ome_tiff",
    float32_mantissa_bits=11,
    compression="LZW",
)

print(report["float_precision_mutation"])
```

### Ordered OME-TIFF concatenation

```python
from omeify import ConcatSeries, concat

report = concat([
    ConcatSeries("slide.cells.ome.tif", 1),
    ConcatSeries("slide.regions.ome.tif", 2, "Appearance field"),
    ConcatSeries("slide.regions.ome.tif", 3),
], "slide.combined.ome.tif", overwrite=False)
```

The shared `OMEMultiSeriesWriter` reads each selected image regionally; the
sources stay open until the verified write completes. `OMEImageSeries` also
accepts `significant_bits=N` for metadata-only retention when an image's
actual float32 samples already have the stated precision. This does **not**
quantize pixels. `concat` copies the selected input OME `SignificantBits` value
without automatically applying a new mantissa transform.

### Inspection

```python
from omeify import TiffInspector

inspector = TiffInspector("image.ome.tif", detail=2)
print(inspector.render_text())
inspection_json = inspector.to_json()
assert inspector.validation_errors() == ()
```

The report describes stored structure, metadata, and deterministic calibration
checks without reading raster pixels. `ZarrInspector` exposes the same report,
rendering, and validation methods for OME-Zarr metadata.

### Pixel size

`PixelSize` is the immutable calibration value shared by readers, writers, and conversion profiles:

```python
from omeify import PixelSize

pixel_size = PixelSize(0.5068, 0.5068, "µm")
assert pixel_size.to_tuple() == (0.5068, 0.5068, "µm")
assert PixelSize.from_tuple(pixel_size.to_tuple()) == pixel_size

level_one_size = pixel_size.scaled(2)
nanometers = pixel_size.converted_to("nm")
```

The value object does not impose a micrometer-only policy: callers may construct and convert
`PixelSize` values in any supported physical-length unit. OME serialization is the policy boundary
and converts that quantity to canonical `µm`; readers return `None` only when no usable calibration
is available.

### Images and pixel sources

[Images and sources](image_sources.md) is the canonical guide to the common
Image API: arrays, file readers, regional providers, channels, calibration,
metadata views, and lifetime. The [0.17 migration table](image_sources.md#8-migration-from-017)
lists removed interfaces; there is no parallel compatibility API.

### Spatial views (0.29)

Keep [level selection, sampling and coordinate conversion](spatial_views.md)
on the open Image. `open_image()` chooses the observation. `image.at_level(n)`
selects a stored grid, `image.resample(pixel_size=target)` requests a new grid
and `image.crop(y0, y1, x0, x1)` restricts its extent. Each returns an
unopened, borrowed Image.

`image.spatial_shape` describes the current height and width. `image.levels`
retains the source pyramid. `image.transform` is an immutable
`omeify.SpatialTransform` for points, pixel indices and bounds. See the
[runnable example](../examples/spatial_views.py).

### Readers and lazy channels

Start with `omeify.open_image(path)` in a context manager. Pass
`require_image_type="rgb"` if your application needs RGB from any supported
file format. Read `image.input_format` and `image.image_type` to see the
resolved format and interpretation. Use
`image.best_level(pixel_size=target)` for [physical resolution selection](image_sources.md#choose-a-physical-resolution).
For explicit format constructors import from `omeify.io` as of 0.28.
Use `omeify.io.QPTiffReader` for a QPTIFF series of either pixel layout.
The available classes include `PlainTiffReader`, `QPTiffReader`,
`AkoyaMIFQPTiffReader`, `AkoyaFusionQPTiffReader`, `AkoyaHEQPTiffReader`,
`AperioSVSReader`, `NDPIReader`, `NDPISReader`, `CZIReader`, `IsyntaxReader`,
`LeicaSCNHEReader`, `IndicaMIFTiffReader`, `TiffRGBReader`,
`OMETiffReader`, `OMETiffLabelReader`,
`OMEZarrReader`, and `OMEZarrLabelReader`.

The [reading example](image_sources.md#1-read-select-channels-and-write) covers
channel lookup, regional reads, and lazy channel assembly. The
[coordinate contract](image_sources.md#5-coordinates-channels-and-levels) defines
logical RGB channels and level calibration. `reader.series_name` and
`reader.series_names` follow TIFF-series order or Zarr's declared image order;
`native_axes` and `native_shape` describe source storage. `reader.inspect()` supplies
backend-specific diagnostics, including Zarr's bounded discovery context, while
`print(reader)` is a compact image summary. QPTIFF source `Name` and
`Biomarker` remain in each channel's `source_metadata`.

### Single-image writing and metadata

Use `OMETiffWriter(path, ...).write(image)` with an open Image to write its
working grid. Supply `level=N` to select source level N for the same region.
Writing remains regional and rebuilds pyramids. Image metadata belongs to the
Image, storage settings to the writer.
See [array construction](image_sources.md#2-arrays-from-notebooks-and-other-libraries)
and [metadata/writing policy](image_sources.md#6-metadata-changes-and-writing-policy)
for complete examples. Automatic storage is defined under
[compression](#compression-policy) and [pyramids](#pyramid-policy).

Explicit `float32_mantissa_bits=N` rounds the base and rebuilt levels while
retaining float32 storage and exponent range. NaN/infinity payloads and signed
zeros retain the existing fidelity policy; finite overflow raises. Prefer
[`mutate()`](#mutation) for a user-facing numeric transformation and its report.

### Heterogeneous and temporary products

Single-image and multi-series output are distinct products, not synonyms. Each
multi-series entry names one open Image, with an optional per-series compression,
downsampling policy, or selected level.

```python
import numpy as np
from omeify import LabelImage, OMEImageSeries, OMEMultiSeriesWriter, PixelSize, RGBImage

size = PixelSize(0.5, 0.5, "µm")
rgb = np.zeros((512, 768, 3), dtype=np.uint8)
labels = np.zeros((512, 768), dtype=np.uint32)
with (
    RGBImage.from_array(rgb, pixel_size=size) as brightfield,
    LabelImage.from_array(labels, pixel_size=size) as objects,
):
    report = OMEMultiSeriesWriter(
        "products.ome.tif", compression="Deflate", overwrite=False,
    ).write((
        OMEImageSeries("H&E", brightfield),
        OMEImageSeries("Objects", objects),
    ), provenance={"schema": "example.provenance/1", "parameters": {"seed": 7}})
```

`OMEImageSeries(name, image)` is the only series-construction API. Keep all images
open through the write. Series names must be unique. Optional provenance is
canonical finite JSON stored in a namespaced MapAnnotation and linked from every
OME Image. Per-series JPEG remains restricted to non-label uint8 visualization
products; source type and dtype are never changed implicitly.

`TemporaryOMETiffWriter` has a distinct responsibility: temporary-path lifetime.
It delegates encoding to the same ordinary writer.

See the [temporary-writer example](image_sources.md#6-metadata-changes-and-writing-policy)
for context-managed use. The path is removed on context exit; consume it inside
the context.

### Mocktome and external image providers

The [Mocktome example](image_sources.md#3-current-mocktome-outputs-mif-he-and-oracle-labels)
wraps existing eager arrays; it does not make the simulator lazy. The
[regional-provider example](image_sources.md#4-implementing-a-genuinely-regional-provider)
shows the `ImageSource` contract. Runnable versions live in
[`examples/mocktome_io.py`](../examples/mocktome_io.py) and
[`examples/image_sources.py`](../examples/image_sources.py). Mocktome remains a
separate, optional installation; providers own rendering, halos, and scientific truth.

## Writer architecture

Omeify exposes two public writer contracts because they describe different products:

- `OMETiffWriter` accepts one open Image.
- `OMEMultiSeriesWriter` accepts an ordered collection of named, potentially heterogeneous Images.

They are not separate implementations. Both normalize their public inputs into the same internal
prepared-image model and use one shared writer engine for:

1. source-plane validation
2. compression normalization and JPEG alignment checks
3. image-type-specific lossy-compression policy enforcement
4. pyramid shape planning
5. grouped native reads and bounded incremental pyramid reduction
6. tiled BigTIFF base and SubIFD encoding
7. common container, storage, decoding, and lossless spot-value verification
8. cleanup of partial output on failure
9. atomic installation of the verified output

The public writers differ only where their contracts require it: input modeling, generated OME
metadata, allowed lossy series, multi-image provenance, and the shape of the returned report. This
keeps TIFF construction behavior centralized while preserving clear public APIs for genuinely
different outputs.

## Metadata minimization and MITI alignment

The [README metadata tables](../README.md#metadata-minimization-and-miti-alignment)
define which source information can cross into the generated header, which fields
Omeify requires or generates, and why. That is an image-header profile, not a
certification of dataset-level MITI completeness or deidentification.

## Validation and verification

The following checks describe TIFF output. The [Zarr verification contract](ome_zarr.md#safe-writing-and-verification)
covers Zarr arrays, metadata and staged-directory publication.

Before a temporary TIFF replaces the destination, omeify checks:

- OME 2016-06 XML schema validity using a local schema
- the bundled MITI-aligned header profile
- BigTIFF identity and TIFF/OME byte-order agreement
- dtype and `SignificantBits`
- channel and `SamplesPerPixel` organization
- `TiffData` physical-plane mapping
- output axes, full-resolution shape, and top-level IFD count
- exact resolved tile dimensions, compression, SubIFDs, and reduced-resolution flags
- rebuilt pyramid dimensions and linked pyramid annotations
- re-read OME physical pixel sizes against the intended X/Y calibration, with explicit units
- re-read TIFF resolution/unit tags on every base and SubIFD plane against the intended calibration
  and the writer's known `2**level` sampling scale, including odd-sized pyramids
- exact canonical sRGB profile bytes in every RGB base plane and SubIFD
- representative-pixel decoding at the base and every pyramid level, including lossy output
- bitwise representative full-resolution values for lossless output, after byte-order normalization
- representative lossless pyramid values against downsampling of the preceding decoded level
- caller-supplied multi-series provenance and annotation links

Successful single- and multi-series writer reports add `ome_physical_sizes_match_specs`,
`tiff_calibration_matches_specs`, `pyramid_calibration_matches_specs`,
`calibration_ifds_checked`, and `calibration_relative_tolerance` to their verification section.
The calibration readback checks do not require any additional raster scan.

Both writer reports also include `verification.pixel_verification` (version 1.0), which records
`mode="sampled"`, decoded and compared point counts, checked plane/level counts, and comparison
policies. The deterministic sample is top-left, center, and bottom-right, deduplicated for tiny
planes. These checks are not exhaustive and do not certify unsampled pixels. Base comparisons
include NaN payloads and signed zeros; nearest-neighbor pyramid comparisons are also bitwise.
Mean-pyramid comparisons use numerical equality with NaNs equal at matching positions because
arithmetic does not promise preservation of NaN payloads. JPEG levels are decoded but not value-
compared against the preceding JPEG level, which is not their original uncompressed reference.
The source reader is not an independent oracle; regression tests additionally compare complete
small rasters against independently constructed arrays. No file checksums or full-slide
verification scans are added.

Float64 mean downsampling retries only overflowing groups of finite contributors using binary
scaling before summation. Ordinary means retain their existing arithmetic; NaNs and infinities
in source groups retain IEEE arithmetic behavior rather than being silently repaired.

The conversion report keeps OME schema validity, MITI-header validity, and binary-output
verification as distinct structured sections.

## I/O, scratch space, and failure behavior

This section describes TIFF writing and decoding. [Zarr storage and remote access](ome_zarr.md#remote-access)
have separate cache, staging and no-replace publication rules.

Full-resolution sources are read through bounded strips or tiles. ICC transforms
operate on RGB regions with a compiled LittleCMS transform, never by materializing
a whole-slide RGB array. Omeify does not materialize a
whole slide merely to convert or write it.

The engine visits spatial quadrants together, reducing each tile into its
parent before discarding the pixels. Means and nearest-neighbor sampling
use only valid pixels, before any JPEG encoding. Native and reduced payloads
can be physically interleaved. Standard IFDs, SubIFDs and row-major tile
indexes retain logical channel and resolution order. The writer reopens and
checks every tile offset and byte count, then verifies decoded samples.

One construction traversal covers each native plane. Wide 2D images can be
split into channel groups. The 64 MiB grouping target covers tile pixels for
active levels and read-ahead, with one plane as the minimum. It excludes source
reads, returned copies, codec and reduction buffers, queued encoding tasks and
TIFF metadata. Active index tables use 16 bytes per tile in the current group,
plus tifffile's own metadata. This is not a process memory limit. Dataset
stacks stream one physical plane at a time. Verification can reread samples.

There are no temporary native or reduced raster files. TIFF still accepts
`cache_directory=` and `--cache-directory` and creates the requested directory
for compatibility. It no longer stores pyramid pixels there. Budget space on
the destination filesystem for the entire encoded file, including reductions
and any existing output kept until replacement.

Final output is written to a temporary file beside the destination. The writer validates OME
metadata before construction, checks the temporary TIFF's structure and bounded raster samples
after encoding, and installs the output atomically only after those checks pass. A failed write
or verification does not destroy an existing valid output.

With `overwrite=True`, installation atomically replaces the destination. With `overwrite=False`
(or CLI `--no-overwrite`), installation uses an atomic same-filesystem hard link and refuses any
existing destination entry, including a dangling symlink or a file created by another writer
during processing. On a filesystem without hard-link support this mode fails rather than falling
back to a race-prone replacement or non-atomic copy. The temporary output is
cleaned up on these failures.

Grayscale TIFF segment decoding preserves singleton spatial axes, including one-row strips and
one-row terminal strips. A decoded segment must cover its entire promised in-bounds rectangle;
a short or misplaced segment is an error, not implicitly padded missing data. Explicit sparse
TIFF segments continue to read as zeros.

## Current limitations

- Supported image models are two-dimensional `YX`, planar `CYX`, and interleaved `YXS` RGB.
  Persistent OME source sessions select Z/T planes into this same Image model.
  Explicit dataset writers support regular stacks; see the Z/T guide for limits.
- RGB writing is restricted to interleaved `uint8` samples.
- Mutation supports planar floating-point input to `uint8` or `uint16`, or float32-to-float32 precision trimming through retained mantissa bits.
- Metadata minimization does not detect identifying text embedded in pixels.
- `inspect` reports source metadata and must be reviewed before sharing.

## Current report definitions

The [report reference](reports.md) inventories packaged contracts, field removals,
verbosity behavior, and per-artifact failure semantics. Numeric report arrays use
explicit axes plus shape, not duplicated layout-specific aliases.
