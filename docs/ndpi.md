# Hamamatsu NDPI and NDPIS input

Use `ndpi` for one local NanoZoomer slide and `ndpis` for a local, ordered
image set. Both use Omeify's existing TIFF segment cache, tifffile and
imagecodecs. The minimum tifffile version is 2026.11.12 for correct handling
of short indirect ASCII values and validation of NDPI JPEG restart tables.
There is no vendor SDK, external converter or additional reader dependency.

## One slide or one fluorescence channel

```bash
omeify inspect slide.ndpi
omeify convert slide.ndpi -o slide.ome.tif
omeify convert signal.ndpi -o signal.ome.zarr --output-format ome_zarr
```

An RGB slide has one logical RGB channel and returns `YXS` uint8 regions.
A standalone monochrome or identifiable single-band fluorescence acquisition
returns `CYX` with one channel. The reader does not search adjacent files or
silently expand a single file into an acquisition. It works even when a
sibling set index is missing, stale or unreadable. Check the logical image
and selected sample in `inspect` before exporting.

```python
from omeify import open_image

with open_image("slide.ndpi") as slide:
    print(slide.image_type, slide.axes, slide.shape, slide.pixel_size)
    print(slide.channel_names, slide.channels[0].source_metadata)
    patch = slide.read_region(0, 512, 0, 512)
```

## Ordered fluorescence sets

```bash
omeify inspect panel.ndpis
omeify inspect panel.ndpis --json -o panel.json
omeify convert panel.ndpis -o panel.ome.tif
omeify convert panel.ndpis --named-channel DNA 0 --channel 2 -o subset.ome.tif
```

```python
from omeify import open_image

with open_image("panel.ndpis") as panel:
    print(panel.backing_paths, panel.channel_names)
    patch = panel.read_region(0, 256, 0, 256, channels=[2, 0])
    print(panel.channels[0].source_metadata)
```

If the original index is lost, first confirm from the acquisition record which
files belong to the same field and which channel each represents. To restore
the grouping, create a text file named `panel.ndpis` next to the members.

```ini
[NanoZoomer Digital Pathology Image Set]
NoImages=3
Image0=blue.ndpi
Image1=green.ndpi
Image2=red.ndpi
```

Use contiguous zero-based indices. Numeric index order defines channel order.
Paths must be relative, local, distinct regular `.ndpi` files beneath the
manifest directory. The parser accepts UTF-8 and BOM-marked UTF-16 and
recognizes Windows and POSIX separators. Missing or duplicate files, gaps,
count mismatches and paths outside that directory are errors. Opening an
individual surviving member remains possible. All members, including
unselected ones, are protected from image and report overwrites.

The set reader checks native dimensions, dtype, magnification, focus, declared
slide-center offsets and calibration. It performs no registration or resampling.
Matching headers alone cannot establish specimen identity or registration.
Unknown offsets remain unknown. Different focus inventories, partial native
calibration or contradictory geometry are errors. One cache budget covers
every file and level in the open set.

## Interpreting the signal

- Channel names use the fluorescence filter tag (65434), then the scoped NDP
  shading name, then `Channel 1`, `Channel 2`, etc. Filenames, arbitrary
  comments and slide labels are never promoted to channel names. Filter
  labels do not establish biomarker identity. Use the usual channel rename
  options to assign verified names. Review retained names before sharing.
- True grayscale input retains unsigned 8- or 16-bit values. CaptureMode
  (65441) can correct misleading RGB tags for monochrome JPEG XR data.
  A 12- or 14-bit acquisition decoded into uint16 keeps its numeric values.
  No conversion to an 8-bit display range takes place.
- Some fluorescence channels are stored as color JPEGs. For such channels,
  Omeify follows the [Bio-Formats NDPIS band convention](https://github.com/ome/bioformats/blob/develop/components/formats-gpl/src/loci/formats/in/NDPISReader.java).
  Emission wavelength (65451) selects blue for (380, 490] nm, green for
  (490, 580] nm or red for (580, 780] nm. In the absence of wavelength,
  one active transmittance in NDP shading metadata can identify the band.
  An explicit zero denotes color. An ambiguous or contradictory band for a
  set member is an error. No channel is selected by filename or luminance.
- The scalar output preserves the selected decoded signal. It cannot recover
  precision or intensity information lost in upstream color encoding or JPEG
  compression. A true color acquisition cannot stand in for a scalar member.
- The usual writer defaults apply. OME-TIFF uses JPEG for RGB and LZW for
  scalar channels. For lossless RGB storage specify `--compression LZW`.
  Color management still applies. OME-Zarr uses lossless compression.

## Geometry and limits

Only slide series 0 is selectable. Positive source magnifications (65421)
identify pyramid levels. Macro and map images are available for structural
inspection only. Repeated magnifications at distinct focus offsets (65424)
require a plane selection. `inspect` lists offsets in nm in ascending order.
For offsets −100, 0 and +100 nm, select the middle plane with
`omeify convert stack.ndpi --input-format ndpi --z-index 1 -o middle.ome.tif`
or `open_image("stack.ndpi", z=1)`. An index is an ordinal, not a signed
distance. Single-image operations including `convert` still require this
selection for a multifocal slide.

Use `omeify.open_dataset(path)` to navigate compatible focal planes on
one open set of handles. The session checks common magnification, signal
interpretation, calibration and geometry. It exposes only shared safe levels.
`omeify.describe_source(path).images[0].focus_offsets_nm` reports the measured
offsets when present. `dataset.acquisition_plane(z=i)` retains individual
offsets even for an irregular grid. A regular measured grid supplies scale
and origin in µm. Use `OMETiffWriter.write_dataset` for a compatible regular
stack. TIFF preserves the Z spacing and omits the source focus origin.
Time selection and floating-point mutation remain outside scope.

Physical spacing comes from calibrated TIFF X/Y resolution tags in cm or inches.
Without usable XY spacing the image remains readable in pixels. Export requires
an explicit override. Magnification alone does not supply micrometers per pixel.
Reduced levels use the native-to-reduced magnification ratio, checked against
raster extents and available TIFF spacing with allowance for integer rounding.
Unsafe reduced levels trigger a warning and native-only access.
Slide-center offsets are alignment checks, not an assigned microscope origin.

JPEG restart intervals and JPEG XR tiles are decoded on demand. Non-subsampled
NDPI JPEG XR with a YCbCr declaration is supported when it decodes to RGB.
Unusable restart tables, oversized JPEG segments, invalid ranges and segments
larger than 128 MiB encoded or nominally decoded are rejected. This per-segment
guard is independent of the cache budget. Unsupported capture modes, including
36-bit color, are rejected. Inspection validates metadata without decoding
image pixels. See [inspection contracts](reports.md) for JSON fields.
