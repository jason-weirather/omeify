# Reports and terminal output

## Input formats and image types in 0.31

The operation report identifies the resolved format and the input image type.
For example, a QPTIFF can report `qptiff` with `rgb` or with `multichannel`.
Choosing `auto` still records the detected format. Select fields by the
report's `schema` identifier.

| Report | Format field | Input image type field |
|---|---|---|
| `omeify.source/2` | `images[i].input_format` | `images[i].image_type` |
| `omeify.convert/3`, `omeify.mutate/3` | `options.input_format` | `input_file.image_type` |
| `omeify.dataset_operation/2` | `input.input_format` | `input.image_type` |
| `omeify.crop/8`, `omeify.extract_rgb/2` | `input_format` | `image_type` |
| `omeify.append_rgb/1` | `input_format`, `rgb_input_format` | `image_type`, `rgb_image_type` |

The append report records the panel and RGB selections, the original channel
count, the storage encoding, and each appended channel's name and zero-based
output index. Reuse those names and the encoding for extraction. The flag
`rgb_has_icc_profile` records the presence of a source profile. The scalar
panel does not embed that profile.

For RGB extraction, `image_type` is `multichannel` because the input contains
separate intensity channels. The output is RGB. For 2D conversion and
mutation, use `options.input_format` in code and reserve
`input_file.type_description` for display. The optional
`options.image_type_override` replaces `options.image_type` and records
a caller's explicit interpretation. Read `input_file.image_type` for the
resulting interpretation, including when no override was supplied.

See the [migration table](../README.md#migrating-to-031) for
format names and the [schema inventory](#current-external-contracts) for
packaged validators.

## Annotation inventory

`omeify inspect annotations.geojson --json` produces `omeify.geojson_inspect/1`.
The report separates the declared `coordinate_context` from the selected
`against` image. Both can be null. `crop_compatible` summarizes the active
checks, and `diagnostics` gives failure reasons. The `summary`, `features`
and full properties appear at successive [detail levels](regions.md#inspect-geojson).
`--max-text-length` limits text previews. JSON retains the selected fields
at full length. Names, classifications, paths and properties can be sensitive.

## Logical images

`omeify inspect input.tif --images --json` and
`omeify.describe_source(path).to_dict()` produce `omeify.source/2`. Its
`images` array contains the format, image type, logical plane layout, channel
names, XY calibration, validated levels and available Z/T axes for each image.
Use `--series N` to limit discovery. With `--require-image-type`, all available
images in scope must match. Local `backing_paths` include manifest members.
Paths, names and diagnostic messages can be identifying. The
[image guide](image_sources.md#opening-a-file) describes unavailable
series and how to open a selection.

Omitting `--images` retains the existing container-specific reports, useful
for inspecting stored pages, malformed input and unsupported layouts.

## Zarr integration (0.22)

OME-Zarr has its own storage and inspection records, not fabricated TIFF IFDs.
`omeify.zarr_write/1`, `omeify.zarr_collection/1`, and `omeify.zarr_inspect/2`
are validated by packaged schemas. The convert and mutate reports select the
appropriate TIFF or Zarr output/verification variant. The crop report supports
polygon geometry and source-to-output channel identities. Zarr collections
embed version 3 crop provenance. Both RGB operations reference the verified
single-image writer in their reports.
`miti_header` is null for Zarr, never a false claim of TIFF-header compliance.
Input Zarr `size_bytes` is null: discovery does not traverse an entire store to
measure it. Source selectors and physical origins are explicit. A source store
and the intended output directory are protected in their entirety from report
writes. Explicit storage credentials are never copied to reports.

See [the Zarr contract](ome_zarr.md) for publication, version, and capability limits.

## Hamamatsu NDPI and NDPIS

Use `omeify inspect slide.ndpi` for a single file. TIFF report 4.2 retains
the stored series, axes and page layouts, and marks the inspection as
`raster_pixels_examined=false`. For a validated single-focus NDPI,
`series[i].ndpi` describes the logical image, magnifications, focus offset and
channel metadata, including the selected sample for color-encoded fluorescence.
For example, an RGB-stored signal can have native `YXS` storage and logical
`CYX` shape with C=1. Associated macro and map images remain visible in the
inventory. They are excluded from the slide pyramid.

`omeify inspect channels.ndpis` emits `omeify.ndpis_inspect/1`.
`members` contains the individual TIFF reports in numeric ImageN order.
`size_bytes` includes the manifest and all its members. The logical series
describes the channel stack and its shared pyramid assessment. A rejected
level has a null logical shape. Inspect the individual member reports for its
stored dimensions. If the file headers are readable but cannot define a common
image, the report retains member data and explains the empty `series` in
`diagnostics`. Invalid manifests and missing files are errors.

`file.focus_offsets_nm` in TIFF and `focus_offsets_nm` in NDPIS give the focal
plane order when established. With multiple foci, inspection lists the available
offsets without choosing a plane. Pass a zero-based `--z-index` to select a
plane for reading. `[null]` indicates a single unspecified focus.

## CZI integration

CZI inspection has a separate `omeify.czi_inspect/2` record validated by
`czi_inspection.schema.json`. It lists every native scene, its source coordinates,
axes, shape, pixel types, compression, subblock count, native pyramid inventory,
and file-level attachment names without decoding their payloads.
Version 2 uses the TIFF series fields `physical_size`, `level_count` and
`is_pyramidal` and a common text tree. Detail 0 omits expanded level records.
Higher details report each native level’s own dtype. `physical_size` uses the
reader’s spatial calibration in µm. Source coordinate scales keep the units reported by
`czifile`. Scene axes and shapes retain native storage dimensions. The report
states `raster_pixels_examined=false`. Inspection neither decodes raster pixels
nor certifies that every acquisition is convertible.

The file's XML appears only at detail level 3 and is diagnostic information,
separate from minimized output metadata. It can contain identifiers and other
source-specific text. Ordinary operation reports now accept `czi` as an input
type; output records continue to describe the selected OME-TIFF or OME-Zarr writer.
Scene selection uses a zero-based series ordinal of sorted native CZI scene IDs.
See the [CZI guide](czi.md) for supported source and geometry limits.

## Philips iSyntax

`omeify inspect slide.isyntax --json` emits `omeify.isyntax_inspect/1`.
The `series` array describes the RGB whole-slide image when its geometry
can be established. The separate `scanned_images` array follows XML document
order and includes associated images. Its indices are for inspection only.
For an application choosing a series, use `--images --json` to get
`omeify.source/2` and the reader's series index.

The report includes the interface version, XML size, data offset and diagnostics.
It records `raster_pixels_examined=false`. Inspection can succeed even if
the wavelet data are damaged. See the [iSyntax guide](isyntax.md#inspect-a-slide)
for detail levels, payload exclusions and Python examples.

## CLI presentation

These rules apply to `convert`, `concat`, `mutate`, `crop`, `append-rgb` and `extract-rgb`.

| Selection | Output |
|---|---|
| No verbosity flag | One short completion line; warnings/errors remain visible. |
| `-v` | Compact stages on stderr, with tqdm progress on a terminal. Redirected logs use plain lines. |
| `-vv` | Timestamped diagnostic lines and tracebacks, without animated bars or a JSON dump. |
| `-vvv` | Diagnostic stderr plus a full JSON report on stdout unless an explicit report destination is supplied. |
| `--output-json FILE` | Complete UTF-8 JSON in that file at any verbosity; a short completion line on stdout. |
| `--output-json -` | Exactly one complete JSON document on stdout, with no completion sentence. |

The full report can include generated OME-XML, source metadata, detailed mutation
statistics, paths, and timing. Keeping it explicit does not disable verification
or change the image computation. Python workflows continue to return full reports.

```bash
omeify convert input.ome.tif -o normalized.ome.tif -v
omeify convert input.ome.tif -o normalized.ome.tif \
  --output-json conversion.json
omeify crop input.ome.tif -o regions.ome.tif --geojson regions.json \
  --output-json - > crop-report.json
```

`inspect` still prints its inspection tree by default; `--json` and `--output`
retain their meanings.

Terminal rendering escapes control and bidirectional formatting characters while
preserving ordinary Unicode such as `µm`. This is display safety, not alteration of
report values or deidentification. JSON uses JSON escaping and preserves the values.

## Generic RGB TIFF calibration

Plain TIFF and BigTIFF conversions include `input_file.calibration` for
OME-TIFF and OME-Zarr output. Automatic detection and explicit
`--input-format tiff` use the same reporting path. For a planar series
the first usable full-resolution calibration supplies the numeric tags.
If none is usable, the first page provides the tag record. An example
for calibrated RGB input follows.

```json
{
  "source": "tiff_resolution",
  "tiff_resolution": {
    "XResolution": [4294967295, 76606],
    "YResolution": [4294967295, 76606],
    "ResolutionUnit": 3
  },
  "effective_pixel_size": [0.178362, 0.178362, "µm"]
}
```

`source` is `tiff_resolution` when usable inch or centimeter TIFF resolution
tags supply the calibration, or `explicit_override` when the caller supplies a
pixel size. `effective_pixel_size` is always `[x, y, "µm"]`, matching the physical
scale written to the output. Unit conversion does not resample the raster.

The original X/Y rational pairs are retained even when invalid, such as a zero
numerator or denominator. A missing, unreadable, or unexpectedly typed tag is
reported as `null`; its absence is not replaced with a guessed physical scale.
`ResolutionUnit` retains the original integer code, including unitless or
unsupported codes, or `null` when unavailable. These declarations are evidence,
not a claim that the scanner calibration was correct. Arbitrary image descriptions
and vendor fields are not included in this record or interpreted for calibration.

The existing `input_file.pixel_size` continues to describe the usable source
calibration, or `null` if unavailable. `options.pixel_size_override` preserves
the caller's original values and unit, while `image.pixel_size` describes the
normalized output.

## Current external contracts

Schemas are installed as package resources under `omeify/schemas/`. They are the
authoritative serialized structures; reports remain ordinary dictionaries/lists.
References resolve against packaged resources, never by fetching their `$id` URLs.

| Schema resource | Product / current identifier |
|---|---|
| `source_description.schema.json` | Logical image discovery (`omeify.source/2`) |
| `dataset_write_report.schema.json` | Explicit complete/ranged stack writer: `omeify.dataset_write/1` |
| `dataset_operation_report.schema.json` | Explicit stack convert/mutate: `omeify.dataset_operation/2` |
| `ome_zarr_dataset_profile.schema.json` | Canonical TCZYX NGFF 0.5 stack attributes, distinct from 2D profile |
| `write_report.schema.json` | Single image or temporary writer: `omeify.write/1` |
| `multi_series_report.schema.json` | Named heterogeneous images, including `concat`: `omeify.multi_series/1` |
| `conversion_report.schema.json` | Conversion: `omeify.convert/3` |
| `mutation_report.schema.json` | Integer or float32 precision mutation: `omeify.mutate/3` |
| `crop_report.schema.json` | Crop export, including nested writer reports: `omeify.crop/8` |
| `rgb_append_report.schema.json` | Registered RGB added to a scalar panel (`omeify.append_rgb/1`) |
| `rgb_extraction_report.schema.json` | RGB plane reconstruction with explicit conversion policy: `omeify.extract_rgb/2` |
| `crop_provenance.schema.json` | Zarr collection and explicit crop provenance: `omeify.crop_provenance/3` |
| `geojson_inspection.schema.json` | Annotation inventory and optional grid check (`omeify.geojson_inspect/1`) |
| `tiff_inspection.schema.json` | TIFF inspection: `schema_version="4.2"` |
| `ndpis_inspection.schema.json` | Hamamatsu image set and member inspection: `omeify.ndpis_inspect/1` |
| `czi_inspection.schema.json` | Metadata-only native CZI scene inspection: `omeify.czi_inspect/2` |
| `isyntax_inspection.schema.json` | Philips iSyntax slide, scanned images and storage (`omeify.isyntax_inspect/1`) |
| `zarr_inspection.schema.json` | Zarr inspection, including discovery metadata snapshots: `omeify.zarr_inspect/2` |
| `zarr_write_report.schema.json` | Zarr single-image/temporary writer: `omeify.zarr_write/1` |
| `zarr_collection_report.schema.json` | Zarr collection writer report: `omeify.zarr_collection/1` |
| `ome_zarr_profile.schema.json` | Canonical NGFF 0.5 image attributes: `omeify.ome_zarr/1` policy |
| `ome_zarr_collection.schema.json` | Canonical NGFF 0.5 collection-root attributes, not the writer report |
| `ome_zarr_manifest.schema.json` | Canonical `OME/` ordered series manifest attributes |
| `calibration.schema.json` | Deterministic calibration comparison: version `1.0` |
| `report_common.schema.json` | Shared definitions used by operation reports |
| `miti_ome_tiff_header.schema.json` | The generated image-header profile, not dataset-level MITI certification |

Example of validating an emitted report locally:

```python
from omeify.reports import validate_report

validate_report(report, "conversion_report.schema.json")
```

`load_schema(name)` returns an independently editable copy of the schema resource.
Editing that copy does not change Omeify's validation. Internal compiled validators
reuse the same installed definitions; there is no independently authored domain-model
layer. Geometry relationships and physical calibration checks that require image
knowledge remain Python checks alongside the structural schemas.

Required OME-XSD validation uses the installed `ome-schema` distribution. An explicit
`OMESchemaValidator(schema_location=...)` remains supported. No adjacent-tifffile
schema search, network fallback, or missing-validator success state is provided.

## Migration from 0.20

Use the current fields, without deprecated aliases:

| Removed field | Current representation |
|---|---|
| `options.deidentify_ome` | `options.metadata_minimization` in single/multi writer reports and derived reports |
| `verification.significant_bits_matches_dtype` | `verification.significant_bits_matches_spec` |
| `conversion_stats.compression_ratio` | `conversion_stats.output_to_input_size_ratio` |
| `pyramid.level_shapes_cyx`, `pyramid.level_shapes_yxs` | `pyramid.axes` plus `pyramid.level_shapes` |
| `output_file.shape_cyx` | `output_file.axes` plus `output_file.shape` |
| `verification.channels_checked`, `verification.points_per_channel` | Physical `planes_checked` / `points_per_plane` and `pixel_verification` coverage |

RGB still has one logical channel and three samples. Removing ambiguous channel
verification counters does not remove channel metadata or coverage. `SignificantBits`
is still written and checked against the writer's specification. The checked value
can intentionally be smaller than dtype storage width after mantissa trimming.
Channel-rename mapping keys in JSON-compatible reports are strings, including indices.
Python's input API still accepts integer index keys with the explicit index mode.

The 0.21 cleanup introduced crop report version 3, version 4 added Zarr
collection support and version 5 added ordered source-to-output `channel_mapping`.
Version 6 added polygon geometry masking, fill policy and padding. Version 7
records the input format and image type. Version 8 adds the `square` boolean
and, when requested, `outputs[].regions[].geojson_path` for the annotation
translated to that series. These fields are report-only. TIFF crop reports also supply
`source_size` (width, height) and `coordinate_system` (`level0_pixels`).
For TIFF crops, use the report's `outputs[].regions` and `channel_mapping`.
The nested writer report has null provenance. Zarr crop provenance remains
`omeify.crop_provenance/3` to capture
the same settings and per-ROI geometry digests. Old reports are not silently
rewritten into current schemas.

## Stored metadata checks

The inventory above is the single current schema index. Operation-report schemas
validate report structure, not the truth of a claimed pixel check. Stored-metadata
schemas validate the image product's own controlled records:

* `ome_zarr_profile.schema.json` fixes axes to ordered `yx` or `cyx`, requires
  scale followed by optional translation of matching rank, fixes channel scale
  to one/translation to zero, and constrains image-type extensions. Python checks
  consecutive dataset paths, display-range ordering, and supplemental value
  relationships. Array dimensions, pixels, encoding and physical consistency
  remain reader/writer checks, not facts inferred from schema success.
* Zarr collection-root and `OME/` manifest attributes are schema-checked before
  construction and on readback, with exact generated-value/order comparison.
  Child images use the ordinary image-attribute profile. These output profiles
  do not forbid unrelated valid metadata in a foreign input store.

Explicit collection provenance in either backend must be a mapping of finite,
acyclic plain Python JSON data with string keys (no object/key coercion), at most
64 nested containers and 1 MiB encoded
UTF-8. A declared `omeify.crop_provenance/3` object must also satisfy its schema,
including the ordered logical channel selection and rename mapping.
Other caller-supplied provenance objects are intentionally not given invented
biological semantics; they are copied deliberately and need sharing review.

## TIFF inspection report version 4.2

TIFF inspection reports use `schema_version="4.2"`. Each series has a structured
pyramid assessment describing stored levels, usable levels, diagnostic issues and
the action ordinary readers take. The original `level_count` and `levels` fields
continue to describe storage; they include rejected levels and are never replaced
by the reader's usable-level list. Detail 0 retains the assessment even though it
omits the expanded level listings.

The assessment is `series[i].pyramid`. Its fields are `status`,
`stored_level_count`, `usable_level_count`, `usable_level_indices`,
`rejected_level_indices`, `action` and `issues`. Issue records include `code`,
`level` and `message`, plus measured `base_shape_yx`, `shape_yx` and
`declared_downsample_yx` where available. A missing usability decision is `null`,
not a claim that the file has zero usable levels. Version 4.1 adds `recovered`
and action `recover_bioformats`, with per-level issue codes
`bioformats_copied_resolution` or `bioformats_nominal_sampling`. Recovery issues
record `affected_plane_count`, `effective_downsample_yx` and
`effective_pixel_size_um_yx` in Y/X order; copied pairs additionally report
`declared_pixel_size_um_yx` and `declared_downsample_yx` for the first affected
mapped plane, normalized using the usual reader calibration precision. Raw TIFF
tags remain visible at detail 3. The effective geometry is a nominal inferred
scale, not a measurement or an established alignment phase. Recovery never
removes a stored level from the report or edits the file. Consumers validating
the previous strict schema must accept the new status/action and optional fields;
older 4.0 reports are not rewritten.

| Status | Meaning |
|---|---|
| `not_pyramidal` | The native level is the only stored level; this is valid. |
| `consistent` | The available pyramid metadata passes the reader's consistency checks. |
| `unknown` | Level-local reads remain usable, but some sampling or offset information is unknown. |
| `recovered` | Known Bio-Formats copied calibration was disregarded with a warning; the validated hierarchy retains nominal inferred scales and unknown phase. |
| `unsafe` | Contradictory or invalid metadata requires native fallback or a reader error, as specified by `action`. |
| `not_assessed` | The inspector did not select a supported reader profile; it makes no usability claim. |

The schema validates the report's structure, not the safety of the inspected
image. `validation_errors()` can return no report errors while the assessment
identifies a contradictory pyramid. Inspection can describe TIFF layouts outside
the supported reader contract; incomplete or unsupported assessments do not claim
reader usability. A readable malformed pyramid is a successful diagnostic result,
not an automatic CLI failure.

OME metadata, deterministic base-plane calibration results and other warnings
retain their existing meanings. The optional model-response integration remains
removed. Current schemas validate version 4 reports; old reports are not silently
rewritten. See [pyramid diagnostics](reference.md#stored-and-usable-pyramid-levels)
and the [API removal note](reference.md#removed-optional-interpretation-integration).

## Inspection report version 2 for Zarr

`omeify.zarr_inspect/2` adds required `metadata_nodes`, a list of
`{"group": relative_group_path, "attributes": raw_attributes}` snapshots collected
during bounded discovery. It preserves collection-root provenance, the consulted
`OME` manifest and declared child-image attributes rather than hiding them behind
the selected image. `attributes` still describes the selected group, while
`arrays` holds that image's original array metadata. Normalized `image`, `levels`
and `series` fields have strict application-owned schemas; raw source metadata
remains open because inspection must be able to describe foreign formats.

This is **not recursive discovery** of arbitrary sidecars, sibling groups or
unvisited ancestors. Selecting `group="1"` directly does not inspect the
collection above it. Inspect from the collection root to include its discovery
context. Reader-owned `image.inspect()` snapshots the already opened session and
does not reopen the source, fetch additional URLs, or keep its handles alive.
Ordinary text output flags additional group metadata; detail 3 shows bounded raw
snippets and JSON retains all collected snapshots. `whole_store_audited=false`
and `raster_pixels_examined=false` remain explicit.

## Metadata retention and sharing

Metadata minimization means constructing the chosen output vocabulary, **not
classifying every retained value as safe**. These distinctions apply to both
formats:

| Value or object | Boundary |
|---|---|
| Vendor descriptions, patient/scanner fields, arbitrary source dictionaries, array attributes and unrelated groups/sidecars | Not automatically copied into new image products |
| Channel names | Only selected fields in supported source structures; names are still free text requiring review |
| ROI/collection names, caller Software tag and explicit provenance | Deliberate retention, not automatic privacy approval; index-based filenames do not erase internal names |
| RGB ICC profile | Used only to map source RGB pixels into sRGB; never copied into output. A pinned sRGB ICC is the only emitted profile; malformed inputs fail |
| Physical origins and crop coordinates | In source views, applicable reports and NGFF transforms. TIFF starts on a local grid |
| Inspection and operation reports | Diagnostics may include original attributes, paths and allowed free text; these are not the minimized image artifact |
| Pixels | Preserved/transformed under the selected image operation; burned-in identifiers are not detected |

RGB writer reports include `image.color_management` (or the per-series value):
source-profile status, whether color pixels were transformed, rendering intent,
and SHA-256 of the fixed output ICC. This excludes raw source-profile bytes or
source ICC descriptive text. TIFF crop reports and Zarr collection provenance can include
source coordinates. Caller-supplied ROI names and other deliberate text remain the
caller's responsibility.

For stack output, optional source `DeltaT` is the sole retained per-plane
acquisition attribute; the TIFF OME Plane and canonical Zarr timing extension
preserve its T/C/Z coordinates and seconds value. `TimeIncrement` alone is a
valid regular-time description. Acquisition `ExposureTime` and `PositionXYZ`
are not copied and no longer prevent a conversion. `inspect --show-miti` is a
text-only rendering of selected real OME header values and does not add a
second validation result or alter the JSON inspection schema.

Convert and mutate record optional `options.preserve_rois` (or
`input.preserve_rois` for dataset operations) as a boolean. False remains the
metadata-minimized default. True explicitly retains selected OME-TIFF ROI
geometry and links after rejecting incompatible source/output geometry or
unresolved metadata dependencies. The generated OME-XML in the operation report
contains the retained ROI content and should be reviewed before sharing.

`metadata_minimization=true` records application of the construction policy.

A MITI minimum-header pass permits additional OME metadata and reports it
separately; it is not a minimization certificate. A canonical Zarr attribute
profile match is not a whole-store privacy audit. Neither replaces independent
sharing review, and no validator proves source calibration or biological truth.

## Safety and failure behavior

Before expensive work, CLI report destinations are checked against image inputs,
image outputs, and supplied rename/GeoJSON input files. Crop checks every planned
shattered destination and requested GeoJSON companion. Matching pathnames,
symlink aliases, and existing hard-link identities are rejected. Parent directory symlinks are allowed.

Report output is serialized before opening its destination, written to a temporary
sibling, closed, and installed atomically. Replacing an unprotected final-component
symlink replaces the link, not its target; replacing an unprotected hard link does
not truncate the other linked file. Temporary report files are cleaned on failure.
`--no-overwrite` applies to an explicitly named report as well as the image. It uses
an atomic hard-link install and fails on filesystems without that support.

**The image and report are not one transaction.** Required metadata validation
and backend-specific readback precede TIFF installation or Zarr publication. Final
operation-report construction/validation and report-file serialization can occur
after installation. A later report failure does not delete or roll back a valid
image; the command fails and the explicit report-output error identifies that the
image already completed. Shattered crop files are likewise installed individually,
not as an all-or-nothing multi-file transaction. Atomic installation is not a promise
of power-loss durability or protection against hostile concurrent directory rewrites.

`verification.pixel_verification` explicitly says `mode="sampled"` and
`all_pixels_checked=false`. Representative base and pyramid points are checked;
this is not an exhaustive image audit or proof of correct biological interpretation.
Successful structural report validation does not independently repeat those checks.

Metadata minimization is not deidentification. Reports and allowed image metadata
can contain identifying information, and pixels are not screened for burned-in text.

## Z/T dataset operation reports

Dataset conversions (including automatic full-series selection) and scoped stack
mutations return `omeify.dataset_operation/2`, containing the selected half-open
Z/T ranges, an `omeify.dataset_write/1` writer report and any fixed whole-stack
mutation mapping. See [input formats and image types](#input-formats-and-image-types-in-031)
for the corresponding 2D report fields.
The operation report's optional `input.z_spacing_policy` is `source`, `override`,
`ordinal`, or `not_applicable`; the writer report independently contains the
actual canonical `image.z_spacing_um` value or null. The separate optional
`input.z_spacing_override` contains the caller-declared positive size and normalized
length unit when an override was applied, and null otherwise. This records how the output
interpreted the Z axis without transferring acquisition free text or a private
provenance document into the image. Numeric axis geometry is allowlisted; cache
statistics, full source file paths, acquisition free text and execution histories
are not embedded in generated image metadata.
Crop provenance intentionally retains the requested relative Zarr group path (which
may contain identifying names), in addition to region/channel names and offsets.
Reports may still contain paths and need review before sharing.
See [Z/T source sessions](z_t_support.md) for implementation and validation limits.

## Channel selection provenance (0.23.2)

`convert` and `mutate` record an optional ordered `options.channel_mapping`
for explicit `channels=` / `--channel` / `--named-channel` selection in both TIFF
and Zarr 2D reports. Whole-stack workflows use optional `input.channel_mapping`
in `omeify.dataset_operation/2`. Each entry records original `source_index` and
`source_name` plus sequential `output_index` and `output_name`, matching the
established crop mapping. Existing reports without a selection keep their
previous structure, and no report schema identifier changes for these optional
additions. Channel names and source paths in reports require sharing review.

## Plane-selection provenance additions (0.23)

Single-plane `convert` and `mutate` reports record the resolved `z` and `t`
indices in `options` for both OME-TIFF and OME-Zarr input. Where an axis is
absent, the value is null; when an OME singleton is present, the index is zero.
The Zarr options also keep their previously documented input `group`.

Crop reports and Zarr `omeify.crop_provenance/3` records additionally
contain `source_group`, `source_z`, and `source_t`. `source_group` is the
**requested** relative Zarr group path, not an inferred acquisition scene or
registered coordinate system; it is null for TIFF and other sources. Source
series identifies the selected image within the requested collection. The
source Z/T coordinates refer to the plane from which the 2D ROI pixels were
actually read, not the output raster's singleton axes. Legacy reports without
these optional fields remain valid under the same additive schema contracts.
Review `source_group` and region/channel names before sharing derived images:
they may contain identifying information.
