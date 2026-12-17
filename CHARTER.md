# Omeify Charter

Omeify is a dependable microscopy image I/O layer: it makes supported sources
predictable to read and constructs physically interpretable, metadata-minimized OME-TIFF and
OME-Zarr products that other software can use.

This charter records the principles guiding our design. It can evolve through
intentional discussion and review; it does not claim that every format or workflow
is supported. Implementation gaps are not reasons to quietly change its meaning.

## Completeness and portability

For supported conversions, Omeify aims to guarantee two kinds of completeness:

- **Format completeness:** the output is a self-contained, standard-compatible image
  whose encoded pixels, dimensions, channel/plane mapping, and storage organization
  can be decoded correctly by conforming readers. Validation and sampled readback
  check construction; they do not constitute an exhaustive pixel audit or certify
  every downstream application.
- **Image-interpretation completeness:** the output contains the smallest curated,
  validated description sufficient to interpret its numeric pixels, channel and
  RGB meaning, known spatial/temporal sampling, and the axes of the output.
  Unknown physical quantities remain unknown, rather than being invented to make
  a header appear complete. Viewers must not be led to misinterpret axes, channels,
  color profiles, or physical distances. Identical default pseudocolors and
  auto-contrast across independent viewers are not guaranteed.

**Study/reproducibility completeness is not an image-output requirement.** Specimen,
reagent, instrument, acquisition-protocol, processing-history, and broader study
records may be necessary for reproducible science, but belong in deliberate linked
records, not wholesale copies of source metadata in every converted image.
Minimization means *sufficient* metadata, not the fewest fields regardless of meaning.

MITI guides the curated header contract, but format validity, Omeify's image-
interpretation contract, and strict compliance with the published MITI checklist
are separate assessments. A published conditional requirement cannot be declared
satisfied by an undocumented exception. When a Z axis has multiple ordered sections
and no reliable physical spacing, `convert` and `mutate` must refuse to export
a multi-Z product until the caller explicitly declares ordinal-only sampling or
supplies a positive physical Z spacing and its unit (µm by default). Missing
measurements do not prove intentional ordinal acquisition: the declaration is
an informed export decision, not an instrument fact. A known or explicitly
supplied physical spacing is written with an explicit unit and validated;
no arbitrary numeric step is invented. Index-only output remains OME-valid and
interpretation-complete for index-based use under Omeify's documented MITI-
guided exception, rather than a claim of literal satisfaction of the published
multi-Z physical-size checklist.

## Reading imperfect sources and writing strict outputs

Accept an imperfect source when the available evidence unambiguously establishes
the image interpretation needed for the requested operation. Keep usable pixels
and independently supported measurements. If descriptive records conflict, warn
about what was omitted or inferred and keep the original declarations available
for inspection. Never guess pixel values, plane assignments, channel identities,
physical calibration or spatial relationships.

An unknown scale can still permit pixel access. An operation that requires a
physical scale must obtain it from reliable metadata or an explicit caller value.
If ambiguity affects the requested result, stop and explain what is missing.
Every write must meet the same minimal metadata, validation and readback
requirements regardless of source quality. Reader recovery grants no permission
to add fields to an output.

## Core rules

1. **Stay in the I/O niche.** Own image interpretation, regional access, inspection,
   explicit data transformations, and verified format construction. Segmentation,
   registration, stain normalization, biological measurement, model training, and
   interactive viewer policy belong to consumers. Optional extensions must not
   silently change the pixels or semantics of core image operations.

2. **Keep 2D simple and tested; add dimensions through datasets.** `Image` is
   the smaller, established, heavily regression-tested 2D observation API.
   `ImageDataset` supports Z/T and native resolutions without complicating that
   contract. `ImageSource` and `DatasetSource` are complementary, not old and new
   alternatives. Share source lifetime and decoding; explicit plane selection
   yields an ordinary Image. Image semantics belong to images and datasets;
   storage and publication settings belong to writers.

3. **Make dimensions predictable.** Public axes, shapes, and returned arrays must
   agree: Images use `YX`, `CYX`, or `YXS`; dataset blocks use `TZYX`, `TCZYX`, or
   `TZYXS` according to their logical pixel kind. Expose native storage separately.
   RGB is one logical channel with three samples, not three inferred biomarkers.
   Series, channels, Z, T, and pyramid resolutions are not interchangeable. Write
   documented standard-compatible layouts, not a private raster format.

   **Keep format and image type independent.** Use one public `input_format`
   per format family. Resolve the selected image's `image_type` from validated
   metadata and any explicitly supported interpretation override. A caller's
   `require_image_type` checks that result before processing and never changes
   the samples or their interpretation. Three independent intensity channels
   stay independent. RGB storage alone establishes no biological stain.
   Keep specialized decoding and channel naming behind the format boundary.
   Discovery, reading and operation reports must agree on these distinctions.

4. **Convert to preserve; mutate to change values.** `convert` preserves the
   selected image/series and its complete Z/T extent by default, unless a caller
   explicitly selects a subset. `mutate` requires a deliberate numerical change
   to intensity or precision; selecting planes or regions is not a mutation.
   Reading one 2D observation still requires explicit indices for ambiguous Z/T
   axes. Never guess image types, RGB semantics, source profiles, or measurements.
   Document color management, lossy encoding, and resampling instead of claiming
   every conversion is bitwise lossless.

5. **Never invent geometry.** Distinguish indices, sampling, origins, and measured
   acquisition positions. Honor applicable standard-defined defaults without
   inventing missing values; unknown calibration or phase remains unknown.
   When an ordinal-only Z interpretation is explicitly authorized, preserve
   indices without pretending physical spacing or acquisition intent is known.
   Rounded raster dimensions alone do not establish a sampling transform. A
   documented reader compatibility rule may disregard a known writer-specific
   calibration defect and recover a unique nominal sampling scale from a validated
   hierarchy. Warn and retain the original declarations and recovery evidence in
   inspection; do not invent phase, waive other contradictions, or weaken output
   verification. Dataset
   `native_level` indexes usable native resolutions; Image `level` indexes that 2D
   observation's compatible pyramid. A Z-reduced coarse slice must never silently
   stand in for the exact optical section. Unsafe reduced TIFF levels are excluded
   with a warning when native data remains usable; inspection retains the stored
   hierarchy and its diagnostics. Metadata-only views preserve compatible
   resolutions and pixels.

6. **Rebuild metadata deliberately.** Generate a constrained, validated output
   vocabulary instead of copying arbitrary source headers, annotations, paths, or
   ICC payloads. Describe the independent output. Document which spatial
   relationships survive each format boundary. Keep source mappings available
   to callers through views and operation reports.
   For time series, a regular `TimeIncrement` suffices when known; curate optional
   per-plane `DeltaT` where recorded to preserve actual acquisition timing,
   including irregular timing within nominal T points. Neither is required to
   navigate an ordinal time sequence. Detector exposure and microscope stage
   `PositionXYZ` belong in external acquisition records, not the minimized image.
   Never invent frame times. Assess format, image-interpretation, and strict
   external-standard conformance independently. Metadata minimization is not
   deidentification. Retained names, diagnostics, provenance, and image pixels
   still require review before sharing.

7. **Make resource ownership explicit.** Owners release their resources; borrowed
   views never close their parents. Closing is idempotent, failed opens clean up,
   and stale views cannot reconnect to a later session. Returned regional arrays
   own their pixels. Keep the source alive until its consumers and outstanding
   reads finish; immutable selections must not change under those reads.

8. **Optimize without changing meaning.** Work regionally; whole-image and
   whole-stack materialization must be deliberate. Share bounded caches across
   plane views. Speculative reads are opt-in, subordinate to demand, and cancellable
   where possible. Budgets must state what they exclude. Cache eviction, request
   order, and prefetch cannot change pixels or hide read failures. Honor declared
   sparse-fill semantics without treating transport or decoding errors as fill.

9. **Keep the core runtime focused.** Use established libraries for codecs,
   containers, and transport rather than duplicating them. Core TIFF, CZI, iSyntax and
   local/HTTP(S) Zarr operations must not require a JVM, viewer, segmentation
   framework, or optional S3 dependencies. Independent interoperability tests
   may use optional external consumers.

10. **Keep extensions within image I/O.** Optional transports such as S3 belong
    in explicit installation extras (`omeify[s3]`); core operations remain
    independent of those extras. Model-driven interpretation, image question
    answering, and proposed regions belong in separate consuming applications.
    Those applications own model configuration, prompts, and inference response
    contracts, and use Omeify's public image, inspection, and geometry interfaces.

11. **Publish safely and claim only what was checked.** Protect inputs and existing
    destinations, stage output, validate metadata and storage, and verify decoded
    samples before publication. Do not weaken overwrite guarantees when a platform
    cannot provide them. State sampled coverage and transaction boundaries.
    Required backend tests need real dependencies; optional skips and mocked tests
    do not establish interoperability. Preserve 2D behavior with regression tests.

## Metadata changes require a charter amendment

An exported OME-TIFF stands on its own. A reader can interpret the image
without knowing which application created it. The current working raster
defines its dimensions, pixel values and calibration. Cropping, resampling
or converting a located source does not authorize embedding its parent
coordinates, transform, reduction method or processing history. Keep those
relationships in memory or in a separate report. OME-Zarr uses its native
coordinate transformations.

The [header inventory](README.md#what-does-omeify-put-in-ome-tiff) defines
the approved OME-TIFF vocabulary. Keep standard UUID handling, the pyramid
resolution table and intended series names, including GeoJSON region labels.
Preserving source ROIs and supplying collection provenance require explicit
caller choices. Routine workflows must never opt in on a caller's behalf.
A schema-valid extension point alone does not justify a new field.

Treat any change to the emitted vocabulary, meaning, defaults or retention
policy, including opt-in additions and dependency-generated fields, as a
charter amendment. Before implementation, obtain explicit maintainer approval
of a written proposal covering these points.

1. Identify the concrete reader or scientific need and the failure without
   the change. Explain why an operation report or in-memory view cannot meet it.
2. Specify the exact fields, standard or namespace, values, units, defaults,
   affected formats and conditions for inclusion and omission.
3. Assess interoperability, disclosure risk and migration for existing files
   and consumers. Show representative before and after headers.
4. Record the decision with the charter and update the inventory, documentation
   and regression tests together. Verify both presence and absence on actual
   outputs, including an independent reader where applicable.

## Spatial contract for applications

A 2D Image represents an observation over a spatial extent on a working grid.
An application should be able to locate a region on an overview, analyze it
at a chosen spacing, and map the result to the original pixels without knowing
the file format, pyramid reduction factors, or the history of intermediate views.

- **Keep a stable native grid.** Native pixels belong to the base raster of
  the selected 2D observation. Local pixels belong to the current view. A
  crop, level selection, or resampling changes local geometry while preserving
  the native coordinate system. Reopening an independent output establishes
  a new observation. `Image.require_aligned(other)` checks the working YX
  dimensions and calibrated pixel spacing on both axes. Registration and
  identity of the tissue remain the caller's responsibility.
- **Separate stored resolutions from working geometry.** Preserve the usable
  source pyramid and its indices across views. An arbitrary working resolution
  gets no invented level number. Shape, calibration, channels, and ordinary
  reads and writes describe the working raster. An explicit level always
  selects the same stored grid within the retained field. Fail when exact
  selection would require guessing alignment or expanding a crop.
- **Separate where from how finely.** Input coordinates describe the requested
  bounds. The working grid or an explicit level determines the output sampling.
  Expose an immutable transform with explicit source and target spaces. Use XY
  for points, Y and X in array order for half-open regional bounds, and
  distinguish continuous edges, pixel centers, and integer indices. Physical
  distances from the native upper-left edge require calibration and remain
  independent of any declared physical origin or measured stage location.
- **Compose before sampling.** Spatial views borrow an open session and
  plan geometry without decoding pixels. Resolve each read against suitable
  source data, with one consistent grid across tile boundaries. Respect crop
  limits, keep discrete labels discrete, and expose the decoder level. A
  finer view can recover available source detail. Interpolating beyond that
  detail cannot recover missing measurements. A stored reduction may reflect
  a different filter or compression from a new reduction of native samples.

The [spatial views guide](docs/spatial_views.md) specifies call signatures,
rounding, interpolation, boundary handling and application migration.

## Changes and supporting contracts

The charter may change with an explicit rationale and maintainer review.
Changes to public APIs or output contracts must update documentation, tests, and
any required downstream migration together. Prefer one authoritative contract to
parallel implementations or indefinite compatibility shims.

Keep versions, tuning defaults, release status, and feature backlogs out of this
file. The [Image/source guide](docs/image_sources.md),
[Z/T guide](docs/z_t_support.md), [format reference](docs/reference.md),
[Zarr guide](docs/ome_zarr.md), [report/schema inventory](docs/reports.md), and
[development checks](docs/development.md) own those details.
