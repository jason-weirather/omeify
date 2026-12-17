# Development and release checks

Omeify 0.31 includes TIFF, CZI, iSyntax and Zarr in one **Python 3.12+**,
**NumPy 2.1+** installation with HTTP(S) Zarr reads. A missing reader, codec, Zarr
dependency, or OME XSD is a broken development installation, not a reason to skip its regression tests. These commands run
locally and do not depend on GitHub Actions or another CI service.

The published **0.21.0** release is the Python 3.10 compatibility checkpoint.
The **0.24.3** source revision is the Python 3.11 / NumPy 1.x compatibility
checkpoint. Keep those revisions and the application's existing numerical
requirements in legacy environments. Modern CZI support requires Python 3.12
and NumPy 2.1. The core image formats require no installation extras.

## Changing exported metadata

Read the [charter amendment process](../CHARTER.md#metadata-changes-require-a-charter-amendment)
before proposing a change to the metadata contract. The header inventory in
the README and `tests/test_minimal_tiff_header.py` cover the default 2D path.
For a new dependency version, inspect any additional elements, attributes,
text and namespaces before changing those expectations. Run the collection,
crop, stack, ROI and calibration tests too. An XSD pass alone cannot detect
an unapproved field.

## Test maintenance policy

Keep tests for current observable behavior, scientific pixel/axis correctness,
metadata boundaries, output safety, external-format interoperability, and supported
Python/dependency combinations. A regression can remain valuable after its original
bug is fixed: future changes can recreate the same failure. Prefer tiny independent
readbacks for critical numerical and format contracts, with real codecs and the OME XSD.

Avoid tests that merely prove retired CLI flags, removed import aliases, or obsolete
serialized field names are still absent. Test the replacement's **current** behavior
instead. Keep optional external-consumer checks explicit and distinguish their skips
from required TIFF/CZI/iSyntax/Zarr tests. Test runtime behavior rather than the spelling of
Python annotations or exact dependency pins when the compatibility range is the
actual contract. Periodically consolidate duplicate cases without weakening coverage.

## Ordinary development

Create a dedicated environment rather than upgrading an active analysis
environment. From the repository root, using an installed Python 3.12:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pip check
python -m pytest -q
python -m ruff check --select E9,F63,F7,F82 .
python -m build
```

Use the corresponding interpreter and activation command on Windows. `pip check`
checks dependency metadata; it does not test pixel fidelity or source geometry.
The full suite exercises those separately with small deterministic fixtures.
`ruff check .` runs the complete configured style check; the narrower command
above checks fatal problems without making unrelated formatting debt a release gate.

## Read-cache benchmark

`examples/benchmark_read_cache.py` compares explicit 64, 256 and 512 MiB source
budgets using actual regional reads. From an installed checkout on Linux/macOS:

```bash
python examples/benchmark_read_cache.py --output cache-benchmark.json
```

It generates deterministic compressed RGB and 30-channel float32 fixtures,
runs each workload in a fresh process three times, rotates budget order, and
warms the operating system's encoded file cache before each trial. Fixtures are
created in a temporary directory and removed afterward. Allow roughly 1 GiB of
disk space for fixtures and about 1 GiB of process RAM. `--data-dir PATH` keeps
the fixtures for another run; `--repeats N` changes repetition count.

The traces include one-pass RGB/multichannel scans, repeated 144 MiB RGB views,
120/128 MiB multichannel locality, a 480 MiB overlapping TIFF working set, and
120/360/480 MiB Zarr working sets. Zarr's decoded tier is 48/192/384 MiB for the
three aggregate budgets, so even the largest budget cannot retain the last set.
These are synthetic I/O microbenchmarks, not estimates of Twhy rendering,
segmentation, registration, network latency or full-pipeline speedups.

JSON records individual timings, hit/load/eviction counters, retained payloads,
whole-process peak RSS, fixture sizes, dependency versions and returned-pixel
checksums. Read time sums the regional calls and includes initial decodes;
fixture construction, file opening and pixel hashing are excluded. Every
returned array is hashed and checked for equal output across budgets. The
benchmark is manual, not a timing-sensitive unit-test gate. Evaluate both
avoided decoding and memory cost before changing the default.

## Required test environments

Run TIFF, CZI, iSyntax and Zarr tests in **Python 3.12**.
Run the suite again on a newer supported Python with
independent NGFF models installed. Record the actual dependency versions and
skipped-test reasons.

| Environment | Installation from this checkout | Purpose |
|---|---|---|
| Python 3.12, selected dependency floors | `python -m pip install -c constraints/python312-min.txt -e '.[dev]'` | Baseline run with NumPy 2.1.0, the pinned CZI and iSyntax readers and Zarr 3.1.3 |
| Python 3.12, resolver-selected dependencies | `python -m pip install -e '.[dev]'` | Check the current compatible dependency combination |
| Newer Python, 3.13 or 3.14 | `python -m pip install -e '.[dev,interop]'` | Full ordinary suite plus independent metadata-model readback |

Use separate environments for these installations. The constraints file pins
selected image-I/O floors, not every transitive dependency and not a complete
scientific-application lock. All supported interpreters use the same dependency
requirements. The initial `czifile` pin fixes the adapter API under test; raise it
only with CZI regression and real-file readback checks. Its wheel metadata
requires `imagecodecs>=2026.11.11` and `numpy>=2.1`.

For each environment:

```bash
python -m pip check
python -m pytest -q
omeify version --json
```

The 3.12 grammar regression guards against accidentally introducing syntax that
requires 3.13+. It is **not** a substitute for executing on the minimum interpreter.
Native `typing.Self` describes factories/context managers that actually return the
concrete class; semantic views that return another wrapper are not annotated that way.

## Optional integrations

`interop` contains independent NGFF models. It remains a test dependency, not
a runtime image-model framework. Absence of the optional model package is reported as a skip. A broken installation or missing versioned
model inside an installed package must fail rather than masquerade as absence.

The Java Bio-Formats readback test remains opt-in through `OMEIFY_BIOFORMATS_JAR`.
A skipped optional integration does not establish compatibility with that consumer.
Required CZI, iSyntax, Zarr, HTTP, TIFF codec, and OME XSD checks are never optional integrations.

## Public iSyntax acquisition check

The offline tests include a small synthetic slide with real wavelet blocks
for the pinned `pyisyntax` decoder. Before changing the pin, test both
block-table and cluster-table slides. Supply local files to the smoke check.

```bash
python examples/isyntax_smoke.py /path/to/testslide.isyntax /path/to/kitware.isyntax
```

These public acquisitions cover two storage layouts. The example uses
short local names for the downloads.

| Sample | Interface and table | SHA-256 |
|---|---|---|
| [testslide.isyntax](https://zenodo.org/records/5037046) | 5.0, block | `38e65f4ddd2001f18135a1835807cb5b2303d012a2a63d63cdfa08a9673c849d` |
| [kitware.isyntax](https://data.kitware.com/api/v1/item/63e1bddf046e924d0df196f7/download) | 100.4, cluster | `8c0d9e6d642dd7c7d62d7cab3d269bdb58f183ba3db13b79dcc612982795adc5` |

The check compares dimensions, levels, sampled RGB regions and the WSI ICC
profile with direct decoder access and exercises a losslessly encoded
OME-TIFF crop. It uses the same underlying decoder for both reads. The
comparison tests the adapter and cannot independently verify wavelet
reconstruction. Check the level alignment separately when decoder behavior
changes. The script does not download images.

## Public CZI acquisition check

The offline CZI tests build small independent byte fixtures and exercise the real
`czifile` decoder. Supplement them with publicly available microscope acquisitions:

```bash
python examples/czi_smoke.py /path/to/czi-examples --download \
    --report /path/to/czi-validation.json
```

`--download` explicitly fetches the pinned, approximately 26 MiB set from
[`bioio-devs/aicspylibczi`](https://github.com/bioio-devs/aicspylibczi/tree/418b4ff0a83c615e11acb80179906fd6b73493e3/aicspylibczi/tests/resources).
It includes scalar, multichannel Z-stack, multiscene, mosaic, and RGB CZI files,
plus a reference RGB green plane. The script fixes the source commit and verifies
each file's SHA-256 before use. Omit `--download` for subsequent offline checks.
The source repository carries GPL-3.0; its license is downloaded alongside the
examples. Those external sample files and that project's implementation are not
redistributed with Omeify, and its Python library is not an Omeify dependency.

For these small samples, the script deliberately materializes full arrays. It
compares every base pixel and sampled native regions with direct `czifile`, then
converts each scene into lossless OME-TIFF and OME-Zarr with one reduced level.
Output base pixels are read back independently with `tifffile` and `zarr` and
compared exactly; the supplied green plane adds a reference independent of
`czifile`'s RGB reconstruction. Schema and Z-spacing checks supplement the pixel
comparisons. Generated images are temporary; the optional JSON report records
source provenance and the tested scenes. This does not validate every CZI
instrument mode, every reduced-level pixel, or whole-slide memory consumption.

## Installed-wheel check

Build from this checkout, install the resulting wheel **without format extras**
into a disposable environment, then run the smoke test outside the checkout.
This catches missing package resources and dependencies that editable installs
can conceal. The script uses real TIFF/CZI/iSyntax/Zarr readers, both output writers
and the OME XSD.

POSIX shell example, after `python -m build`:

```bash
CHECKOUT="$(pwd)"
TEMP_ENV="$(mktemp -d)"
python -m venv "$TEMP_ENV/venv"
"$TEMP_ENV/venv/bin/python" -m pip install "$CHECKOUT/dist/omeify-0.31.4-py3-none-any.whl"
"$TEMP_ENV/venv/bin/python" -m pip check
(cd "$TEMP_ENV" && "$TEMP_ENV/venv/bin/python" -I "$CHECKOUT/tests/installed_smoke.py")
```

Remove that temporary environment after reviewing the results. The smoke test
checks packaged schemas, plain-install dependency metadata, LZW/JPEG/labels,
Zarr Zstd readback, iSyntax reads, CZI conversions into both output formats, and TIFF/Zarr
conversions with known coordinates. Its CZI byte fixture comes from the
independent test fixture builder; package imports must come from the wheel. It
does not replace the full regression suite, the loopback HTTP tests, or testing intended
viewer versions and platforms. Build artifacts and test environments do not need
to be committed to the repository.

## Metadata hardening regressions

```bash
python -m pytest -q tests/test_metadata_retention.py tests/test_metadata_contracts.py \
  tests/test_ome_zarr_http.py tests/test_report_contracts.py
```

Synthetic sentinels exercise forbidden vendor/NGFF metadata versus deliberately
retained channel/ROI names, canonical ICC replacement and explicit provenance. Tests cover
all three NGFF input versions, both output formats, conversion/mutation, crop
metadata, local schema references, and collection inspection without pixel reads.
Stored collection corruption must fail before publication. Missing required TIFF
validators still fail their cases; no sentinel test replaces the real OME XSD.
These fixtures prove tested boundaries, not vendor-file certification, privacy
classification, cloud deployment compatibility, or a whole-store audit.


## PyPI publication checkpoint for 0.31.4

`pyproject.toml` specifies **omeify 0.31.4**. Complete the Python 3.12 and newer
interoperability test lanes and the installed-wheel smoke check before release.
Publishing is an explicit maintainer action requiring a configured PyPI account
or trusted-publishing identity; the source checkout does not publish by itself.

```bash
python -m pip install 'build>=1.2' 'twine>=6'
python -m build
python -m twine check dist/omeify-0.31.4*
# Authenticate via trusted publishing or an approved PyPI token mechanism.
python -m twine upload dist/omeify-0.31.4*
python -m pip index versions omeify
```

Check that `omeify-0.31.4-py3-none-any.whl` installs outside this checkout and
that `omeify version --json`, CZI and iSyntax reads/conversions, TIFF read/write and OME-Zarr
HTTP/local read/write work from that installed distribution. Do not commit
`.pypirc`, tokens, or AWS credentials. Native S3 uses the optional `omeify[s3]` extra, not an import side
effect on ordinary TIFF/HTTP users. The repository must also be made public
separately if you intend to link to it from the package page.

## Z/T branch validation

The curated timing and MITI table regressions live in
`tests/test_curated_delta_t_and_miti_table.py`. Run the ordinary dependency-
complete suite so its TIFF readback, Zarr roundtrip and OME-XSD paths execute;
metadata-only tests alone cannot establish those guarantees.

Run the 2D compatibility regressions alongside the Z/T tests:

```bash
python -m pytest -q tests/test_2d_compatibility.py
python -m pytest -q tests/test_dataset*.py tests/test_volume_pyramid.py
```

The compatibility fixtures include valid external 2D OME-TIFF without optional
Channel nodes, singleton Z/T metadata, OME/TIFF XY precedence, invalid mutation
preserving an existing destination, selected-plane report provenance, and
compact TIFF edge-tile caching. They require the real OME XSD and standard
encoders where writing is involved; do not replace them with mocks to qualify a
release.

Run `python -m pytest -q tests/test_dataset*.py tests/test_volume_pyramid.py`,
then the full suite in the environments above. `test_dataset_zarr.py` and
`test_dataset_writers.py` are mandatory real-backend tests, not optional skips.
`test_dataset_writer_core.py` additionally exercises actual uncompressed TIFF
encoding below the public XSD boundary; that does not substitute for XSD tests.

`python -m examples.zt_io ~/Scratch/omeify-zt-demo` generates small deterministic
TIFF, XY-Zarr and XYZ-Zarr products and checks complete base-plane readback.
Use a new destination and install the declared dependencies first.
The [Z/T implementation guide](z_t_support.md) lists outstanding integration
and supported-scope boundaries; source-level tests alone are not a release gate.
