# Development and release checks

Omeify 0.23 has one **Python 3.11+** image-I/O installation: TIFF and Zarr, including
HTTP(S) reads. A missing codec, Zarr dependency, or OME XSD is a broken development
installation, not a reason to skip its regression tests. These commands run
locally and do not depend on GitHub Actions or another CI service.

The published **0.21.0** release is the Python 3.10 compatibility checkpoint.
Keep that version and the application's existing numerical requirements in legacy
environments. This checkout no longer contains a Python 3.10 test environment,
TOML backport, or a TIFF-only dependency mode.

## Test maintenance policy

Keep tests for current observable behavior, scientific pixel/axis correctness,
metadata boundaries, output safety, external-format interoperability, and supported
Python/dependency combinations. A regression can remain valuable after its original
bug is fixed: future changes can recreate the same failure. Prefer tiny independent
readbacks for critical numerical and format contracts, with real codecs and the OME XSD.

Avoid tests that merely prove retired CLI flags, removed import aliases, or obsolete
serialized field names are still absent. Test the replacement's **current** behavior
instead. Keep optional external-consumer checks explicit and distinguish their skips
from required TIFF/Zarr tests. Test runtime behavior rather than the spelling of
Python annotations or exact dependency pins when the compatibility range is the
actual contract. Periodically consolidate duplicate cases without weakening coverage.

## Ordinary development

Create a dedicated environment rather than upgrading an active analysis
environment. From the repository root, using an installed Python 3.11:

```bash
python3.11 -m venv .venv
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

Run both TIFF and Zarr tests in **Python 3.11**, not just a syntax parser configured
for 3.11. Run the suite again on a newer supported Python with independent NGFF
models installed. Record the actual dependency versions and skipped-test reasons.

| Environment | Installation from this checkout | Purpose |
|---|---|---|
| Python 3.11, selected dependency floors | `python -m pip install -c constraints/python311-min.txt -e '.[dev]'` | Real baseline run, including NumPy 1.26.4, Zarr 3.1.3 and both storage backends |
| Python 3.11, resolver-selected dependencies | `python -m pip install -e '.[dev]'` | Check the current compatible dependency combination |
| Newer Python, 3.12+ | `python -m pip install -e '.[dev,interop]'` | Full ordinary suite plus independent metadata-model readback |

Use separate environments for these installations. The constraints file pins
selected image-I/O floors, not every transitive dependency and not a complete
scientific-application lock. The 3.11-specific TIFF/codec upper bounds remain
because removing Python 3.10 support does not make newer-Python dependencies
installable on 3.11. Newer runtimes use their own declared dependency branches.

For each environment:

```bash
python -m pip check
python -m pytest -q
omeify version --json
```

The 3.11 grammar regression guards against accidentally introducing syntax that
requires 3.12+. It is **not** a substitute for executing on the minimum interpreter.
Native `typing.Self` describes factories/context managers that actually return the
concrete class; semantic views that return another wrapper are not annotated that way.

## Optional integrations

`interop` contains independent NGFF models and requires Python 3.12+. It remains
a test dependency, not a runtime image-model framework. Absence of the optional
model package is reported as a skip. A broken installation or missing versioned
model inside an installed package must fail rather than masquerade as absence.

The Java Bio-Formats readback test remains opt-in through `OMEIFY_BIOFORMATS_JAR`.
A skipped optional integration does not establish compatibility with that consumer.
Required Zarr, HTTP, TIFF codec, and OME XSD checks are never optional integrations.

## Installed-wheel check

Build from this checkout, install the resulting wheel **without format extras**
into a disposable environment, then run the smoke test outside the checkout.
This catches missing package resources and dependencies that editable installs
can conceal. The script uses real TIFF and Zarr encoders/readers and the OME XSD.

POSIX shell example, after `python -m build`:

```bash
CHECKOUT="$(pwd)"
TEMP_ENV="$(mktemp -d)"
python -m venv "$TEMP_ENV/venv"
"$TEMP_ENV/venv/bin/python" -m pip install "$CHECKOUT/dist/omeify-0.23.2-py3-none-any.whl"
"$TEMP_ENV/venv/bin/python" -m pip check
(cd "$TEMP_ENV" && "$TEMP_ENV/venv/bin/python" -I "$CHECKOUT/tests/installed_smoke.py")
```

Remove that temporary environment after reviewing the results. The smoke test
checks packaged schemas, plain-install dependency metadata, LZW/JPEG/labels,
Zarr Zstd readback, and TIFF/Zarr conversions with known coordinates. It does not
replace the full regression suite, the loopback HTTP tests, or testing intended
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


## PyPI publication checkpoint for 0.23.2

`pyproject.toml` specifies **omeify 0.23.2**. Complete the Python 3.11 and newer
interoperability test lanes and the installed-wheel smoke check before release.
Publishing is an explicit maintainer action requiring a configured PyPI account
or trusted-publishing identity; the source checkout does not publish by itself.

```bash
python -m pip install 'build>=1.2' 'twine>=6'
python -m build
python -m twine check dist/omeify-0.23.2*
# Authenticate via trusted publishing or an approved PyPI token mechanism.
python -m twine upload dist/omeify-0.23.2*
python -m pip index versions omeify
```

Check that `omeify-0.23.2-py3-none-any.whl` installs outside this checkout and
that `omeify version --json`, TIFF read/write and OME-Zarr HTTP/local read/write
work from that installed distribution. Do not commit `.pypirc`, tokens, or AWS
credentials. Native S3 uses the optional `omeify[s3]` extra, not an import side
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
