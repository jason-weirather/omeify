# CZI input (0.25)

CZI is a normal input profile, backed by [`czifile`](https://github.com/cgohlke/czifile).
The parser is pure Python under BSD-3-Clause and uses the same NumPy/imagecodecs
stack as TIFF. A normal Omeify installation includes it; there is no `czi` extra,
Java requirement, or vendor SDK. Omeify remains Apache-2.0. CZI is read-only;
canonical outputs remain OME-TIFF and OME-Zarr.

The package baseline is Python 3.12 and NumPy 2.1. The initial dependency pin is
`czifile==2026.12.12`, whose distribution requires `imagecodecs>=2026.11.11`.
The pin fixes the adapter API being tested while upstream evolves. The 0.24.3
source revision is the compatibility checkpoint for Python 3.11 / NumPy 1.x.

## Common workflows

```bash
omeify inspect image.czi
omeify convert image.czi --type czi -o image.ome.tif
omeify convert image.czi --type czi --series 1 \
    --output-format ome_zarr -o scene-1.ome.zarr
```

Inspection checks the CZI magic header, not the filename extension. Conversion,
crop, mutation, RGB extraction, and Python source construction retain explicit
format selection. `--type czi` uses the same selection and streaming writers as
other input profiles. `convert` retains the complete selected scene's Z/T extent
unless `--z-index` or `--t-index` explicitly selects a plane. `--series` selects
one scene; it does not concatenate scenes into a new canvas.

For an ordinary 2D acquisition:

```python
from omeify import open_image

with open_image("image.czi", series=0) as image:
    print(image.axes, image.shape, image.dtype, image.channel_names)
    patch = image.read_region(0, 128, 0, 128)
```

For a stack with Z and T axes:

```python
from omeify import open_dataset

with open_dataset("stack.czi", input_type="czi", series=0) as dataset:
    print(dataset.axes, dataset.shape)
    print(dataset.axis_info("Z"), dataset.axis_info("T"))
    with dataset.plane(z=0, t=0) as plane:
        patch = plane.read_region(0, 128, 0, 128)
```

Only pass Z/T indices for axes actually present in the acquisition. An ordinary
`CZIReader` or `dataset.plane()` requires explicit indices for every nonsingleton
Z/T axis. `open_dataset()` opens metadata without choosing a fixed 2D observation.
Borrowed planes share the owning source handle and cache; close the owner only
after its consumers finish. Returned arrays own their values and survive closure.

## Scene and pixel semantics

| Aspect | Contract |
|---|---|
| Scene selection | `series=0, 1, ...` indexes sorted absolute CZI scene IDs; a file without an explicit scene dimension has one scene. |
| Plane indices | Native C/Z/T index ranges are translated to zero-based local indices; index starts are not inferred physical origins. |
| Coordinates | Public XY coordinates start at the selected scene's top-left. Nonzero or negative native CZI bounding boxes are translated for reads and retained as diagnostics. They do not imply a measured microscope-stage origin. |
| Scalar channels | Native scalar dtype and numerical intensities are preserved; channel selection/reordering uses the existing Image API. |
| Packed RGB | Packed BGR storage is decoded to RGB, with one logical channel and three samples. Reading preserves native RGB dtype; the existing writers accept uint8 RGB only and reject higher-depth RGB export. |
| Mosaics | Assemble tiles at recorded integer coordinates. Holes inside the scene's canvas have zero fill. Overlaps use the later tile in mosaic-index/directory order, without blending or registration. |
| Missing planes | An incomplete C/Z/T plane grid is rejected; a missing logical plane is not treated as an empty mosaic region. |
| Pyramids | Expose only native levels with verified consistent XY reduction and unchanged C/Z/T sampling. Unsafe reduced levels are warned about and excluded; output pyramids are rebuilt by the existing writers. |

Zero in an unacquired mosaic gap is a declared canvas-fill value, not a measured
intensity. Applications that quantify a whole mosaic must account for its
acquisition coverage. Decode failures and truncated blocks remain errors.
Scalar channels with different stored pixel types are rejected rather than
silently promoted. RGB samples are never inferred to be independent biomarkers.

## Calibration and metadata

Recorded XY and Z distance scales are normalized from CZI meters to micrometers.
Missing, zero, negative, nonfinite, or nonnumeric distance declarations leave the
corresponding physical axis unknown, without blocking pixel access. Invalid
values are logged; conflicting positive declarations still fail. An invalid
duplicate does not establish a usable scale. Both X and Y must be usable to
supply an image pixel size. Export still requires physical XY calibration, either
from the source or through the existing `--pixel-size-x`, `--pixel-size-y`, and
`--pixel-size-unit` overrides. No physical length is invented.
Multi-Z export follows the common rule: a positive physical Z spacing is required,
or the caller must deliberately specify `--z-spacing-ordinal`. Supplying
`--z-spacing-size` provides an explicit physical override in µm by default.

An explicitly recorded regular `Interval` or `TimeSpan` supplies the time step
in seconds. Unknown timing remains unknown. The first adapter does not infer
time scales from `TimeStamps` attachments: their values can be relative seconds
or producer-specific absolute/OLE dates. Multi-time-point export with such an
attachment is refused because its acquisition timing cannot be preserved
reliably. Reading the acquisition and exporting one explicitly selected T plane
remain available. No timezone or absolute-date metadata is copied to outputs.

The adapter keeps interpretation metadata separate from source acquisition
records. Channel names and validated axis calibration can enter the canonical
output; arbitrary CZI XML, paths, user fields, scene descriptions, attachments,
and stage positions are not copied into it. Retained channel names and image
pixels can still contain identifying information. Metadata minimization is not
a deidentification certificate.

`CziInspector` reports attachment names without decoding attachment payloads.
Raw XML is available only at inspection detail 3. These are source diagnostics,
separate from the metadata accepted into an OME image.

## Resource behavior

Reads decode intersecting native subblocks, not whole scenes or full Z/T stacks.
CZI subblocks are the unit of decompression; a small requested region can still
require decoding one large native subblock. Memory use therefore depends on the
input's native block layout as well as the requested region.

`cache_bytes` applies to retained decoded native subblocks and validity masks,
shared by plane views through Omeify's existing byte-budgeted cache. The upstream
cache is disabled to avoid unaccounted duplicate retention. Oversized entries
bypass retention, and `cache_bytes=0` disables it. Source directories, requested
output arrays, file buffers, and active codec scratch are outside this allowance.
It is not a limit on total process memory. Reads on a source session are serialized;
independent source sessions can run in separate application workers. Speculative
prefetch is not enabled for the first CZI adapter.

## Explicit limits

The first adapter supports local, self-contained CZI files with regular intensity
or RGB scenes. It rejects multi-file CZI, topography, complex pixels, alpha-bearing
RGB, and nonsingleton unsupported acquisition axes. It also rejects base-level
stored/logical scaling that would require implicit Airyscan/PALM resampling.
A successful `czifile` read alone does not establish that every acquisition has
a safe Omeify interpretation.

These are source-format limits. Ordinary TIFF/Zarr storage, output verification,
metadata minimization, and overwrite protections retain their existing contracts.
See [development checks](development.md) for real-dependency tests, installed-wheel
verification, and the public-file CZI smoke check.
