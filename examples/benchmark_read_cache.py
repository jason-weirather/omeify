"""Compare retained read-cache budgets with deterministic, compressed image I/O.

Run from an installed checkout (Linux/macOS):
    python examples/benchmark_read_cache.py --output cache-benchmark.json

Fixtures are synthetic, not patient images. The OS file cache is deliberately
warmed; each trial starts a fresh Python process and an empty Omeify cache.
Fixture creation, opening, and output hashing are excluded from read timings.
No prefetch is enabled. This measures regional I/O, not a downstream application.
Default temporary fixtures are removed automatically; --data-dir retains them.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MIB = 1024**2
BUDGETS = (64, 256, 512)
CASES = (
    "rgb_scan", "rgb_revisit", "mif_local", "mif_overlap_8ch",
    "mif_overlap_30ch", "mif_scan", "zarr_local", "zarr_revisit", "zarr_overlap",
)


def prepare(directory: Path) -> None:
    import numpy as np
    import tifffile
    import zarr

    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "fixtures.json"
    if manifest.exists():
        return
    targets = (directory / "rgb.ome.tif", directory / "mif.ome.tif",
               directory / "mif.ome.zarr")
    if any(path.exists() for path in targets):
        raise FileExistsError("Incomplete fixtures: use a fresh --data-dir")

    def rgb_tiles():
        yy, xx = np.indices((512, 512), dtype=np.float32)
        for ty in range(16):
            for tx in range(16):
                rng = np.random.default_rng(71000 + ty * 16 + tx)
                texture = (24 * np.sin((xx + tx * 512) / 37)
                           + 19 * np.cos((yy + ty * 512) / 51))
                noise = rng.normal(0, 9, (512, 512))
                yield np.clip(np.stack((190 + texture + noise,
                                       130 + texture * .8 + noise,
                                       170 + texture * .5 + noise), axis=-1),
                              0, 255).astype(np.uint8)

    tifffile.imwrite(targets[0], rgb_tiles(), shape=(8192, 8192, 3), dtype="uint8",
                     ome=True, metadata={"axes": "YXS"}, photometric="rgb",
                     tile=(512, 512), compression="jpeg",
                     compressionargs={"level": 90}, subsampling=(2, 1), maxworkers=1)

    def scalar_tile(c, ty, tx):
        yy, xx = np.indices((1024, 1024), dtype=np.float32)
        rng = np.random.default_rng(91000 + c * 9 + ty * 3 + tx)
        signal = (1400 + c * 61 + 500 * np.sin((xx + tx * 1024) / 71)
                  + 450 * np.cos((yy + ty * 1024) / 83))
        # Structured intensity with noise, quantized to 1/16 intensity units.
        values = np.rint(signal + rng.normal(0, 36, (1024, 1024)))
        return (values.astype(np.float32) / 16).astype(np.float32)

    def scalar_tiles():
        for c in range(30):
            for ty in range(3):
                for tx in range(3):
                    yield scalar_tile(c, ty, tx)

    tifffile.imwrite(targets[1], scalar_tiles(), shape=(30, 3072, 3072),
                     dtype="float32", ome=True, metadata={"axes": "CYX"},
                     photometric="minisblack", tile=(1024, 1024),
                     compression="lzw", predictor=True, maxworkers=1)
    root = zarr.open_group(str(targets[2]), mode="w", zarr_format=3)
    arr = root.create_array("0", shape=(30, 3072, 3072), dtype="float32",
                            chunks=(1, 1024, 1024), dimension_names=("c", "y", "x"),
                            serializer=zarr.codecs.BytesCodec(endian="little"),
                            compressors=[zarr.codecs.ZstdCodec(level=3)])
    for c in range(30):
        for ty in range(3):
            for tx in range(3):
                arr[c, ty*1024:(ty+1)*1024, tx*1024:(tx+1)*1024] = scalar_tile(c, ty, tx)
    root.attrs.update({"ome": {"version": "0.5", "multiscales": [{
        "axes": [{"name": "c", "type": "channel"},
                 {"name": "y", "type": "space", "unit": "micrometer"},
                 {"name": "x", "type": "space", "unit": "micrometer"}],
        "datasets": [{"path": "0", "coordinateTransformations": [
            {"type": "scale", "scale": [1, .5, .5]}]}],
    }]}})
    root.store.close()
    manifest.write_text(json.dumps({
        "rgb": "8192x8192 RGB uint8; 512x512 JPEG 90/422 tiles",
        "mif": "30x3072x3072 float32; 1024x1024 LZW/predictor TIFF tiles",
        "zarr": "same mIF values; NGFF 0.5 / Zarr v3; 1x1024x1024 Zstd-3 chunks",
        "seed_recipe": "71000 + rgb tile index; 91000 + channel*9 + spatial tile index",
    }, indent=2) + "\n")


def requests(case):
    """Return a deterministic trace of (y0, y1, x0, x1, channels)."""
    if case == "rgb_scan":
        return [(y, y+256, x, x+256, None)
                for y in range(0, 8192, 256) for x in range(0, 8192, 256)]
    if case == "rgb_revisit":
        views = [(y, y+2048, x, x+2048, None)
                 for y in (0, 2048, 4096) for x in (0, 2048, 4096, 6144)]
        return views * 3
    if case in {"mif_local", "zarr_local"}:
        return [(100+i*23, 356+i*23, 100+i*17, 356+i*17, None) for i in range(12)]
    if case in {"mif_overlap_8ch", "mif_overlap_30ch", "zarr_overlap"}:
        channels = list(range(8)) if case == "mif_overlap_8ch" else None
        return [(900+i*8, 1156+i*8, 910+i*7, 1166+i*7, channels) for i in range(8)]
    if case == "mif_scan":
        return [(y+128, y+384, x+128, x+384, None)
                for y in (0, 1024, 2048) for x in (0, 1024, 2048)]
    if case == "zarr_revisit":
        return [(128+i*12, 384+i*12, x+128+i*9, x+384+i*9, None)
                for i in range(4) for x in (0, 1024, 2048)]
    raise ValueError(case)


def fixture_path(directory, case):
    name = ("rgb.ome.tif" if case.startswith("rgb") else
            "mif.ome.zarr" if case.startswith("zarr") else "mif.ome.tif")
    return directory / name


def warm_files(path):
    """Read encoded bytes without decoding, before opening the measured reader."""
    paths = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    for file in paths:
        with file.open("rb") as handle:
            while handle.read(4 * MIB):
                pass


def trial(directory, case, budget):
    import zarr

    import omeify

    zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1})
    path = fixture_path(directory, case)
    warm_files(path)
    trace = requests(case)
    kind = "ome_zarr" if case.startswith("zarr") else "ome_tiff"
    digest = hashlib.blake2b(digest_size=16)
    elapsed, timings = 0., []
    with omeify.open_dataset(path, input_format=kind, cache_bytes=budget*MIB) as dataset:
        before = dataset.cache_info()
        with dataset.plane() as image:
            for y0, y1, x0, x1, channels in trace:
                began = time.perf_counter()
                pixels = image.read_region(y0, y1, x0, x1, channels=channels)
                seconds = time.perf_counter() - began
                elapsed += seconds
                timings.append(seconds)
                # Full returned pixel checksum, deliberately outside read timing.
                digest.update(memoryview(pixels).cast("B"))
                del pixels
        info = dataset.cache_info()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mib = peak / (MIB if sys.platform == "darwin" else 1024)
    return {"case": case, "budget_mib": budget, "read_seconds": elapsed,
            "request_seconds": timings, "requests": len(trace), "peak_rss_mib": peak_mib,
            "pixel_digest": digest.hexdigest(), "cache_before": before, "cache_after": info,
            "omeify_source": str(Path(omeify.__file__).resolve())}


def run(directory, output, repeats):
    script = str(Path(__file__).resolve())
    env = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "BLOSC_NTHREADS"):
        env[key] = "1"
    subprocess.run([sys.executable, script, "--data-dir", str(directory), "--prepare"],
                   env=env, check=True)
    rows = []
    report = {"method": __doc__, "platform": platform.platform(),
              "python": sys.version, "cpu_count": os.cpu_count(), "repeats": repeats,
              "versions": {name: importlib.metadata.version(name) for name in
                           ("omeify", "numpy", "tifffile", "imagecodecs", "zarr")},
              "fixtures": json.loads((directory / "fixtures.json").read_text()),
              "fixture_bytes": {name: sum(p.stat().st_size for p in path.rglob("*")
                                          if p.is_file()) if path.is_dir() else path.stat().st_size
                                for name in ("rgb.ome.tif", "mif.ome.tif", "mif.ome.zarr")
                                for path in [directory / name]}, "trials": rows}
    for repeat in range(repeats):
        order = BUDGETS[repeat % 3:] + BUDGETS[:repeat % 3]
        for case in CASES:
            for budget in order:
                result = subprocess.run(
                    [sys.executable, script, "--data-dir", str(directory),
                     "--case", case, "--budget-mib", str(budget)],
                    env=env, check=True, capture_output=True, text=True)
                row = json.loads(result.stdout)
                row["repeat"] = repeat + 1
                rows.append(row)
                output.write_text(json.dumps(report, indent=2) + "\n")
                print(f"{repeat+1}/{repeats} {case:20s} {budget:3d} MiB "
                      f"{row['read_seconds']:7.3f}s "
                      f"loads={row['cache_after']['loads']:5d} "
                      f"RSS={row['peak_rss_mib']:.0f} MiB", flush=True)
    summary = []
    for case in CASES:
        case_rows = [r for r in rows if r["case"] == case]
        if len({r["pixel_digest"] for r in case_rows}) != 1:
            raise AssertionError(f"Returned pixels differ across trials: {case}")
        for budget in BUDGETS:
            selected = [r for r in case_rows if r["budget_mib"] == budget]
            info = selected[0]["cache_after"]
            assert all(r["cache_after"]["resident_bytes"] <= budget*MIB for r in selected)
            for key in ("loads", "hits", "evictions", "resident_bytes"):
                if len({r["cache_after"][key] for r in selected}) != 1:
                    raise AssertionError(f"Cache counters differ: {case}/{budget}/{key}")
            summary.append({"case": case, "budget_mib": budget,
                            "median_seconds": statistics.median(
                                r["read_seconds"] for r in selected),
                            "min_seconds": min(r["read_seconds"] for r in selected),
                            "max_seconds": max(r["read_seconds"] for r in selected),
                            "median_peak_rss_mib": statistics.median(
                                r["peak_rss_mib"] for r in selected),
                            "loads": info["loads"], "hits": info["hits"],
                            "evictions": info["evictions"],
                            "retained_mib": info["resident_bytes"]/MIB})
    report["summary"] = summary
    report["pixel_digests_match"] = True
    output.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("cache-benchmark.json"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--prepare", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--budget-mib", type=int, choices=BUDGETS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.prepare:
        prepare(args.data_dir)
    elif args.case:
        print(json.dumps(trial(args.data_dir, args.case, args.budget_mib)))
    elif args.data_dir:
        run(args.data_dir.resolve(), args.output.resolve(), args.repeats)
    else:
        with tempfile.TemporaryDirectory(prefix="omeify-cache-bench-") as tmp:
            run(Path(tmp), args.output.resolve(), args.repeats)


if __name__ == "__main__":
    main()
