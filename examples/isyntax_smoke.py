"""Compare local iSyntax slides with direct pyisyntax and an ICC-managed export.

Run with an installed Omeify using python examples/isyntax_smoke.py slide.isyntax
or supply several local files. This check downloads and retains no slide data.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from isyntax import ISyntax
from PIL import Image, ImageCms

from omeify import IsyntaxInspector, crop, open_image


def check(path: Path) -> None:
    report = IsyntaxInspector(path, detail=2).report
    with ISyntax.open(path) as native, open_image(path) as image:
        assert len(image.levels) == native.level_count
        assert image.pixel_size is not None
        np.testing.assert_allclose(
            [image.pixel_size.x, image.pixel_size.y], [native.mpp_x, native.mpp_y], rtol=1e-6,
        )
        raw = bytes(native.read_icc_profile() or b"")
        profile = image.icc_profile or b""
        assert report["scanned_images"][0]["icc_bytes"] == len(raw)
        assert profile == raw or profile == raw.ljust((len(raw) + 3) & ~3, b"\0")
        for i, (width, height) in enumerate(native.level_dimensions):
            level = image.levels[i]
            assert level.shape == (height, width, 3)
            assert level.downsample_yx == (native.level_downsamples[i],) * 2
            w, h = min(width, 131), min(height, 97)
            for x, y in [(0, 0), ((width-w)//2, (height-h)//2), (width-w, height-h)]:
                region = image.read_region(y, y+h, x, x+w, level=i)
                rgba = native.read_region(x, y, w, h, level=i)
                assert np.all(rgba[..., 3] == 255)
                np.testing.assert_array_equal(region, rgba[..., :3])

        # Find an informative patch on sparse slides using the coarsest raster.
        thumb = image.asarray(level=i)
        ty, tx = np.unravel_index(thumb.astype(float).mean(axis=2).argmin(), (height, width))
        width, height = native.dimensions
        w, h = min(317, width), min(263, height)
        x = min(width - w, max(0, int(tx) * (1 << i) - w // 2))
        y = min(height - h, max(0, int(ty) * (1 << i) - h // 2))
        rgb = native.read_region(x, y, w, h)[..., :3]
        np.testing.assert_array_equal(image.read_region(y, y+h, x, x+w), rgb)
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "crop.ome.tif"
            crop(path, output, bounds=(x, y, x+w, y+h), compression="Deflate", pyramid_levels=0)
            with open_image(output) as result:
                expected = Image.fromarray(rgb)
                if profile:
                    expected = ImageCms.profileToProfile(
                        expected, io.BytesIO(profile), io.BytesIO(result.icc_profile),
                        renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
                    )
                np.testing.assert_array_equal(result.asarray(), np.asarray(expected))
                assert result.pixel_size == image.pixel_size
        print(f"{path.name} ({report['format_version']}) passed {len(image.levels)} levels "
              f"and RGB crop at ({x}, {y})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slides", type=Path, nargs="+")
    for slide in parser.parse_args().slides:
        check(slide)
