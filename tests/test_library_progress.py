"""Call-local progress on real file writes, independently of CLI logging."""
import logging

import numpy as np
import pytest
import tifffile

from omeify import (
    ConcatSeries,
    OMETiffWriter,
    append_rgb,
    concat,
    convert,
    crop,
    extract_rgb,
    mutate,
    open_image,
)


@pytest.fixture
def images(tmp_path):
    panel = tmp_path / "panel.ome.tif"
    rgb = tmp_path / "rgb.ome.tif"
    cal = dict(PhysicalSizeX=0.5, PhysicalSizeY=0.5)
    tifffile.imwrite(panel, np.arange(1024, dtype="float32").reshape(32, 32),
                     metadata=dict(axes="YX", **cal))
    tifffile.imwrite(rgb, np.full((32, 32, 3), (63, 121, 251), dtype="uint8"),
                     photometric="rgb", metadata=dict(axes="YXS", **cal))
    return panel, rgb


def test_append_extract_quiet_verbose_and_quiet_again(images, tmp_path, capsys):
    panel, rgb = images
    quiet = tmp_path / "quiet.ome.tif"
    loud = tmp_path / "loud.ome.tif"
    append_rgb(panel, rgb, quiet)
    assert capsys.readouterr() == ("", "")
    logger = logging.getLogger("omeify")
    before = (logger.level, logger.propagate, logger.handlers[:])
    report = append_rgb(panel, rgb, loud, verbose=True, tile_size=16, pyramid_levels=1)
    out, err = capsys.readouterr()
    assert not out and "Streaming image and pyramid" in err and "100%" in err
    assert "20/20" in err  # Four channels, each with four base tiles and one reduced.
    assert report["encoding"] == "native"
    assert before == (logger.level, logger.propagate, logger.handlers)
    np.testing.assert_array_equal(tifffile.imread(quiet), tifffile.imread(loud))
    recovered = tmp_path / "recovered.ome.tif"
    extract_rgb(loud, recovered, verbose=True)
    assert "100%" in capsys.readouterr().err
    np.testing.assert_array_equal(tifffile.imread(recovered), tifffile.imread(rgb))
    extract_rgb(quiet, tmp_path / "quiet-rgb.ome.tif", verbose=False)
    assert capsys.readouterr() == ("", "")


def test_other_workflows(images, tmp_path, capsys):
    panel, _ = images
    convert(panel, tmp_path / "out.ome.zarr", output_format="ome_zarr", verbose=True)
    assert "Writing OME-Zarr level 0" in capsys.readouterr().err
    crop(panel, tmp_path / "crop.ome.tif", bounds=(0, 0, 24, 24), verbose=True)
    assert "100%" in capsys.readouterr().err
    mutate(panel, tmp_path / "mutated.ome.tif", float32_mantissa_bits=11, verbose=True)
    assert "100%" in capsys.readouterr().err
    concat([ConcatSeries(panel, 0)], tmp_path / "collection.ome.tif", verbose=True)
    assert "100%" in capsys.readouterr().err


def test_failed_writer_closes_progress_and_restores_defaults(images, tmp_path, monkeypatch, capsys):
    import tqdm.auto

    panel, _ = images
    writer = OMETiffWriter(tmp_path / "output.ome.tif")
    bars = []
    original = tqdm.auto.tqdm

    def track(**kwargs):
        bar = original(**kwargs)
        bars.append(bar)
        return bar

    def fail(*args, **kwargs):
        raise RuntimeError("read failed")

    monkeypatch.setattr(tqdm.auto, "tqdm", track)
    with open_image(panel) as image:
        with pytest.raises(TypeError, match="verbose"):
            writer.write(image, verbose="False")
        with monkeypatch.context() as patch:
            patch.setattr(image, "read_region", fail)
            with pytest.raises(RuntimeError, match="read failed"):
                writer.write(image, verbose=True)
        assert bars and all(bar.disable and bar.n < bar.total for bar in bars)
        capsys.readouterr()
        writer.write(image)
        assert capsys.readouterr() == ("", "")


def test_stack_progress_counts_rgb_blocks_per_level(tmp_path, capsys):
    from omeify import AxisInfo, ImageDataset, OMEZarrWriter, PixelSize

    stack = np.zeros((1, 3, 19, 21, 3), dtype="uint8")
    with ImageDataset.from_array(
        stack, axes="TZYXS", image_type="rgb", pixel_size=PixelSize(0.5, 0.5, "µm"),
        axis_info=(AxisInfo("Z", 3, "space", "µm", 2, 0),),
    ) as dataset:
        writer = OMEZarrWriter(tmp_path / "stack.ome.zarr", tile_size=16, pyramid_levels=1)
        writer.write_dataset(dataset, chunk_z=2, verbose=True)
    progress = capsys.readouterr().err
    # Two depth blocks, four XY tiles. Reduced level writes three colors separately.
    assert "8/8" in progress and "6/6" in progress
