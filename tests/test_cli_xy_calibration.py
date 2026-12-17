"""A missing calibration permits raster reads but requires an explicit export scale."""

import numpy as np
import pytest
import tifffile
from click.testing import CliRunner

from omeify import open_image
from omeify.cli import main
from omeify.roi_metadata import load_preserved_rois, verify_preserved_rois


@pytest.mark.parametrize("frames", [1, 2])
def test_explicit_xy_calibration_precedes_roi_export(tmp_path, frames):
    source = tmp_path / "raw.ome.tif"
    output = tmp_path / "calibrated.ome.tif"
    pixels = np.arange(frames * 16 * 16, dtype=np.uint16).reshape(frames, 16, 16)
    xml = f"""<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
      <Image ID="Image:0">
        <Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16"
                SizeX="16" SizeY="16" SizeZ="1" SizeC="1" SizeT="{frames}">
          <Channel ID="Channel:0:0" SamplesPerPixel="1"/>
          <TiffData IFD="0" PlaneCount="{frames}"/>
        </Pixels>
        <ROIRef ID="ROI:0"/>
      </Image>
      <ROI ID="ROI:0"><Union>
        <Rectangle ID="Shape:0" X="1" Y="2" Width="3" Height="4"/>
      </Union></ROI>
    </OME>"""
    tifffile.imwrite(source, pixels, description=xml, photometric="minisblack", metadata=None)
    selection = {} if frames == 1 else {"t": 1}
    with open_image(source, **selection) as image:
        assert image.pixel_size is None
        np.testing.assert_array_equal(image.asarray(), pixels[-1])

    runner = CliRunner()
    args = ["convert", str(source), "-o", str(output), "--preserve-rois", "--tile-size", "16"]
    refused = runner.invoke(main, args)
    assert refused.exit_code == 1
    assert "--pixel-size-x" in refused.output and "--pixel-size-y" in refused.output
    assert not output.exists()

    result = runner.invoke(main, args + ["--pixel-size-x", "400", "--pixel-size-y", "650",
                                        "--pixel-size-unit", "nm"])
    assert result.exit_code == 0, result.output
    verify_preserved_rois(output, load_preserved_rois(source))
    with open_image(output, **selection) as image:
        size = image.pixel_size.converted_to("µm")
        assert (size.x, size.y) == pytest.approx((.4, .65))
        np.testing.assert_array_equal(image.asarray(), pixels[-1])


@pytest.mark.parametrize("bad", ["nan", "inf"])
def test_nonfinite_xy_is_a_cli_usage_error(tmp_path, bad):
    tifffile.imwrite(tmp_path / "source.tif", np.zeros((16, 16), np.uint8))
    result = CliRunner().invoke(main, [
        "convert", str(tmp_path / "source.tif"), "-o", str(tmp_path / "output.tif"),
        "--pixel-size-x", bad, "--pixel-size-y", "1",
    ])
    assert result.exit_code == 2
    assert "positive finite" in result.output
