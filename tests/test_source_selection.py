"""File selectors remain stable across sessions and ordinary grid changes."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
import tifffile

from omeify import MultichannelImage, SourceSelection, open_dataset, open_image


def test_source_selection_survives_views_and_closing(tmp_path):
    path = tmp_path / "stack.ome.tif"
    data = np.zeros((2, 3, 16, 24), dtype=np.uint16)
    with tifffile.TiffWriter(path, ome=True) as writer:
        for value in (1, 2):
            writer.write(data + value, photometric="minisblack", metadata={"axes": "TZYX"})
    with (open_image(path, series=1, z=2, t=1) as original,
          original.crop(2, 10, 4, 20) as crop,
          crop.with_metadata(channel_names=["DNA"]) as view):
        saved = original.source_selection
        assert saved == SourceSelection("ome_tiff", 1, "", 2, 1, 0)
        assert view.source_selection == saved
        assert crop.source_selection == saved
        assert not view.transform.is_native
    with pytest.raises(RuntimeError):
        _ = view.source_selection
    with pytest.raises(FrozenInstanceError):
        saved.series = 0
    with (open_dataset(path, series=1) as dataset,
          dataset.plane(z=2, t=1) as plane):
        assert plane.source_selection == saved
        assert plane.plane_selection.z == 2
        with (dataset.select(z=2, t=1) as subset,
              subset.plane() as relative):
            # Local index zero on this subset cannot be used to reopen the parent.
            assert relative.source_selection is None


def test_array_has_no_file_selection():
    with MultichannelImage.from_array(np.zeros((16, 16), np.uint8), axes="YX") as image:
        assert image.source_selection is None
