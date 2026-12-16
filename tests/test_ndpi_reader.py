"""Hamamatsu interpretation, geometry and regional access across real TIFF handles."""
import numpy as np
import pytest
import tifffile
from ndpi_helpers import write_ndpi, write_set

from omeify import PixelSize, convert
from omeify.io import NDPIReader, NDPISReader
from omeify.io import PyramidWarning
from omeify.io.source_reader import source_reader
from omeify.reports import validate_report


@pytest.mark.parametrize("emission,band", [(455, 2), (490, 2), (491, 1), (580, 1), (581, 0)])
def test_orphan_and_set_use_identical_optical_sample(tmp_path, emission, band):
    rgb = np.arange(32 * 44 * 3, dtype=np.uint8).reshape(32, 44, 3)
    path = write_ndpi(tmp_path / "not-a-channel-label.ndpi", rgb, emission=emission, mode=1,
                      levels=[(rgb[::2, ::2], 10)])
    index = write_set(tmp_path / "slide.ndpis", path)
    with NDPIReader(path) as single, NDPISReader(index) as group:
        for image in (single, group):
            assert image.channel_names == ("Channel 1",)
            assert image.channels[0].source_metadata["sample"] == "RGB"[band]
            assert image.shape == (1, 32, 44)
            assert image._source._block_cache.info()["loads"] == 0
            np.testing.assert_array_equal(image.asarray(), rgb[None, ..., band])
            np.testing.assert_array_equal(image.asarray(level=1), rgb[None, ::2, ::2, band])


def test_selection_is_lazy_ordered_and_uses_one_segment_cache(tmp_path):
    values = np.arange(3 * 32 * 33, dtype=np.uint16).reshape(3, 32, 33)
    paths = [write_ndpi(tmp_path / f"{i}.ndpi", arr, name=f"C{i}", mode=17)
             for i, arr in enumerate(values)]
    manifest = write_set(tmp_path / "stack.ndpis", *paths)
    image = source_reader(manifest, input_format="ndpis", cache_bytes=4096)
    with image:
        assert image.backing_paths == (manifest, *paths)
        result = image.read_region(4, 10, 6, 30, channels=[2, 0, 2])
        np.testing.assert_array_equal(result, values[[2, 0, 2], 4:10, 6:30])
        info = image._source._block_cache.info()
        assert info["loads"] == 4 and info["hits"] == 2
        assert 0 < info["resident_bytes"] <= 4096
        old = image.channels[0]
        handles = [f.filehandle for f in image._source.files]
    assert all(f.closed for f in handles)
    with image, pytest.raises(RuntimeError):
        old.asarray()


def test_shading_scope_and_band_fallback(tmp_path):
    rgb = np.arange(19 * 30 * 3, dtype=np.uint8).reshape(19, 30, 3)
    shading = ("Name=DoNotUse\r\n;NDP Shading Data\r;Name=Signal\r;TransmittanceR=-"
               "\r;TransmittanceG=20%\r;TransmittanceB=-\r\nOther=Private")
    fields = [(65449, "s", 0, shading, False)]
    file = write_ndpi(tmp_path / "single.ndpi", rgb, mode=1, extra=fields)
    with NDPIReader(file) as reader:
        assert reader.channel_names == ("Signal",)
        assert "Private" not in str(reader.channels[0].source_metadata)
        np.testing.assert_array_equal(reader.channels[0].asarray(), rgb[..., 1])
    bad = write_ndpi(tmp_path / "ambiguous.ndpi", rgb, mode=1, extra=fields, emission=455)
    with pytest.raises(ValueError, match="Conflicting"):
        NDPIReader(bad).open()


def test_do_not_promote_ambiguous_rgb_to_a_measurement(tmp_path):
    rgb = np.zeros((12, 24, 3), np.uint8)
    path = write_ndpi(tmp_path / "rgb.ndpi", rgb, mode=0, name="Slide name")
    with NDPIReader(path) as reader:
        assert reader.channel_names == ("RGB",)
        assert reader.axes == "YXS"
    with pytest.raises(ValueError, match="unambiguous"):
        NDPISReader(write_set(tmp_path / "bad.ndpis", path)).open()
    with pytest.raises(ValueError, match="unambiguous"):
        NDPIReader(write_ndpi(tmp_path / "missing.ndpi", rgb, mode=1)).open()


def test_calibration_and_associated_images(tmp_path):
    plane = np.zeros((48, 64), np.uint16)
    path = write_ndpi(tmp_path / "main.ndpi", plane, resolution=None,
                      levels=[(plane[::2, ::2], 10), (plane[::4, ::4], -1), (plane, -2)])
    with NDPIReader(path) as reader:
        assert reader.pixel_size is None
        assert len(reader.levels) == 2 and reader.levels[1].downsample_yx == (2, 2)
    with NDPIReader(path, pixel_size=PixelSize(0.5, 0.6, "µm")) as reader:
        assert reader.levels[1].pixel_size == PixelSize(1, 1.2, "µm")
    with pytest.raises(IndexError, match="series 0"):
        NDPIReader(path, series=1).open()
    with pytest.raises(ValueError, match="physical pixel size"):
        convert(path, tmp_path / "uncalibrated.ome.tif", input_format="ndpi")


@pytest.mark.parametrize("defect", ["shape", "dtype", "calibration", "offset", "focus", "missing"])
def test_inconsistent_members_fail_and_release_handles(tmp_path, monkeypatch, defect):
    p = np.zeros((16, 20), np.uint16)
    a = write_ndpi(tmp_path / "x.ndpi", p)
    opts = {
        "offset": dict(extra=[(65422, "i", 1, 400, False)]),
        "focus": dict(focus=-100),
        "calibration": dict(resolution=(19999, 20000)),
        "missing": dict(resolution=None),
    }
    b = write_ndpi(tmp_path / "y.ndpi", {"shape": p[1:], "dtype": p.astype("B")}.get(defect, p),
                   **opts.get(defect, {}))
    image = NDPISReader(write_set(tmp_path / "group.ndpis", a, b))
    handles = []
    load = image._source._load_file

    def track(tiff):
        handles.extend(f.filehandle for f in image._source.files)
        load(tiff)

    monkeypatch.setattr(image._source, "_load_file", track)
    with pytest.raises((ValueError, TypeError)):
        image.open()
    assert not image.is_open and len(handles) == 2 and all(h.closed for h in handles)


def test_invalid_reduction_isolated_from_native(tmp_path):
    p = np.zeros((60, 60), np.uint8)
    a = write_ndpi(tmp_path / "a.ndpi", p, levels=[(p[::2, ::2], 10)])
    b = write_ndpi(tmp_path / "b.ndpi", p)
    path = write_set(tmp_path / "x.ndpis", a, b)
    with pytest.warns(PyramidWarning, match="Missing NDPIS channel"), NDPISReader(path) as image:
        assert len(image.levels) == 1
        np.testing.assert_array_equal(image.asarray(), np.stack([p, p]))
        with pytest.raises(IndexError):
            image.asarray(level=1)


def test_focus_selection_is_explicit_and_sorted_by_position(tmp_path):
    arr = np.zeros((24, 36), np.uint8)
    members = []
    for c in (0, 1):
        path = write_ndpi(tmp_path / f"{c}.ndpi", arr + c + 30,
                          levels=[(arr + c + 10, 20), (arr + c + 20, 20)])
        with tifffile.TiffFile(path, mode="r+") as tiff:
            for page, offset in zip(tiff.pages, (100, -100, 0), strict=True):
                page.tags[65424].overwrite(offset)
        members.append(path)
    manifest = write_set(tmp_path / "stack.ndpis", *members)
    for cls, src in [(NDPIReader, members[0]), (NDPISReader, manifest)]:
        with pytest.raises(ValueError, match="--z-index"):
            cls(src).open()
        with pytest.raises(IndexError, match="z=3"):
            cls(src, z=3).open()
        for z in range(3):
            with cls(src, z=z) as image:
                assert image.plane_selection.z == z and image.plane_selection.t is None
                np.testing.assert_array_equal(image.channels[0].asarray(), arr + (z + 1) * 10)
                assert image.channels[0].source_metadata["focus_nm"] == 100 * (z - 1)
    dst = tmp_path / "focus.ome.tif"
    report = convert(manifest, dst, input_format="ndpis", z=1, pyramid_levels=0)
    validate_report(report, "conversion_report.schema.json")
    assert report["options"]["z"] == 1
    np.testing.assert_array_equal(tifffile.imread(dst), np.stack([arr + 20, arr + 21]))


def test_chromophore_label_mismatch_excludes_reduced_image(tmp_path):
    plane = np.zeros((32, 64), np.uint16)
    path = write_ndpi(tmp_path / "channel.ndpi", plane, name="SignalA",
                      levels=[(plane[::2, ::2], 10)])
    with tifffile.TiffFile(path, mode="r+") as tiff:
        tiff.pages[1].tags[65434].overwrite("SignalB")
    with pytest.warns(PyramidWarning, match="channel metadata"), NDPIReader(path) as reader:
        assert reader.channel_names == ("SignalA",)
        assert len(reader.levels) == 1


def test_rejects_unsupported_capture_and_invalid_plane_requests(tmp_path):
    array = np.zeros((16, 16, 3), np.uint8)
    path = write_ndpi(tmp_path / "mode.ndpi", array, mode=5)
    with pytest.raises(ValueError, match="CaptureMode"):
        NDPIReader(path).open()
    with pytest.raises(ValueError, match="time"):
        source_reader(path, input_format="ndpi", t=1)
    with pytest.raises(TypeError, match="integer"):
        NDPIReader(path, z=True)
    with pytest.raises(ValueError, match="conflicts"):
        NDPIReader(write_ndpi(tmp_path / "conflict.ndpi", array, mode=0, emission=455)).open()


def test_plain_tiff_cannot_be_reinterpreted_by_the_profile(tmp_path):
    path = tmp_path / "plain.tif"
    tifffile.imwrite(path, np.zeros((17, 18), np.uint16))
    with pytest.raises(ValueError, match="Hamamatsu"):
        NDPIReader(path).open()
