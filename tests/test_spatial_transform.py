"""Working-grid coordinates are independent of storage and session lifetime."""
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from omeify.io.pixel_size import PixelSize
from omeify.io.spatial import SpatialTransform


@pytest.fixture
def mapping():
    return SpatialTransform((1024, 2048), PixelSize(500, 250, "nm"), (4, 2), (120, 80))


def test_identity_and_immutability():
    scale = [1, 1]
    transform = SpatialTransform([4, 7], scale_yx=scale)
    scale[0] = 9
    assert transform.is_native
    assert transform.native_shape_yx == (4, 7)
    assert transform.scale_yx == (1, 1)
    assert hash(transform) == hash(SpatialTransform((4, 7)))
    with pytest.raises(FrozenInstanceError):
        transform.offset_yx = (8, 10)
    assert not SpatialTransform((4, 7), offset_yx=(0, 1)).is_native
    assert not SpatialTransform((4, 7), scale_yx=(0.5, 1)).is_native


def test_continuous_xy_points_and_anchors(mapping):
    assert mapping.physical_unit == "µm"
    assert mapping.points((10, 2), source="local", target="native") == (100.0, 128.0)
    assert mapping.points((10, 2), source="local", target="physical") == (50.0, 32.0)
    assert mapping.points((0, 0), source="local", target="native", anchor="center") == (
        80.5, 121.5,
    )
    center = mapping.points((0, 0), source="local", target="physical", anchor="center")
    assert center == (40.5, 30.5)
    assert mapping.points(center, source="physical", target="local", anchor="center") == (0, 0)
    assert mapping.points((20, 15), source="physical", target="local") == (-20, -15)


@pytest.mark.parametrize("source", ["local", "native", "physical"])
@pytest.mark.parametrize("target", ["local", "native", "physical"])
@pytest.mark.parametrize("anchor", ["edge", "center"])
def test_vectorized_round_trip(mapping, source, target, anchor):
    vertices = np.arange(24, dtype=float).reshape(3, 4, 2) * 0.125
    expected = vertices.copy()
    mapped = mapping.points(vertices, source=source, target=target, anchor=anchor)
    assert mapped.shape == expected.shape and not np.shares_memory(vertices, mapped)
    restored = mapping.points(mapped, source=target, target=source, anchor=anchor)
    np.testing.assert_array_equal(restored, expected)
    np.testing.assert_array_equal(vertices, expected)


def test_discrete_pixel_assignment(mapping):
    # A local center falls exactly on shared edges in the finer native grid.
    assert mapping.indices((0, 0), source="local", target="native") == (81, 122)
    assert mapping.indices((81, 122), source="native", target="local") == (0, 0)
    assert mapping.indices((39.9, 29.5), source="physical", target="local") == (-1, -1)
    points = np.array([[80, 120], [81, 123], [82, 124]])
    result = mapping.indices(points, source="native", target="local")
    assert result.dtype == np.int64
    np.testing.assert_array_equal(result, [[0, 0], [0, 0], [1, 1]])
    np.testing.assert_array_equal(points[0], [80, 120])
    assert mapping.indices(np.empty((0, 2), int), source="native", target="local").shape == (0, 2)
    with pytest.raises(ValueError, match="target"):
        mapping.indices((0, 0), source="native", target="physical")
    with pytest.raises(TypeError, match="integers"):
        mapping.indices((0.1, 0), source="local", target="native")


def test_bounds_axis_order_and_rounding(mapping):
    assert mapping.bounds((1, 5, 3, 7), source="local", target="native") == (124, 140, 86, 94)
    assert mapping.bounds((1, 5, 3, 7), source="local", target="physical") == (31, 35, 43, 47)
    kwargs = dict(source="native", target="local")
    rect = (119, 126, 79, 85)
    assert mapping.bounds(rect, **kwargs) == (-1, 2, -1, 3)
    assert mapping.bounds(rect, **kwargs, rounding="inside") == (0, 1, 0, 2)
    assert mapping.bounds(rect, **kwargs, rounding="nearest") == (0, 2, 0, 3)
    with pytest.raises(ValueError, match="exact"):
        mapping.bounds(rect, **kwargs, rounding="exact")
    assert mapping.bounds((121, 121, 80, 80), **kwargs) == (0, 0, 0, 0)
    assert mapping.bounds((121, 122, 81, 81), **kwargs, rounding="inside") == (1, 1, 1, 1)


def test_decimal_rounding_near_edges():
    view = SpatialTransform((200_000, 200_000), PixelSize(0.1, 0.3, "µm"), (1.3, 2.1),
                            (10_000, 150_000))
    # (native edge * spacing) / spacing can deviate by a few ULPs. Subtracting
    # large crop offsets must not turn such noise into a neighboring pixel.
    region = (1, 3, 2, 7)
    physical = view.bounds(region, source="local", target="physical")
    for rounding in ("cover", "inside", "nearest", "exact"):
        assert view.bounds(physical, source="physical", target="local", rounding=rounding) == region
    assert view.indices((.3, .9), source="physical", target="native") == (3, 3)
    assert view.bounds((.45, .75, .15, .25), source="physical", target="native",
                       rounding="nearest") == (2, 3, 2, 3)
    with pytest.raises(ValueError, match="exact"):
        view.bounds((0, .8999999, 0, 1), source="physical", target="native", rounding="exact")


@pytest.mark.parametrize("field", ["scale_yx", "offset_yx"])
def test_partial_geometry(field):
    transform = SpatialTransform((120, 210), PixelSize(0.5, 0.25, "µm"), **{field: None})
    assert not transform.is_native
    assert transform.points((1, 1), source="local", target="local") == (1, 1)
    assert transform.points((8, 8), source="native", target="physical") == (4, 2)
    with pytest.raises(ValueError, match="Unknown"):
        transform.points((1, 1), source="native", target="local")
    with pytest.raises(ValueError, match="Unknown"):
        transform.bounds((0, 8, 0, 9), source="local", target="physical")


def test_missing_calibration():
    transform = SpatialTransform((6, 8), scale_yx=(2, 0.5))
    assert transform.points((2, 3), source="local", target="native") == (1, 6)
    with pytest.raises(ValueError, match="calibration"):
        transform.bounds((0, 8, 0, 9), source="physical", target="local")


@pytest.mark.parametrize("invalid", [
    {"native_shape_yx": (0, 7)}, {"native_shape_yx": (4.5, 7)},
    {"native_pixel_size": (1, 2)}, {"scale_yx": (0, 2)}, {"scale_yx": (1, -0.5)},
    {"offset_yx": [1]}, {"scale_yx": (1, np.nan)}, {"offset_yx": (1, np.inf)},
    {"offset_yx": (True, 1)}, {"scale_yx": (1, "two")},
])
def test_invalid_geometry(invalid):
    with pytest.raises((ValueError, TypeError)):
        SpatialTransform(**({"native_shape_yx": (2, 2)} | invalid))


def test_invalid_arguments(mapping):
    with pytest.raises(TypeError):
        mapping.points((1, 2), target="native")
    with pytest.raises(TypeError):
        mapping.points((1, 2), source="native")
    with pytest.raises(ValueError, match="source"):
        mapping.points((1, 2), source="stage", target="native")
    with pytest.raises(ValueError, match="anchor"):
        mapping.points((1, 2), source="local", target="native", anchor="pixel")
    with pytest.raises(ValueError, match="shape"):
        mapping.points((1, 2, 3), source="native", target="local")
    with pytest.raises(ValueError, match="finite"):
        mapping.points((np.nan, 2), source="native", target="local")
    with pytest.raises(ValueError, match="ordered"):
        mapping.bounds((0, 5, 3, 2), source="local", target="native")
    with pytest.raises(ValueError, match="rounding"):
        mapping.bounds((0, 5, 2, 3), source="local", target="native", rounding="truncate")
