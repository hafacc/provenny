"""Test the zone arc-arrangement: areas, emptiness, and boundary loops."""

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from provenny import Ellipse, proportional_venn_array
from provenny._zone import zone


def _circles(*rows: tuple[float, float, float]) -> NDArray[np.float64]:
    """Build a circle layout as canonical ellipse rows: equal axes, zero angle."""
    return np.array([[cx, cy, radius, radius, 0.0] for cx, cy, radius in rows])


def _two_circles() -> NDArray[np.float64]:
    return _circles((0.0, 0.0, 1.0), (1.0, 0.0, 1.0))


def test_zone_areas_match_targets() -> None:
    """Realized zone areas match the target subset areas the layout was built for."""
    areas = np.array([math.pi, math.pi, 0.6])  # |A|, |B|, |A & B|
    shapes = proportional_venn_array(areas, rng=np.random.default_rng(0))
    both = zone(shapes, np.array([True, True]))
    a_only = zone(shapes, np.array([True, False]))
    b_only = zone(shapes, np.array([False, True]))
    assert both is not None and a_only is not None and b_only is not None
    assert math.isclose(both.area, 0.6, rel_tol=1e-3)
    assert math.isclose(a_only.area, math.pi - 0.6, rel_tol=1e-3)
    assert math.isclose(b_only.area, math.pi - 0.6, rel_tol=1e-3)


def test_disjoint_intersection_zone_is_none() -> None:
    """A zone with no interior (disjoint sets' intersection) returns None."""
    shapes = _circles((0.0, 0.0, 1.0), (5.0, 0.0, 1.0))
    assert zone(shapes, np.array([True, True])) is None


def test_zone_rejects_a_layout_that_is_not_canonical_ellipses() -> None:
    """The canonical (n, 5) rows the solver returns are the only input; nothing is fixed up."""
    with pytest.raises(ValueError, match=r"\(n, 5\)"):
        zone(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]]), np.array([True, True]))
    with pytest.raises(ValueError, match="canonical"):
        zone(np.array([[0.0, 0.0, 0.7, 1.5, 0.2]]), np.array([True]))


def test_zone_does_not_freeze_the_callers_layout() -> None:
    """The arcs own their rows, so a caller's array stays writable after a zone."""
    shapes = _two_circles()
    assert zone(shapes, np.array([True, True])) is not None
    shapes[0, 0] = 0.5  # still writable


def test_empty_collection_raises() -> None:
    """The all-false mask (the exterior) is not a zone."""
    with np.testing.assert_raises(ValueError):
        zone(_two_circles(), np.array([False, False]))


def test_zone_center_is_inside_the_zone() -> None:
    """The label point lands inside the intersection."""
    both = zone(_two_circles(), np.array([True, True]))
    assert both is not None
    center_x, center_y = both.center
    assert center_x**2 + center_y**2 <= 1.0
    assert (center_x - 1.0) ** 2 + center_y**2 <= 1.0


def test_near_coincident_sets_are_robust() -> None:
    """Near-coincident circles stay stable despite the kernel's near-singular pencil."""
    for eps in (1e-8, 1e-6, 1e-4):
        both = zone(_circles((0.0, 0.0, 1.0), (eps, 0.0, 1.0)), np.array([True, True]))
        assert both is not None
        assert math.isclose(both.area, math.pi, rel_tol=1e-3)


def test_coincident_sets_do_not_crash() -> None:
    """Two identical ellipses (equal sets) collapse rather than crashing the kernel."""
    circles = _circles((0.0, 0.0, 1.0), (0.0, 0.0, 1.0))  # A == B
    both = zone(circles, np.array([True, True]))
    assert both is not None
    assert math.isclose(both.area, math.pi, rel_tol=1e-6)  # the shared disk
    # inside A and outside its twin B is a contradiction -> empty
    assert zone(circles, np.array([True, False])) is None


def test_coincident_detection_is_geometric() -> None:
    """The same circle stored with a different angle still collapses (form, not row)."""
    diff = np.array([[0.0, 0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0, 0.7]])
    both = zone(diff, np.array([True, True]))
    assert both is not None
    assert math.isclose(both.area, math.pi, rel_tol=1e-6)
    assert zone(diff, np.array([True, False])) is None


def test_zone_center_is_lazy_and_cached() -> None:
    """The center is computed on first access and cached (same object thereafter)."""
    both = zone(_two_circles(), np.array([True, True]))
    assert both is not None
    first = both.center
    assert both.center is first


def test_single_set_zone_bounds_match_the_ellipse() -> None:
    """A one-set zone is the whole ellipse, so its bounds equal the ellipse's closed form."""
    row = np.array([0.5, -0.3, 2.0, 1.0, 0.7])
    whole = zone(row[np.newaxis], np.array([True]))
    assert whole is not None
    assert np.allclose(whole.bounds, Ellipse(row).bounds)


def test_intersection_bounds_enclose_the_boundary_tightly() -> None:
    """The lens bounds contain every boundary sample and are touched on all four sides."""
    both = zone(_two_circles(), np.array([True, True]))
    assert both is not None
    points = np.concatenate(both.sample(2000))
    min_x, min_y, max_x, max_y = both.bounds
    assert points[:, 0].min() >= min_x and points[:, 0].max() <= max_x
    assert points[:, 1].min() >= min_y and points[:, 1].max() <= max_y
    assert np.isclose(points[:, 0].min(), min_x, atol=1e-3)
    assert np.isclose(points[:, 0].max(), max_x, atol=1e-3)
    assert np.isclose(points[:, 1].min(), min_y, atol=1e-3)
    assert np.isclose(points[:, 1].max(), max_y, atol=1e-3)


def test_zone_svg_path_is_wellformed() -> None:
    """The intersection boundary exports as a closed svg path."""
    both = zone(_two_circles(), np.array([True, True]))
    assert both is not None
    path = both.svg_path()
    assert path.startswith("M") and path.endswith("Z")


@pytest.mark.parametrize("scale", [1e-6, 1e-4, 1.0, 1e4, 1e6])
@pytest.mark.parametrize("offset", [0.0, 1e3])
def test_zones_do_not_depend_on_scale_or_position(scale: float, offset: float) -> None:
    """Zone areas and label points survive scaling and moving the whole layout."""
    layout = np.array(
        [
            [0.0, 0.0, 1.0, 0.8, 0.3],
            [1.0, 0.1, 0.9, 0.9, 0.0],
            [0.4, 0.9, 1.1, 0.7, 1.2],
        ]
    )
    moved = layout.copy()
    moved[:, :2] += offset
    moved[:, :4] *= scale
    for mask in range(1, 8):
        inside = np.array([mask & 1, mask & 2, mask & 4], dtype="?")
        expected = zone(layout, inside)
        actual = zone(moved, inside)
        assert expected is not None and actual is not None
        assert actual.area == pytest.approx(expected.area * scale**2, rel=1e-6)
        center_x, center_y = actual.center
        for row, flag in zip(moved, inside, strict=True):
            assert Ellipse(row).contains(center_x, center_y) == flag


_OUTLIER = np.array(
    [
        [0.0, 0.0, 1.0, 0.8, 0.3],
        [1.0, 0.1, 0.9, 0.9, 0.0],
        [300.0, 200.0, 0.5, 0.5, 0.0],
    ]
)
_TINY_PAIR = _circles((0.0, 0.0, 10.0), (3.0, 0.0, 1e-3), (3.001, 0.0, 1e-3))
_TINY_ON_EDGE = _circles((0.0, 0.0, 30.0), (30.0, 0.0, 1e-3))


@pytest.mark.parametrize(
    ("layout", "inside", "area"),
    [
        (_OUTLIER, [True, False, False], 1.61625),
        (_OUTLIER, [False, True, False], 1.64767),
        (_OUTLIER, [True, True, False], 0.89702),
        (_TINY_PAIR, [True, True, False], 1.91322e-6),
        (_TINY_PAIR, [True, True, True], 1.22837e-6),
        (_TINY_ON_EDGE, [False, True], 1.57081e-6),
        (_TINY_ON_EDGE, [True, True], 1.57079e-6),
    ],
)
def test_zones_next_to_far_or_huge_sets(
    layout: NDArray[np.float64], inside: list[bool], area: float
) -> None:
    """A zone is unaffected by how far away or how big the other sets are."""
    found = zone(layout, np.array(inside))
    assert found is not None
    assert found.area == pytest.approx(area, rel=1e-4)
    for row, flag in zip(layout, inside, strict=True):
        assert Ellipse(row).contains(*found.center) == flag


@pytest.mark.parametrize("offset", [1e7, 1e9])
def test_zone_area_far_from_the_origin(offset: float) -> None:
    """The area stays accurate when the layout sits far from the origin."""
    layout = _OUTLIER[:2].copy()
    layout[:, :2] += offset
    for inside, area in (([True, False], 1.61625), ([True, True], 0.89702)):
        found = zone(layout, np.array(inside))
        assert found is not None
        assert found.area == pytest.approx(area, rel=1e-4)


def test_label_point_of_a_small_zone_is_central() -> None:
    """The label point has the greatest clearance even beside a far larger set."""
    layout = _circles((0.0, 0.0, 1e4), (1e4, 0.0, 1.0))
    outside = zone(layout, np.array([False, True]))
    assert outside is not None
    assert np.allclose(outside.center, (1e4 + 0.5, 0.0), rtol=0.0, atol=1e-2)


def test_nearly_equal_sets_leave_no_sliver() -> None:
    """Sets a hair apart count as equal, whatever the layout's scale."""
    layout = _circles(
        (2.14646401, -5.49649284, 56.41877477),
        (2.14623801, -5.49675169, 56.41885315),
        (-27.45767504, -39.42271737, 39.89407533),
    )
    both = zone(layout, np.array([True, True, False]))
    assert both is not None
    assert both.area == pytest.approx(7e3, rel=1e-4)
    assert zone(layout, np.array([True, False, False])) is None
    assert zone(layout, np.array([False, True, False])) is None


@pytest.mark.parametrize("turn", [0.0, 0.5, 1.0, 2.0])
def test_zones_of_touching_sets(turn: float) -> None:
    """Sets that touch at a single point leave the other zones intact."""
    cos, sin = math.cos(turn), math.sin(turn)
    row = _circles((-cos, -sin, 1.0), (0.0, 0.0, 1.0), (cos, sin, 1.0))
    lens = 2.0 * math.pi / 3.0 - math.sqrt(3.0) / 2.0
    left = zone(row, np.array([True, True, False]))
    middle = zone(row, np.array([False, True, False]))
    assert left is not None and middle is not None
    assert left.area == pytest.approx(lens, rel=1e-6)
    assert middle.area == pytest.approx(math.pi - 2.0 * lens, rel=1e-6)
    assert zone(row, np.array([True, True, True])) is None
