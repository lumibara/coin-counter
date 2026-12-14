"""
Tests for EllipseDetector.
"""

import cv2
import numpy as np
import pytest

from common.structures import Ellipse
from src.ellipse_detection import EllipseDetector


def ellipse_points(center, semi_major, semi_minor, delta=2):
    """
    Points around an axis-aligned ellipse.
    """
    cx, cy = center
    points = cv2.ellipse2Poly(
        (int(cx), int(cy)),
        (int(semi_major), int(semi_minor)),
        0,
        0,
        360,
        delta,
    )
    return points.astype(np.float32) # type: ignore


def rotated_arc(center, semi_major, semi_minor, angle, start, end, shift, delta=2):
    """
    An arc of a rotated ellipse, then moved by shift. Angles are in degrees.
    """
    cx, cy = center
    poly = cv2.ellipse2Poly(
        (int(cx), int(cy)),
        (int(semi_major), int(semi_minor)),
        angle,
        start,
        end,
        delta,
    )
    points = np.asarray(poly, np.float32)
    points[:, 0] += shift[0]
    points[:, 1] += shift[1]
    return points


def up_to_early_stop(detector, edges):
    """
    The detect steps up to the early-stop check.
    """
    pairs, free = detector._fit_initial_ellipses(edges)
    pairs = detector._merge_contours_by_ellipse_overlap(pairs)
    pairs = detector._merge_small_ellipses_by_area_and_distance(pairs)
    pairs = detector._merge_contours_by_ellipse_overlap(pairs)
    pairs, free = detector._absorb_free_edges_via_annulus(pairs, free)
    coverage = detector._compute_annulus_coverage_ratio(pairs, edges)
    return pairs, free, coverage


def test_fit_recovers_a_circle_and_an_ellipse():
    """
    A circle and an ellipse are recovered. A flat ellipse and a short contour are not.
    """
    detector = EllipseDetector()
    circle = detector._fit_ellipses_on_contours([ellipse_points((100, 120), 80, 80)])
    ellipse = detector._fit_ellipses_on_contours([ellipse_points((50, 60), 100, 50)])

    assert np.allclose(circle[0][0][:2], (100, 120), atol=2)
    assert np.allclose(sorted(circle[0][0][2:4]), (80, 80), atol=2)
    assert np.allclose(ellipse[0][0][:2], (50, 60), atol=2)
    assert np.allclose(sorted(ellipse[0][0][2:4]), (50, 100), atol=2)
    assert detector._fit_ellipses_on_contours([ellipse_points((0, 0), 200, 10)]) == []
    assert detector._fit_ellipses_on_contours([ellipse_points((0, 0), 80, 80)[:4]]) == []


def test_overlap_ratio_for_same_far_and_nested():
    """
    Identical ellipses overlap fully, distant ones do not, and a nested one does.
    """
    detector = EllipseDetector()
    same = Ellipse(0, 0, 50, 40, 0.0)

    assert detector._ellipse_overlap_ratio(same, same) > 0.95
    assert detector._ellipse_overlap_ratio(Ellipse(0, 0, 30, 20, 0.0), Ellipse(400, 0, 30, 20, 0.0)) < 0.05
    assert detector._ellipse_overlap_ratio(Ellipse(0, 0, 20, 15, 0.0), Ellipse(0, 0, 80, 60, 0.0)) > 0.95


def test_points_on_the_ellipse_are_close():
    """
    Points on the fitted ellipse are close to it. Shifted points are not.
    """
    detector = EllipseDetector()
    points = ellipse_points((0, 0), 80, 50)
    params = detector._fit_ellipses_on_contours([points])[0][0]
    shifted = points + np.array([40, 0], np.float32)

    assert np.median(detector._pointwise_distance_to_ellipse(params, points)) < 2
    assert detector._compute_ellipse_contour_iou(params, points) > 0.9
    assert np.median(detector._pointwise_distance_to_ellipse(params, shifted)) > 10
    assert detector._compute_ellipse_contour_iou(params, shifted) < 0.3


def test_initial_fit_keeps_the_longest_contours():
    """
    The two longest of four contours are fitted. The shorter two stay free.
    """
    detector = EllipseDetector()
    contours = [
        ellipse_points((0, 0), 80, 80, delta=1),
        ellipse_points((300, 0), 60, 60, delta=2),
        ellipse_points((0, 300), 30, 30, delta=6),
        ellipse_points((300, 300), 20, 20, delta=8),
    ]

    pairs, free = detector._fit_initial_ellipses(contours)

    assert len(pairs) == 2
    assert sorted(len(contour) for contour in free) == sorted(len(contour) for contour in contours)[:2]


def test_early_stop_absorbs_a_rotated_arc():
    """
    A rotated ellipse split in two, the short arc shifted by 6 pixels, stops early.
    """
    detector = EllipseDetector()
    edges = [
        rotated_arc((220, 180), 110, 70, 40, 0, 250, (0, 0)),
        rotated_arc((220, 180), 110, 70, 40, 260, 350, (6, 0)),
    ]

    pairs, free, coverage = up_to_early_stop(detector, edges)
    found = detector.detect(edges)

    assert coverage > detector._final_coverage_thr
    assert free == []
    assert len(pairs) == 1
    assert len(found) == 1
    assert np.allclose(found[0][:2], (220, 180), atol=8)
    got = np.degrees(found[0][4]) % 180
    assert min(abs(got - 40), 180 - abs(got - 40)) < 8


def test_assignment_runs_when_early_stop_fails():
    """
    Arcs of a second rotated ellipse, shifted by 12 and 17 pixels, are missed by the early stop.
    """
    detector = EllipseDetector()
    edges = [
        rotated_arc((120, 160), 90, 55, 25, 0, 360, (0, 0), delta=3),
        rotated_arc((340, 200), 80, 50, -40, 10, 170, (12, -6)),
        rotated_arc((340, 200), 80, 50, -40, 190, 340, (-10, 14)),
    ]

    pairs, free, coverage = up_to_early_stop(detector, edges)
    found = detector.detect(edges)
    centers = sorted((params[0], params[1]) for params in found)

    assert coverage < detector._final_coverage_thr
    assert free
    assert len(pairs) == 1
    assert len(found) == 2
    assert np.allclose(centers[0], (120, 160), atol=8)
    assert np.allclose(centers[1], (340, 200), atol=8)


def test_filter_drops_a_tiny_ellipse_and_keeps_a_single_one():
    """
    An ellipse far below the average area is removed. One ellipse is kept.
    """
    detector = EllipseDetector()
    large = (Ellipse(0, 0, 100, 100, 0.0), np.zeros((5, 2)))
    tiny = (Ellipse(0, 0, 5, 5, 0.0), np.zeros((5, 2)))

    kept = detector._filter_tiny_ellipses([large, tiny])

    assert len(detector._filter_tiny_ellipses([large])) == 1
    assert len(kept) == 1
    assert kept[0][0].a == 100
    assert detector._filter_tiny_ellipses([]) == []


def test_detect_finds_two_separate_circles():
    """
    Two separate circles come back as two ellipses near those centers.
    """
    found = EllipseDetector().detect(
        [
            ellipse_points((80, 80), 40, 40),
            ellipse_points((240, 80), 40, 40),
        ]
    )
    centers = sorted((params[0], params[1]) for params in found)

    assert len(found) == 2
    assert np.allclose(centers[0], (80, 80), atol=3)
    assert np.allclose(centers[1], (240, 80), atol=3)


def test_detect_rejects_missing_edges():
    """
    detect refuses a missing edge list.
    """
    with pytest.raises(ValueError):
        EllipseDetector().detect(None)
