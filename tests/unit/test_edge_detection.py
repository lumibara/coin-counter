"""
Tests for EdgeDetector.
"""

import cv2
import numpy as np
import pytest

from src.edge_detection import EdgeDetector


def ellipse_points(semi_major, semi_minor, delta=1):
    """
    Points around an axis-aligned ellipse centered at the origin.
    """
    points = cv2.ellipse2Poly((0, 0), (semi_major, semi_minor), 0, 0, 360, delta)
    return points.astype(np.float32)


def circle_points(radius, delta=1):
    """
    Points around a circle centered at the origin.
    """
    return ellipse_points(radius, radius, delta)


def line_points(n=200):
    """
    Points on a horizontal line.
    """
    return np.stack([np.arange(n), np.zeros(n)], axis=1).astype(np.float32)


def zigzag_points(n=80):
    """
    Points that step up and down.
    """
    ys = np.where(np.arange(n) % 2 == 0, 5, 0)
    return np.stack([np.arange(n), ys], axis=1).astype(np.float32)


def filled_circle(radius=100):
    """
    White image with one black disk.
    """
    image = np.full((400, 400, 3), 255, np.uint8)
    cv2.circle(image, (200, 200), radius, (0, 0, 0), thickness=-1)
    return image


def stacked_disks(radius=55):
    """
    Two columns of four disks on a light background. Neighbors touch.
    """
    image = np.full((560, 360, 3), 242, np.uint8)
    coins = []
    for x, color in ((100, (70, 80, 140)), (250, (80, 140, 170))):
        for i in range(4):
            y = 70 + i * (2 * radius)
            cv2.circle(image, (x, y), radius, color, thickness=-1)
            coins.append(((x, y), radius))
    return image, coins


def rim_coverage(edges, center, radius, band=8, bins=36):
    """
    Fraction of the circle that has a detected point nearby.
    """
    if not edges:
        return 0.0

    points = np.vstack([edge.reshape(-1, 2) for edge in edges])
    distance = np.linalg.norm(points - np.array(center, np.float32), axis=1)
    near = points[np.abs(distance - radius) < band]
    if len(near) == 0:
        return 0.0

    angles = np.arctan2(near[:, 1] - center[1], near[:, 0] - center[0])
    hist, _ = np.histogram(angles, bins=bins, range=(-np.pi, np.pi))
    return float(np.count_nonzero(hist)) / bins


def test_straight_edge_is_coherent():
    """
    A straight edge has coherence near 1. A zigzag is much lower.
    """
    detector = EdgeDetector()

    straight = detector._compute_curvature_coherence(line_points())
    zigzag = detector._compute_curvature_coherence(zigzag_points())

    assert straight > 0.99
    assert zigzag < 0.5


def test_line_is_flatter_than_a_circle():
    """
    A line has a PCA ratio near 0. A circle does not.
    """
    detector = EdgeDetector()

    line_ratio = detector._compute_line_likeness_pca(line_points())
    circle_ratio = detector._compute_line_likeness_pca(circle_points(80))

    assert line_ratio < 0.001
    assert circle_ratio > 0.5


def test_circle_fit_recovers_area():
    """
    A circle of known radius is fitted with that area and ellipticity near 1.
    """
    radius = 80
    area, ellipticity = EdgeDetector._compute_fitted_ellipse_area_and_ellipticity(
        circle_points(radius)
    )

    expected = np.pi * radius * radius
    assert abs(area - expected) / expected < 0.05
    assert ellipticity < 1.05


def test_ellipse_fit_recovers_area():
    """
    An ellipse of known semi-axes is fitted with that area and ellipticity.
    """
    semi_major, semi_minor = 100, 50
    area, ellipticity = EdgeDetector._compute_fitted_ellipse_area_and_ellipticity(
        ellipse_points(semi_major, semi_minor)
    )

    expected = np.pi * semi_major * semi_minor
    assert abs(area - expected) / expected < 0.05
    assert abs(ellipticity - semi_major / semi_minor) < 0.05


def test_validate_edge_uses_each_gate():
    """
    A circle and a moderate ellipse pass. Length, coherence, line shape, area, and ellipticity each reject.
    """
    detector = EdgeDetector()

    assert detector._validate_edge(circle_points(80))
    assert detector._validate_edge(ellipse_points(100, 50))
    assert not detector._validate_edge(circle_points(80)[:40])
    assert not detector._validate_edge(zigzag_points(200))
    assert not detector._validate_edge(line_points())
    assert not detector._validate_edge(circle_points(40))
    assert not detector._validate_edge(ellipse_points(120, 30))


def test_canny_thresholds_are_ordered():
    """
    The lower Canny threshold is half the upper one. A flat image yields zeros.
    """
    detector = EdgeDetector()
    gray = cv2.cvtColor(filled_circle(), cv2.COLOR_BGR2GRAY)

    lower, upper = detector._compute_canny_thresholds(gray)
    flat_lower, flat_upper = detector._compute_canny_thresholds(
        np.full((64, 64), 128, np.uint8)
    )

    assert upper > 0
    assert lower == upper // 2
    assert flat_lower == 0
    assert flat_upper == 0


def circle_with_noisy_sector(radius=80, half_width=0.4, offset=12.0):
    """
    A circle with one sector pushed on and off the rim.
    """
    points = circle_points(radius)
    angles = np.arctan2(points[:, 1], points[:, 0])
    sector = np.abs(angles) < half_width
    shift = np.where(np.arange(len(points)) % 2 == 0, offset, -offset)
    points[sector, 0] += shift[sector]
    return points


def test_extract_edges_keeps_long_rims_only():
    """
    A large disk is returned as long contours on the rim. A tiny disk is dropped.
    """
    detector = EdgeDetector()
    radius = 100
    center = (200, 200)

    edges = detector._extract_edges(filled_circle(radius))
    gray = cv2.cvtColor(filled_circle(radius), cv2.COLOR_BGR2GRAY)
    gray_edges = detector._extract_edges(gray)

    assert edges
    assert all(len(edge) >= detector._min_edge_points for edge in edges)
    assert rim_coverage(edges, center, radius) > 0.9
    assert rim_coverage(gray_edges, center, radius) > 0.9

    tiny = np.full((80, 80, 3), 255, np.uint8)
    cv2.circle(tiny, (40, 40), 12, (0, 0, 0), thickness=-1)
    assert detector._extract_edges(tiny) == []


def test_validate_and_prune_runs_validation_then_pruning():
    """
    A line is dropped. An accepted circle comes back as the pruning step left it.
    """
    detector = EdgeDetector()
    circle = circle_points(80)
    pruned = detector._prune_outlier_segments(circle)

    kept = detector._validate_and_prune_edges([circle, line_points()])

    assert len(kept) == len(pruned)
    assert all(np.array_equal(left, right) for left, right in zip(kept, pruned))


def test_prune_keeps_a_smooth_circle():
    """
    Pruning a smooth circle keeps most of the rim, in long fragments.
    """
    detector = EdgeDetector()
    circle = circle_points(80)

    fragments = detector._prune_outlier_segments(circle)
    kept_points = sum(len(fragment) for fragment in fragments)

    assert kept_points > 0.5 * len(circle)
    assert all(len(fragment) >= detector._min_fragment_len for fragment in fragments)
    assert rim_coverage(fragments, (0, 0), 80, band=4) > 0.75


def test_prune_removes_a_noisy_sector():
    """
    The damaged sector is cut out. The rest of the circle remains.
    """
    detector = EdgeDetector()
    points = circle_with_noisy_sector()
    fragments = detector._prune_outlier_segments(points)

    assert fragments
    output = np.vstack(fragments)
    angles = np.arctan2(output[:, 1], output[:, 0])
    damaged = np.abs(angles) < 0.4

    assert damaged.mean() < 0.02
    assert rim_coverage(fragments, (0, 0), 80) > 0.6


def test_prune_returns_the_original_when_every_point_is_out():
    """
    A straight line makes every window an outlier, so pruning returns that line.
    """
    line = line_points()
    fragments = EdgeDetector()._prune_outlier_segments(line)

    assert len(fragments) == 1
    assert np.array_equal(fragments[0], line)


def test_detect_finds_the_drawn_circle():
    """
    The drawn disk is outlined most of the way around.
    """
    radius = 100
    edges = EdgeDetector().detect(filled_circle(radius))

    assert rim_coverage(edges, (200, 200), radius) > 0.9


def test_detect_covers_each_disk_in_a_group():
    """
    Each disk in two touching columns keeps most of its rim.
    """
    image, coins = stacked_disks()
    edges = EdgeDetector().detect(image)

    for center, radius in coins:
        assert rim_coverage(edges, center, radius) > 0.75


def test_detect_finds_nothing_on_a_blank_image():
    """
    A constant image has no edges.
    """
    image = np.full((80, 80, 3), 128, np.uint8)

    assert EdgeDetector().detect(image) == []


def test_detect_rejects_missing_image():
    """
    detect refuses a missing image.
    """
    with pytest.raises(ValueError):
        EdgeDetector().detect(None)
