"""
Tests for CoinClassifier.
"""

import cv2
import numpy as np
import pytest

from common.coins import BIMETALLIC, DENOMINATIONS
from common.paths import get_reference_path
from common.structures import COCOBox, Ellipse
from src.coin_classification import (
    CoinClassifier,
    crop_bounds,
    crop_origin,
    ellipse_box,
    extract_crops,
    to_crop,
)

_EUROS = [name for name in DENOMINATIONS if name in BIMETALLIC]


def record(image, ellipse):
    """
    Coin of one ellipse, cut by extract_crops as in the pipeline.
    """
    return extract_crops(image, [ellipse])[0]


def descriptors_of(coin):
    """
    The descriptors of a classified coin.
    """
    assert coin.descriptors is not None
    return coin.descriptors


def reference_coin(name, scale=0.86):
    """
    One image from data/references and the ellipse of its metal.

    The bright region fitted against the dark background is larger than the
    coin the templates were built from, so the axes are scaled in.
    """
    path = get_reference_path(name)
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Cannot read {path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
    contour = max(
        cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
        key=cv2.contourArea,
    )
    (xc, yc), (width, height), angle = cv2.fitEllipse(contour)
    ellipse = Ellipse(
        float(xc),
        float(yc),
        scale * width / 2.0,
        scale * height / 2.0,
        float(np.deg2rad(angle)),
    )
    return image, ellipse


def painted_coin(inner_hsv, outer_hsv):
    """
    A square coin whose inner disk and rim are flat colours.

    The radii sit inside those two regions after the 0.95 warp.
    """
    hsv = np.zeros((100, 100, 3), np.uint8)
    yy, xx = np.indices((100, 100))
    radius = np.sqrt((yy - 50.0) ** 2 + (xx - 50.0) ** 2)
    hsv[radius <= 33] = inner_hsv
    hsv[(radius >= 40) & (radius <= 48)] = outer_hsv
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    axis = 50.0 / 0.95
    return bgr, Ellipse(50.0, 50.0, axis, axis, 0.0)


def test_rotated_crop_keeps_a_copy_and_the_shifted_ellipse():
    """
    A 40 degree ellipse is cropped to its rotated bounds. The crop is a copy, and the local center is shifted.
    """
    image = np.full((220, 240, 3), 180, np.uint8)
    theta = np.deg2rad(40.0)
    ellipse = Ellipse(120.0, 110.0, 80.0, 30.0, theta)
    coins = extract_crops(image, [ellipse])

    coins[0].crop[0, 0] = 0
    assert image[0, 0, 0] == 180

    assert coins[0].ellipse == ellipse
    xc, yc, a, b, angle = to_crop(coins[0].ellipse)
    assert angle == pytest.approx(theta)
    assert a == pytest.approx(80.0)
    assert b == pytest.approx(30.0)
    assert xc < 80 and yc < 60
    height, width = coins[0].crop.shape[:2]
    assert 2 * 30 < width < 2 * 80
    assert 2 * 30 < height < 2 * 80


def test_clipped_crop_drops_an_ellipse_outside_the_image():
    """
    A border ellipse is clipped to 50 by 50. An ellipse outside the image is skipped, and an empty list stays empty.
    The kept record still names its own ellipse.
    """
    image = np.full((100, 120, 3), 90, np.uint8)
    clipped = Ellipse(10.0, 60.0, 40.0, 25.0, 0.0)
    outside = Ellipse(-80.0, 60.0, 10.0, 10.0, 0.0)
    coins = extract_crops(image, [outside, clipped])

    assert len(coins) == 1
    assert coins[0].ellipse == clipped
    assert coins[0].crop.shape[:2] == (50, 50)
    assert to_crop(clipped) == pytest.approx((10.0, 25.0, 40.0, 25.0, 0.0))
    assert extract_crops(image, []) == []


def test_overlap_zeros_the_other_ellipse():
    """
    Pixels inside another ellipse are cleared. The rest of the crop stays.
    """
    image = np.full((200, 250, 3), 255, np.uint8)
    left = Ellipse(100.0, 100.0, 40.0, 40.0, 0.0)
    right = Ellipse(150.0, 100.0, 40.0, 40.0, 0.0)
    crop = extract_crops(image, [left, right])[0].crop

    assert crop[40, 10].tolist() == [255, 255, 255]
    assert crop[40, 75].tolist() == [0, 0, 0]


def test_copied_ellipse_is_masked_too():
    """
    A second ellipse with the same numbers clears the face. The corner of the crop stays.
    """
    image = np.full((160, 160, 3), 255, np.uint8)
    ellipse = Ellipse(80.0, 80.0, 30.0, 30.0, 0.0)
    copy = Ellipse(*ellipse)
    assert ellipse is not copy
    alone = extract_crops(image, [ellipse])[0].crop
    both = extract_crops(image, [ellipse, copy])[0].crop

    assert alone[30, 30].tolist() == [255, 255, 255]
    assert both[30, 30].tolist() == [0, 0, 0]
    assert both[0, 0].tolist() == [255, 255, 255]


def test_warp_centers_a_rotated_ellipse():
    """
    The ellipse center lands on the canvas center. The scaled major axis lands on the rim.
    """
    coin = CoinClassifier()
    theta = np.deg2rad(40.0)
    a, b = 70.0, 45.0
    center = (90.0, 80.0)
    crop = np.zeros((180, 200, 3), np.uint8)
    cv2.circle(crop, (int(center[0]), int(center[1])), 3, (0, 255, 0), -1)
    tip = (
        int(round(center[0] + 0.95 * a * np.cos(theta))),
        int(round(center[1] + 0.95 * a * np.sin(theta))),
    )
    cv2.circle(crop, tip, 3, (0, 0, 255), -1)
    warped = coin._warp(crop, Ellipse(*center, a, b, theta))

    green = np.where(warped[:, :, 1] > 200)
    red = np.where(warped[:, :, 2] > 200)
    assert warped.shape == (100, 100, 3)
    assert warped[0, 0].tolist() == [0, 0, 0]
    assert np.mean(green[1]) == pytest.approx(50.0, abs=1.0)
    assert np.mean(green[0]) == pytest.approx(50.0, abs=1.0)
    assert np.mean(red[1]) == pytest.approx(99.0, abs=2.0)
    assert np.mean(red[0]) == pytest.approx(50.0, abs=1.0)


def test_tiny_axis_returns_the_canonical_square():
    """
    An axis below one pixel still warps to the canonical square.
    """
    crop = np.full((80, 80, 3), 30, np.uint8)
    warped = CoinClassifier()._warp(crop, Ellipse(40.0, 40.0, 0.1, 20.0, 0.4))

    assert warped.shape == (100, 100, 3)
    assert warped.dtype == np.uint8
    assert warped[0, 0].tolist() == [0, 0, 0]


def test_rotate_moves_an_off_center_mark():
    """
    A mark on the right stays put at 0 degrees and moves up at 90 degrees.
    """
    coin = CoinClassifier()
    image = np.zeros((100, 100), np.float32)
    cv2.circle(image, (70, 50), 2, 1, -1)
    stayed = coin._rotate(image, 0)
    turned = coin._rotate(image, 90)
    stayed_at = np.where(stayed > 0.5)
    turned_at = np.where(turned > 0.5)

    assert np.mean(stayed_at[1]) == pytest.approx(70.0, abs=1.0)
    assert np.mean(stayed_at[0]) == pytest.approx(50.0, abs=1.0)
    assert np.mean(turned_at[1]) == pytest.approx(50.0, abs=1.0)
    assert np.mean(turned_at[0]) == pytest.approx(30.0, abs=1.0)


def test_magnitude_map_is_centered_on_one_half():
    """
    A flat image maps to 0.5. The interior median of a varied map is 0.5.
    """
    coin = CoinClassifier()
    flat = coin._magnitude_map(np.full((100, 100), 128, np.float32))
    pattern = np.zeros((100, 100), np.float32)
    cv2.line(pattern, (20, 20), (80, 70), 1, 2)
    cv2.circle(pattern, (35, 60), 8, 1, -1)
    mapped = coin._magnitude_map(pattern)
    yy, xx = np.indices(mapped.shape)
    radius = np.sqrt((yy - 50.0) ** 2 + (xx - 50.0) ** 2)
    interior = radius <= 0.9 * 50

    assert flat == pytest.approx(0.5)
    assert np.median(mapped[interior]) == pytest.approx(0.5)


def test_correlation_ignores_the_rim():
    """
    The 1euro template scores 1 against itself and against its inverse. A constant scores 0.
    The rim leaves the score unchanged. Wiping the interior drops it below 0.5.
    """
    coin = CoinClassifier()
    target = dict(coin._templates)["1euro"]
    wiped = target.copy()
    cv2.circle(wiped, (50, 50), 30, 0, -1)
    rim = target.copy()
    yy, xx = np.indices(target.shape)
    radius = np.sqrt((yy - 50.0) ** 2 + (xx - 50.0) ** 2)
    rim[radius > 47.5] = 0.123
    constant = np.full_like(target, 0.4)

    assert coin._correlate(target, target) == pytest.approx(1.0, abs=1e-6)
    assert coin._correlate(target, 1.0 - target) == pytest.approx(1.0, abs=1e-6)
    assert coin._correlate(constant, constant) == pytest.approx(0.0, abs=1e-6)
    assert coin._correlate(target, rim) == coin._correlate(target, target)
    assert coin._correlate(target, wiped) < 0.5


def test_each_template_matches_itself():
    """
    Every saved template scores 1 against itself, and below 0.5 against the others.
    """
    coin = CoinClassifier()

    for name, template in coin._templates:
        own = coin._correlate(template, template)
        others = [
            coin._correlate(template, other)
            for other_name, other in coin._templates
            if other_name != name
        ]
        assert own == pytest.approx(1.0, abs=1e-6)
        assert max(others) < 0.5


def test_region_histograms_keep_the_inner_disk_and_the_rim_apart():
    """
    Hue 0 in the inner disk and hue 20 on the rim fall in different bins. An empty mask has a zero histogram.
    """
    coin = CoinClassifier()
    image, _ = painted_coin((0, 200, 200), (20, 200, 200))
    hist_inner, hist_outer = coin._region_histograms(image)
    empty = coin._hsv_histograms(
        np.zeros((100, 100, 3), np.uint8), np.zeros((100, 100), bool)
    )

    assert hist_inner.shape == (3, 32)
    assert hist_inner[0].argmax() == 0
    assert hist_outer[0].argmax() == 3
    assert abs(hist_inner.sum(axis=1) - 1.0).max() < 1e-6
    assert empty.shape == (3, 32)
    assert empty.sum() == 0


def test_large_gap_keeps_the_euro_templates():
    """
    A hue or saturation peak gap of 24 keeps the saved 1euro and 2euro templates.
    """
    coin = CoinClassifier()
    hue_low, ellipse = painted_coin((0, 200, 200), (20, 200, 200))
    hue_high, _ = painted_coin((20, 200, 200), (0, 200, 200))
    saturation, _ = painted_coin((0, 4, 200), (0, 28, 200))

    low = coin.classify([record(hue_low, ellipse)])[0]
    high = coin.classify([record(hue_high, ellipse)])[0]
    sat = coin.classify([record(saturation, ellipse)])[0]

    assert descriptors_of(low).names == _EUROS
    assert descriptors_of(high).names == _EUROS
    assert descriptors_of(sat).names == _EUROS


def test_small_gap_keeps_the_ordinary_templates():
    """
    A hue peak gap of 16, and a uniform coin, keep the six saved ordinary templates.
    """
    coin = CoinClassifier()
    ordinary = [name for name in DENOMINATIONS if name not in _EUROS]
    close, ellipse = painted_coin((0, 200, 200), (14, 200, 200))
    uniform, _ = painted_coin((0, 200, 200), (0, 200, 200))

    close_names = descriptors_of(coin.classify([record(close, ellipse)])[0]).names
    uniform_names = descriptors_of(coin.classify([record(uniform, ellipse)])[0]).names

    assert close_names == ordinary
    assert uniform_names == ordinary


def test_refine_angle_interpolates_inside_the_grid():
    """
    An end peak stays on the grid. An interior peak moves to the parabola vertex.
    """
    coin = CoinClassifier()

    assert coin._refine_angle((0, 5, 10), [0.9, 0.2, 0.1]) == 0.0
    assert coin._refine_angle((0, 5, 10), [0.1, 0.2, 0.9]) == 10.0
    assert coin._refine_angle((10, 15, 20), [0.0, 1.0, 0.5]) == pytest.approx(
        15 + 5 / 6
    )


def test_a_rotated_template_matches_itself():
    """
    The 1euro template, turned by 37 degrees, is found within 1 degree, with a score of 1, ahead of the others.
    """
    coin = CoinClassifier()
    templates = dict(coin._templates)
    turned = coin._rotate(templates["1euro"], 37)
    per_angle = [
        coin._correlate(turned, coin._rotate(templates["1euro"], angle))
        for angle in coin._angles
    ]
    others = [
        coin._correlate(turned, coin._rotate(template, 37))
        for name, template in coin._templates
        if name != "1euro"
    ]

    assert coin._refine_angle(coin._angles, per_angle) == pytest.approx(37.0, abs=1.0)
    assert coin._correlate(
        turned, coin._rotate(templates["1euro"], 37)
    ) == pytest.approx(1.0, abs=1e-6)
    assert max(others) < 0.5


def test_equal_copies_of_a_template_keep_the_first_name():
    """
    Two copies of the 10cent template tie, so the earlier name wins. With no euro templates, that group returns no name.
    """
    coin = CoinClassifier()
    loaded = coin._templates
    ten = dict(loaded)["10cent"]
    coin._templates = [("10cent", ten), ("50cent", ten.copy())]
    warped = np.zeros((100, 100, 3), np.uint8)
    name, names, scores, *_ = coin._match(warped, only_euro=False)
    coin._templates = [
        (label, template) for label, template in loaded if label not in _EUROS
    ]
    empty = coin._match(warped, only_euro=True)

    assert name == "10cent"
    assert names == ["10cent", "50cent"]
    assert scores[0] == pytest.approx(scores[1])
    assert scores[0] == pytest.approx(
        coin._correlate(coin._magnitude_map(warped[:, :, 0]), ten), abs=1e-6
    )
    assert empty[0] is None
    assert empty[1] == []


def test_classify_fills_in_each_coin():
    """
    With only the 1cent template, the coin keeps its ellipse and gains its name and descriptors.
    """
    coin = CoinClassifier()
    coin._templates = coin._templates[:1]
    image, ellipse = painted_coin((0, 200, 200), (0, 200, 200))
    found = coin.classify([record(image, ellipse)])

    assert len(found) == 1
    result = found[0]
    assert result.ellipse == ellipse
    assert result.name == "1cent"
    descriptors = descriptors_of(result)
    assert descriptors.warped.shape == (100, 100, 3)
    assert descriptors.magnitude.shape == (100, 100)
    assert descriptors.hist_inner.shape == descriptors.hist_outer.shape == (3, 32)
    assert descriptors.region_fracs == (0.7, 0.85, 0.95)
    assert descriptors.names == ["1cent"]
    assert len(descriptors.scores) == len(descriptors.angle_scores) == len(descriptors.best_angles) == 1
    assert descriptors.aligned_refs[0].shape == (100, 100)


def test_reference_coins_keep_their_name():
    """
    Each image in data/references keeps its file name, its template group, and the measured angle.
    """
    coin = CoinClassifier()
    angles = {
        "1cent": 90.0,
        "2cent": 0.0,
        "5cent": 0.0,
        "10cent": 0.0,
        "20cent": 0.0,
        "50cent": 7.0,
        "1euro": 0.0,
        "2euro": 0.0,
    }

    for name, expected_angle in angles.items():
        image, ellipse = reference_coin(name)
        result = coin.classify([record(image, ellipse)])[0]
        descriptors = descriptors_of(result)
        scores = dict(zip(descriptors.names, descriptors.scores))
        own = scores[name]
        others = max(score for label, score in scores.items() if label != name)
        got = descriptors.best_angles[descriptors.names.index(name)]

        assert result.name == name
        assert own - others > 0.08
        assert abs(got - expected_angle) < 2.0
        if name in _EUROS:
            assert descriptors.names == _EUROS
        else:
            assert descriptors.names == [
                label for label in DENOMINATIONS if label not in _EUROS
            ]


def test_refined_angle_is_scored_again():
    """
    A 2cent image turned by 12 degrees gets the same name as the original.
    Its 2cent score, taken at the refined angle, is higher than every 5 degree sample.
    """
    coin = CoinClassifier()
    image, ellipse = reference_coin("2cent")
    original = coin._warp(image, ellipse)
    turned = coin._rotate(original, 12)

    original_name, *_ = coin._match(original, only_euro=False)
    turned_name, names, scores, angle_scores, best_angles, _, _ = coin._match(
        turned, only_euro=False
    )
    index = names.index("2cent")

    assert turned_name == original_name == "2cent"
    assert abs(best_angles[index] - 12.0) < 1.0
    assert scores[index] > max(angle_scores[index])


def test_angle_grid_stops_at_the_endpoint():
    """
    A 2cent image turned by 2 degrees the other way is reported at 0. The score at 355 degrees is higher than the score at 5.
    """
    coin = CoinClassifier()
    image, ellipse = reference_coin("2cent")
    turned = coin._rotate(coin._warp(image, ellipse), -2)
    name, names, _, angle_scores, best_angles, _, _ = coin._match(
        turned, only_euro=False
    )
    index = names.index("2cent")
    per_angle = angle_scores[index]

    assert name == "2cent"
    assert best_angles[index] == 0.0
    assert per_angle[-1] > per_angle[1]


def test_gradient_scale_ignores_the_outer_ring():
    """
    A checker outside 0.9 of the radius leaves the interior gradient map unchanged. The ring still changes the map outside it.
    """
    coin = CoinClassifier()
    base = np.full((100, 100), 128, np.float32)
    cv2.rectangle(base, (30, 40), (70, 60), 180, -1)
    ringed = base.copy()
    yy, xx = np.indices(base.shape)
    radius = np.sqrt((yy - 50.0) ** 2 + (xx - 50.0) ** 2)
    ring = radius >= 48
    ringed[ring] = np.where((xx[ring] + yy[ring]) % 2 == 0, 0, 255)
    plain = coin._magnitude_map(base)
    with_ring = coin._magnitude_map(ringed)

    assert np.max(np.abs(plain[radius <= 45] - with_ring[radius <= 45])) == 0
    assert np.max(np.abs(plain - with_ring)) > 0


def test_histogram_blur_mixes_a_checker():
    """
    A hue checker of 0 and 90 peaks in bin 8 after the blur. The raw pixels peak in another bin.
    """
    coin = CoinClassifier()
    hsv = np.zeros((100, 100, 3), np.uint8)
    yy, xx = np.indices((100, 100))
    radius = np.sqrt((yy - 50.0) ** 2 + (xx - 50.0) ** 2)
    inner = radius <= 35
    hsv[..., 0] = np.where((xx // 2 + yy // 2) % 2 == 0, 0, 90).astype(np.uint8)
    hsv[..., 1] = 200
    hsv[..., 2] = 200
    blurred = coin._hsv_histograms(hsv, inner)
    raw, _ = np.histogram(hsv[:, :, 0][inner], bins=32, range=(0, 180))

    assert int(blurred[0].argmax()) == 8
    assert int(raw.argmax()) != int(blurred[0].argmax())


def test_histogram_fill_keeps_the_annulus_colour():
    """
    The rim histogram peaks on hue 90. The inner disk is replaced by the rim colour before the blur.
    """
    coin = CoinClassifier()
    hsv = np.zeros((100, 100, 3), np.uint8)
    yy, xx = np.indices((100, 100))
    radius = np.sqrt((yy - 50.0) ** 2 + (xx - 50.0) ** 2)
    inner = radius <= 0.7 * 50
    outer = (radius >= 0.85 * 50) & (radius <= 0.95 * 50)
    hsv[..., 1] = 200
    hsv[..., 2] = 180
    hsv[inner, 0] = 0
    hsv[outer, 0] = 90
    rim = coin._hsv_histograms(hsv, outer)

    assert int(rim[0].argmax()) == 16


def test_smaller_canvas_resizes_the_templates():
    """
    A 50-pixel canvas resizes every saved template, and the warp follows that size.
    """
    coin = CoinClassifier(size=50)
    crop = np.full((40, 40, 3), 80, np.uint8)
    warped = coin._warp(crop, Ellipse(20.0, 20.0, 15.0, 15.0, 0.2))

    assert len(coin._templates) == len(DENOMINATIONS)
    assert all(template.shape == (50, 50) for _, template in coin._templates)
    assert warped.shape == (50, 50, 3)


def test_rotated_neighbour_zeros_its_own_pixels():
    """
    A vertical neighbour clears the centre of a horizontal coin and leaves the side.
    """
    image = np.full((200, 200, 3), 255, np.uint8)
    horizontal = Ellipse(100.0, 100.0, 50.0, 20.0, 0.0)
    vertical = Ellipse(100.0, 100.0, 50.0, 20.0, np.pi / 2)
    crop = extract_crops(image, [horizontal, vertical])[0].crop

    assert crop[20, 50].tolist() == [0, 0, 0]
    assert crop[20, 8].tolist() == [255, 255, 255]


def test_templates_follow_the_reference_order():
    """
    The saved soft templates load in the reference order.
    """
    names = [name for name, _ in CoinClassifier()._templates]
    assert names == DENOMINATIONS


@pytest.mark.parametrize(
    "theta, expected",
    [
        (0.0, [70.0, 90.0, 60.0, 20.0]),
        (np.pi / 2, [90.0, 70.0, 20.0, 60.0]),
    ],
    ids=["axes along x and y", "turned by 90 degrees"],
)
def test_ellipse_box_follows_the_axes(theta, expected):
    """
    An unturned ellipse spans 2a by 2b; turned by 90 degrees, 2b by 2a.
    """
    assert ellipse_box(Ellipse(100.0, 100.0, 30.0, 10.0, theta)) == pytest.approx(expected)


def test_ellipse_box_of_a_circle_ignores_the_angle():
    """
    A circle has the same box at any angle.
    """
    for theta in (0.0, 0.4, 1.2, 2.5):
        assert ellipse_box(Ellipse(50.0, 60.0, 20.0, 20.0, theta)) == pytest.approx(
            [30.0, 40.0, 40.0, 40.0]
        )


def test_ellipse_box_is_a_coco_box_around_the_center():
    """
    The box has named fields, and its center is the ellipse center.
    """
    box = ellipse_box(Ellipse(50.0, 60.0, 20.0, 10.0, 0.0))

    assert isinstance(box, COCOBox)
    assert (box.x, box.y, box.w, box.h) == pytest.approx((30.0, 50.0, 40.0, 20.0))
    assert box.center == pytest.approx((50.0, 60.0))


def test_crop_origin_needs_only_the_ellipse():
    """
    The origin is the box corner, clamped at 0. It matches the clipped bounds for any image size.
    """
    ellipse = Ellipse(10.0, 50.0, 20.0, 20.0, 0.0)
    assert crop_origin(ellipse) == (0, 30)
    for shape in [(100, 200, 3), (60, 25, 3)]:
        bounds = crop_bounds(ellipse, shape)
        assert bounds is not None
        assert bounds[:2] == crop_origin(ellipse)


def test_crop_bounds_clip_to_the_image():
    """
    A box past the image edge is clipped; a box fully outside gives None.
    """
    shape = (100, 200, 3)
    assert crop_bounds(Ellipse(10.0, 50.0, 20.0, 20.0, 0.0), shape) == (0, 30, 30, 70)
    assert crop_bounds(Ellipse(-100.0, 50.0, 20.0, 20.0, 0.0), shape) is None
