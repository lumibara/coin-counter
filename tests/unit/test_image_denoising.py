"""
Tests for ImageDenoiser.
"""

import cv2
import numpy as np
import pytest

from src.image_denoising import ImageDenoiser


@pytest.fixture(autouse=True)
def rng_seed():
    """
    Fixed OpenCV RNG seed for every test.
    """
    cv2.setRNGSeed(42)


def step_with_noise(sigma=15.0):
    """
    Dark left half, bright right half, plus Gaussian noise.
    """
    image = np.zeros((80, 120, 3), np.uint8)
    cv2.rectangle(image, (60, 0), (119, 79), (180, 180, 180), thickness=-1)

    noise = np.empty(image.shape, np.float32)
    cv2.randn(noise, 0, sigma)
    noisy = cv2.add(image.astype(np.float32), noise)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def gaussian_image(sigma=15.0):
    """
    Mid-gray image plus Gaussian noise of the given sigma.

    The same noise is copied to every channel, so the grayscale sigma stays that sigma.
    """
    gray = np.empty((160, 160), np.uint8)
    cv2.randn(gray, 128, sigma)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def detail(image):
    """
    Variance of the Laplacian. Higher means more fine detail left.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    _, std = cv2.meanStdDev(lap)
    return float(std[0][0] ** 2)


def spread(image):
    """
    Mean of the channel standard deviations.
    """
    _, std = cv2.meanStdDev(image)
    return float(std.mean())


def test_flat_image_has_little_noise():
    """
    A constant image has almost no Gaussian noise and no spikes.
    """
    image = np.full((64, 64, 3), 128, np.uint8)

    denoiser = ImageDenoiser(image)

    assert denoiser._sigma < 1.0
    assert denoiser._density < 0.01


def test_gaussian_sigma_is_recovered():
    """
    Gaussian noise of a known sigma is estimated close to that sigma.
    """
    sigma = 10.0
    image = gaussian_image(sigma)

    estimated = ImageDenoiser(image)._sigma

    assert abs(estimated - sigma) < 1.0


def test_spikes_raise_density():
    """
    Rare white pixels raise the spike density above a flat image.
    """
    flat = np.full((80, 80, 3), 128, np.uint8)
    gate = np.empty((80, 80), np.uint8)
    cv2.randu(gate, 0, 256)
    # High values only, so the rest of the image stays flat.
    _, mask = cv2.threshold(gate, 248, 255, cv2.THRESH_BINARY)

    salty = flat.copy()
    cv2.copyTo(np.full_like(flat, 255), mask, salty)

    assert ImageDenoiser(salty)._density > ImageDenoiser(flat)._density


def test_gray_and_bgr_sigma_agree():
    """
    The same picture as gray or BGR yields the same sigma.
    """
    gray = np.empty((64, 64), np.uint8)
    cv2.randu(gray, 0, 256)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    sigma_gray = ImageDenoiser(gray)._sigma
    sigma_bgr = ImageDenoiser(bgr)._sigma

    assert abs(sigma_gray - sigma_bgr) < 1e-6


def test_input_array_is_copied():
    """
    Changing the caller's array after construction leaves the stored image alone.
    """
    image = np.full((32, 32, 3), 10, np.uint8)
    denoiser = ImageDenoiser(image)

    image[:] = 200

    assert int(cv2.mean(denoiser._img)[0]) == 10


def test_for_edges_keeps_shape_and_the_step():
    """
    The strong recipe keeps the shape, leaves the step, and quiets the flat side.
    """
    image = step_with_noise()
    denoiser = ImageDenoiser(image)

    out = denoiser.for_edges()

    assert out.shape == image.shape
    assert out.dtype == image.dtype
    assert cv2.mean(out[:, 70:])[0] > cv2.mean(out[:, :50])[0] + 40
    # Flat side, away from the step.
    assert spread(out[:, :40]) < spread(image[:, :40])


def test_for_classifier_keeps_more_detail_than_for_edges():
    """
    The light recipe quiets the flat side and keeps more detail than the strong one.
    """
    image = step_with_noise()
    denoiser = ImageDenoiser(image)

    light = denoiser.for_classifier(image)
    strong = denoiser.for_edges()

    assert light.shape == image.shape
    assert spread(light[:, :40]) < spread(image[:, :40])
    assert detail(light) > detail(strong)


def test_clean_crops_preserves_count_and_shape():
    """
    Each crop comes back once, with its own shape. An empty list stays empty.
    """
    image = step_with_noise()
    denoiser = ImageDenoiser(image)
    crops = [image[:20, :20].copy(), image[:30, :40].copy()]

    cleaned = denoiser.clean_crops(crops)

    assert len(cleaned) == len(crops)
    assert cleaned[0].shape == crops[0].shape
    assert cleaned[1].shape == crops[1].shape
    assert denoiser.clean_crops([]) == []
