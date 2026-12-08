import cv2
import numpy as np
import pytest

from src.preprocess import (
    PREPROCESS_NAMES,
    adaptive_gamma_value,
    clahe,
    gamma,
    get_preprocessor,
    he,
    image_quality,
    luminance_histogram,
    raw,
    variant_tag,
)


@pytest.mark.parametrize("name", PREPROCESS_NAMES)
@pytest.mark.parametrize("fixture_name", ["color_image", "dark_image"])
def test_every_variant_keeps_shape_and_dtype(name, fixture_name, request):
    image = request.getfixturevalue(fixture_name)
    output = get_preprocessor(name)(image)
    assert output.shape == image.shape
    assert output.dtype == np.uint8


def test_raw_returns_identical_copy(color_image):
    output = raw(color_image)
    assert np.array_equal(output, color_image)
    assert output is not color_image


def test_clahe_only_changes_lab_lightness(dark_image):
    before = cv2.cvtColor(dark_image, cv2.COLOR_BGR2LAB).astype(int)
    after = cv2.cvtColor(clahe(dark_image, 3.0, 8), cv2.COLOR_BGR2LAB).astype(int)
    assert np.abs(after[..., 0] - before[..., 0]).mean() > 5
    assert np.abs(after[..., 1:] - before[..., 1:]).mean() < 3


def test_clahe_and_he_raise_contrast_of_dark_image(dark_image):
    base = image_quality(dark_image)["rms_contrast"]
    assert image_quality(clahe(dark_image, 2.0, 8))["rms_contrast"] > base
    assert image_quality(he(dark_image))["rms_contrast"] > base


def test_gamma_brightens_dark_image_and_keeps_bright_image(dark_image):
    assert dark_image.mean() < gamma(dark_image).mean()
    bright = np.full((32, 32, 3), 230, dtype=np.uint8)
    assert np.array_equal(gamma(bright), bright)


@pytest.mark.parametrize("mean_value", [0.0, 1.0, 40.0, 127.5, 200.0, 255.0])
def test_adaptive_gamma_is_clamped(mean_value):
    assert 0.3 <= adaptive_gamma_value(mean_value) <= 1.0


def test_clahe_overrides_change_tag():
    assert variant_tag("clahe", clahe_overrides={"clip_limit": 3.0, "tile": 16}) == "clahe_c3.0_t16"
    assert variant_tag("he") == "he"


def test_rejects_non_bgr_input():
    with pytest.raises(ValueError):
        clahe(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError):
        raw(np.zeros((10, 10, 3), dtype=np.float32))


def test_luminance_histogram_sums_to_one(color_image):
    histogram = luminance_histogram(color_image, 64)
    assert len(histogram) == 64
    assert sum(histogram) == pytest.approx(1.0, abs=1e-4)
