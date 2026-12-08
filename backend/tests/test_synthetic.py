import numpy as np

from src.config import load_experiments_config
from src.data.synthetic import darken, darken_level


def test_darken_keeps_shape_dtype_and_is_reproducible(color_image):
    first = darken(color_image, 2.0, 0.45, 4, seed=7)
    second = darken(color_image, 2.0, 0.45, 4, seed=7)
    assert first.shape == color_image.shape and first.dtype == np.uint8
    assert np.array_equal(first, second)
    assert not np.array_equal(first, darken(color_image, 2.0, 0.45, 4, seed=8))


def test_brightness_decreases_monotonically_from_l1_to_l4(sample_road_image):
    config = load_experiments_config()
    levels = ["L0", *config["synthetic"]["levels"]]
    brightness = [darken_level(sample_road_image, "sample.jpg", level, config).mean() for level in levels]
    assert all(earlier > later for earlier, later in zip(brightness, brightness[1:], strict=False))


def test_reference_level_is_unchanged(color_image):
    config = load_experiments_config()
    assert np.array_equal(darken_level(color_image, "x.jpg", "L0", config), color_image)
