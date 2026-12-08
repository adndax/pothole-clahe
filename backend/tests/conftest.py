from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import PROJECT_ROOT, list_images

BASE_MODEL = PROJECT_ROOT / "models" / "yolo11n.pt"
DAY_TEST_IMAGES = PROJECT_ROOT / "data" / "interim" / "day" / "images" / "test"


@pytest.fixture(scope="session")
def base_model_path() -> Path:
    if not BASE_MODEL.exists():
        from ultralytics import YOLO

        BASE_MODEL.parent.mkdir(parents=True, exist_ok=True)
        YOLO(str(BASE_MODEL))
    return BASE_MODEL


@pytest.fixture(scope="session")
def base_model(base_model_path):
    from src.inference import load_model

    return load_model(base_model_path)


@pytest.fixture
def color_image() -> np.ndarray:
    generator = np.random.default_rng(0)
    gradient = np.tile(np.linspace(0, 255, 160, dtype=np.uint8), (120, 1))
    noise = generator.integers(0, 40, size=(120, 160, 3), dtype=np.uint8)
    return cv2.merge((gradient, np.flipud(gradient), gradient // 2)) // 2 + noise


@pytest.fixture
def dark_image(color_image) -> np.ndarray:
    return (color_image // 6).astype(np.uint8)


@pytest.fixture(scope="session")
def sample_road_image() -> np.ndarray:
    images = list_images(PROJECT_ROOT / "api" / "examples") or list_images(DAY_TEST_IMAGES)
    if not images:
        pytest.skip("belum ada citra contoh; jalankan python -m src.data.convert")
    return cv2.imread(str(images[0]), cv2.IMREAD_COLOR)
