import math
from collections.abc import Callable
from functools import partial

import cv2
import numpy as np

from src.config import load_experiments_config

Preprocessor = Callable[[np.ndarray], np.ndarray]
PREPROCESS_NAMES = ("raw", "clahe", "he", "gamma")


def ensure_bgr_uint8(image: np.ndarray) -> None:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected BGR uint8 image with shape (H, W, 3), got {image.dtype} {image.shape}")


def raw(image: np.ndarray) -> np.ndarray:
    ensure_bgr_uint8(image)
    return image.copy()


def _transform_lab_lightness(image: np.ndarray, transform: Preprocessor) -> np.ndarray:
    lightness, channel_a, channel_b = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))
    return cv2.cvtColor(cv2.merge((transform(lightness), channel_a, channel_b)), cv2.COLOR_LAB2BGR)


def clahe(image: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    ensure_bgr_uint8(image)
    equalizer = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile), int(tile)))
    return _transform_lab_lightness(image, equalizer.apply)


def he(image: np.ndarray) -> np.ndarray:
    ensure_bgr_uint8(image)
    return _transform_lab_lightness(image, cv2.equalizeHist)


def adaptive_gamma_value(mean_value: float, gamma_min: float = 0.3, gamma_max: float = 1.0) -> float:
    normalized_mean = min(max(mean_value / 255.0, 1.0 / 255.0), 254.0 / 255.0)
    return float(min(max(math.log(0.5) / math.log(normalized_mean), gamma_min), gamma_max))


def gamma(image: np.ndarray, gamma_min: float = 0.3, gamma_max: float = 1.0) -> np.ndarray:
    ensure_bgr_uint8(image)
    hue, saturation, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    exponent = adaptive_gamma_value(float(value.mean()), gamma_min, gamma_max)
    lookup = np.clip(((np.arange(256) / 255.0) ** exponent) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge((hue, saturation, cv2.LUT(value, lookup))), cv2.COLOR_HSV2BGR)


def clahe_params(config: dict, overrides: dict | None = None) -> dict:
    params = {key: config["preprocess"]["clahe"][key] for key in ("clip_limit", "tile")}
    params.update({key: value for key, value in (overrides or {}).items() if value is not None})
    return {"clip_limit": float(params["clip_limit"]), "tile": int(params["tile"])}


def get_preprocessor(name: str, config: dict | None = None, clahe_overrides: dict | None = None) -> Preprocessor:
    config = config or load_experiments_config()
    if name == "raw":
        return raw
    if name == "he":
        return he
    if name == "clahe":
        return partial(clahe, **clahe_params(config, clahe_overrides))
    if name == "gamma":
        return partial(
            gamma,
            gamma_min=float(config["preprocess"]["gamma"]["min"]),
            gamma_max=float(config["preprocess"]["gamma"]["max"]),
        )
    raise ValueError(f"unknown preprocess '{name}', expected one of {PREPROCESS_NAMES}")


def variant_tag(name: str, config: dict | None = None, clahe_overrides: dict | None = None) -> str:
    if name != "clahe":
        return name
    params = clahe_params(config or load_experiments_config(), clahe_overrides)
    return f"clahe_c{params['clip_limit']:.1f}_t{params['tile']}"


def luminance_histogram(image: np.ndarray, bins: int = 64) -> list[float]:
    counts, _ = np.histogram(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), bins=bins, range=(0, 256))
    return (counts / max(counts.sum(), 1)).round(6).tolist()


def image_quality(image: np.ndarray) -> dict:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float64)
    counts, _ = np.histogram(gray, bins=256, range=(0, 256))
    probabilities = counts[counts > 0] / counts.sum()
    return {
        "brightness": float(gray.mean()),
        "rms_contrast": float(gray.std()),
        "entropy": float(-(probabilities * np.log2(probabilities)).sum()),
    }
