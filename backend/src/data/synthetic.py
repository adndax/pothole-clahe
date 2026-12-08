import zlib

import numpy as np

from src.preprocess import ensure_bgr_uint8


def darken(image: np.ndarray, gamma: float, beta: float, sigma: float, seed: int) -> np.ndarray:
    ensure_bgr_uint8(image)
    normalized = image.astype(np.float64) / 255.0
    darkened = (normalized**gamma) * beta * 255.0
    noise = np.random.default_rng(seed).normal(0.0, sigma, size=image.shape)
    return np.clip(np.rint(darkened + noise), 0, 255).astype(np.uint8)


def image_seed(base_seed: int, image_name: str) -> int:
    return (int(base_seed) * 1_000_003 + zlib.crc32(image_name.encode())) % (2**32)


def level_parameters(level: str, config: dict) -> dict | None:
    if level == config["synthetic"]["reference_level"]:
        return None
    return config["synthetic"]["levels"][level]


def darken_level(image: np.ndarray, image_name: str, level: str, config: dict) -> np.ndarray:
    parameters = level_parameters(level, config)
    if parameters is None:
        return image.copy()
    return darken(
        image,
        gamma=float(parameters["gamma"]),
        beta=float(parameters["beta"]),
        sigma=float(parameters["sigma"]),
        seed=image_seed(config["synthetic"]["seed"], image_name),
    )
