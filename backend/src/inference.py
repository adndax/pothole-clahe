import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.config import resolve_project_path
from src.preprocess import ensure_bgr_uint8, get_preprocessor


@dataclass
class DetectionResult:
    processed: np.ndarray
    detections: list[dict] = field(default_factory=list)
    timing_ms: dict = field(default_factory=dict)

    @property
    def count(self) -> int:
        return len(self.detections)


def load_model(path: str | Path):
    from ultralytics import YOLO

    weights = resolve_project_path(path)
    if not weights.exists():
        raise FileNotFoundError(f"bobot model tidak ditemukan: {weights}")
    return YOLO(str(weights))


def resize_max_side(image: np.ndarray, max_side: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    if scale >= 1:
        return image
    return cv2.resize(
        image, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA
    )


def predict_boxes(model, image: np.ndarray, conf: float, imgsz: int, iou: float, device: str | None) -> list[dict]:
    boxes = model.predict(image, conf=conf, iou=iou, imgsz=imgsz, device=device, verbose=False)[0].boxes
    if boxes is None or len(boxes) == 0:
        return []
    coordinates = boxes.xyxy.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()
    return [
        {
            "id": rank + 1,
            "box": [round(float(value), 1) for value in coordinates[index]],
            "confidence": round(float(confidences[index]), 4),
        }
        for rank, index in enumerate(np.argsort(-confidences))
    ]


def detect(
    image_bgr: np.ndarray,
    model,
    preprocess: str = "raw",
    conf: float = 0.25,
    clahe_params: dict | None = None,
    imgsz: int = 640,
    iou: float = 0.7,
    device: str | None = None,
    config: dict | None = None,
) -> DetectionResult:
    ensure_bgr_uint8(image_bgr)
    preprocessor = get_preprocessor(preprocess, config, clahe_params)
    started = time.perf_counter()
    processed = preprocessor(image_bgr)
    preprocessed = time.perf_counter()
    detections = predict_boxes(model, processed, conf, imgsz, iou, device)
    finished = time.perf_counter()
    timing_ms = {
        "preprocess": round((preprocessed - started) * 1000, 2),
        "inference": round((finished - preprocessed) * 1000, 2),
    }
    return DetectionResult(processed=processed, detections=detections, timing_ms=timing_ms)
