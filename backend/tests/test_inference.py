import numpy as np

from src.inference import detect, resize_max_side


def test_detect_returns_empty_list_for_black_image(base_model):
    result = detect(np.zeros((480, 640, 3), dtype=np.uint8), base_model, "clahe", conf=0.25, device="cpu")
    assert result.detections == []
    assert result.count == 0
    assert set(result.timing_ms) == {"preprocess", "inference"}
    assert result.processed.shape == (480, 640, 3)


def test_detect_boxes_are_inside_image(base_model, sample_road_image):
    result = detect(sample_road_image, base_model, "raw", conf=0.05, device="cpu")
    height, width = sample_road_image.shape[:2]
    for item in result.detections:
        x1, y1, x2, y2 = item["box"]
        assert 0 <= x1 < x2 <= width + 0.5 and 0 <= y1 < y2 <= height + 0.5
    confidences = [item["confidence"] for item in result.detections]
    assert confidences == sorted(confidences, reverse=True)


def test_resize_max_side_limits_longest_side():
    image = np.zeros((900, 2400, 3), dtype=np.uint8)
    assert resize_max_side(image, 1280).shape == (480, 1280, 3)
    small = np.zeros((300, 200, 3), dtype=np.uint8)
    assert resize_max_side(small, 1280) is small
