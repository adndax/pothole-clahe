import pytest

from src.report import average_precision, match_image, paired_bootstrap, per_image_f1

RECORD = {
    "image": "a.jpg",
    "ground_truth": [[0, 0, 10, 10], [20, 20, 30, 30]],
    "predictions": [
        {"box": [0, 0, 10, 10], "confidence": 0.9},
        {"box": [0, 0, 10, 10], "confidence": 0.8},
        {"box": [50, 50, 60, 60], "confidence": 0.7},
    ],
}


def test_match_image_counts_each_ground_truth_once():
    confidences, hits, ground_truth = match_image(RECORD, 0.5)
    assert ground_truth == 2
    assert hits.tolist() == [1.0, 0.0, 0.0]


def test_average_precision_is_one_for_perfect_predictions():
    perfect = {
        "image": "b.jpg",
        "ground_truth": RECORD["ground_truth"],
        "predictions": [{"box": box, "confidence": 0.9} for box in RECORD["ground_truth"]],
    }
    assert average_precision(*match_image(perfect, 0.5)) == pytest.approx(1.0, abs=1e-3)


def test_paired_bootstrap_of_identical_predictions_has_zero_difference():
    records = [dict(RECORD, image=f"{index}.jpg") for index in range(5)]
    result = paired_bootstrap(records, records, 0.5, resamples=50, random_state=0)
    assert result["difference"] == 0
    assert result["ci95_low"] == result["ci95_high"] == 0


def test_per_image_f1_uses_confidence_threshold():
    assert per_image_f1(RECORD, 0.85, 0.5) == pytest.approx(2 / 3)
