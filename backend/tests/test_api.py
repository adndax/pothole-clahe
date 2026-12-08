import csv

import cv2
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.config import PROJECT_ROOT, list_images


@pytest.fixture(scope="module")
def examples_dir(tmp_path_factory):
    bundled = PROJECT_ROOT / "api" / "examples"
    if list_images(bundled):
        return bundled
    fallback = list_images(PROJECT_ROOT / "data" / "interim" / "day" / "images" / "test")
    if not fallback:
        pytest.skip("belum ada citra contoh")
    directory = tmp_path_factory.mktemp("examples")
    (directory / fallback[0].name).write_bytes(fallback[0].read_bytes())
    return directory


@pytest.fixture(scope="module")
def client(base_model_path, examples_dir, tmp_path_factory):
    summary = tmp_path_factory.mktemp("results") / "summary.csv"
    app = create_app(
        {"e1": base_model_path, "e3": base_model_path},
        examples_dir=examples_dir,
        summary_path=summary,
        frontend_dist=None,
    )
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def example_bytes(examples_dir):
    path = list_images(examples_dir)[0]
    return path.name, path.read_bytes()


def post_image(client, name, content, mime="image/jpeg", **fields):
    return client.post(
        "/api/detect", files={"file": (name, content, mime)}, data={key: str(value) for key, value in fields.items()}
    )


def test_health_reports_models_and_clahe(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert {model["key"] for model in body["models"]} == {"e1", "e3"}
    assert body["clahe"]["tile"] in (4, 8, 16)


def test_compare_mode_returns_two_results(client, example_bytes):
    response = post_image(client, *example_bytes, mode="compare", conf=0.25)
    assert response.status_code == 200
    body = response.json()
    assert [item["preprocess"] for item in body["results"]] == ["raw", "clahe"]
    assert [item["model"] for item in body["results"]] == ["e1", "e3"]
    assert max(body["width"], body["height"]) <= 1280
    for item in body["results"]:
        assert item["count"] == len(item["detections"])
        assert len(item["histogram"]["before"]) == len(item["histogram"]["after"]) == 64
        assert item["image"]
        assert set(item["timing_ms"]) == {"preprocess", "inference"}


def test_single_mode_honours_model_and_clahe_toggle(client, example_bytes):
    body = post_image(
        client, *example_bytes, mode="single", model="e1", use_clahe="false", clip_limit=3.5, tile=16
    ).json()
    assert len(body["results"]) == 1
    assert body["results"][0]["model"] == "e1"
    assert body["results"][0]["preprocess"] == "raw"
    assert body["tile"] == 16


def test_large_image_is_resized(client):
    large = cv2.imencode(
        ".png",
        (255 * (cv2.getGaussianKernel(2000, 300) @ cv2.getGaussianKernel(3000, 300).T * 1e6).clip(0, 1)).astype(
            "uint8"
        ),
    )[1].tobytes()
    body = post_image(client, "large.png", large, "image/png").json()
    assert (body["width"], body["height"]) == (1280, 853)


def test_non_image_file_is_rejected(client):
    response = post_image(client, "notes.txt", b"bukan gambar", "text/plain")
    assert 400 <= response.status_code < 500
    assert "detail" in response.json()


def test_corrupt_image_is_rejected(client):
    response = post_image(client, "broken.jpg", b"\xff\xd8 rusak", "image/jpeg")
    assert response.status_code == 415
    assert isinstance(response.json()["detail"], str)


def test_out_of_range_parameters_return_json_detail(client, example_bytes):
    for fields in ({"conf": 0.95}, {"tile": 5}, {"clip_limit": 9}, {"mode": "batch"}):
        response = post_image(client, *example_bytes, **fields)
        assert response.status_code == 422
        assert isinstance(response.json()["detail"], str)


def test_examples_are_listed_with_urls(client):
    examples = client.get("/api/examples").json()
    assert 1 <= len(examples) <= 6
    assert client.get(examples[0]["url"]).status_code == 200


def test_summary_is_unavailable_without_results(client):
    assert client.get("/api/summary").json() == {
        "available": False,
        "baseline": None,
        "clahe": None,
        "map50_difference": None,
        "map50_95_difference": None,
    }


def test_summary_reads_e1_and_e3_from_csv(base_model_path, examples_dir, tmp_path):
    summary = tmp_path / "summary.csv"
    columns = ["experiment", "level", "n_seeds", "map50_mean", "map50_std", "map50_95_mean", "map50_95_std"]
    with open(summary, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerow(dict(zip(columns, ["E1", "test", 3, 0.5, 0.01, 0.25, 0.02], strict=True)))
        writer.writerow(dict(zip(columns, ["E3", "test", 1, 0.55, "", 0.27, ""], strict=True)))
    app = create_app(
        {"e1": base_model_path, "e3": base_model_path},
        examples_dir=examples_dir,
        summary_path=summary,
        frontend_dist=None,
    )
    with TestClient(app) as test_client:
        body = test_client.get("/api/summary").json()
    assert body["available"] is True
    assert body["map50_difference"] == pytest.approx(0.05)
    assert body["clahe"]["map50_std"] is None


def test_missing_weights_returns_503(examples_dir, example_bytes, tmp_path):
    app = create_app(
        {"e1": tmp_path / "tidak_ada.pt", "e3": tmp_path / "tidak_ada.pt"},
        examples_dir=examples_dir,
        summary_path=tmp_path / "s.csv",
        frontend_dist=None,
    )
    with TestClient(app) as test_client:
        assert test_client.get("/api/health").json()["status"] == "degraded"
        response = post_image(test_client, *example_bytes)
    assert response.status_code == 503
    assert "backend/models" in response.json()["detail"]
