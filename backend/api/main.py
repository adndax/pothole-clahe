import base64
import csv
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import (
    ClaheParams,
    DetectionResult,
    DetectResponse,
    Example,
    Health,
    Limits,
    MetricSummary,
    Mode,
    ModelKey,
    ModelStatus,
    Summary,
)
from src.config import PROJECT_ROOT, list_images, load_experiments_config, resolve_project_path, results_root
from src.inference import detect, load_model, resize_max_side
from src.preprocess import clahe_params, luminance_histogram

FRONTEND_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"
FRONTEND_DIST = Path(os.environ.get("POTHOLE_FRONTEND_DIST", PROJECT_ROOT.parent / "frontend" / "dist"))
SUMMARY_PAIR = {"baseline": "E1", "clahe": "E3"}
COMPARE_PLAN = (("e1", "raw"), ("e3", "clahe"))


def default_model_paths(config: dict) -> dict[str, Path]:
    return {key: resolve_project_path(item["path"]) for key, item in config["web"]["models"].items()}


def result_label(use_clahe: bool, model_label: str) -> str:
    return f"{'Dengan' if use_clahe else 'Tanpa'} CLAHE · {model_label}"


def encode_jpeg_base64(image: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise HTTPException(500, "Gagal mengodekan gambar hasil.")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def decode_upload(content: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(415, "File tidak bisa dibaca sebagai gambar. Gunakan JPG, PNG, atau WEBP.")
    return image


def read_metric_summary(path: Path, experiment: str) -> MetricSummary | None:
    if not path.exists():
        return None
    with open(path) as handle:
        rows = [row for row in csv.DictReader(handle) if row["experiment"] == experiment and row["level"] == "test"]
    if not rows:
        return None
    row = rows[0]

    def optional(value: str) -> float | None:
        return float(value) if value else None

    return MetricSummary(
        experiment=experiment,
        n_seeds=int(row["n_seeds"]),
        map50_mean=float(row["map50_mean"]),
        map50_std=optional(row["map50_std"]),
        map50_95_mean=float(row["map50_95_mean"]),
        map50_95_std=optional(row["map50_95_std"]),
    )


def create_app(
    model_paths: dict[str, Path] | None = None,
    examples_dir: Path = EXAMPLES_DIR,
    summary_path: Path | None = None,
    frontend_dist: Path | None = FRONTEND_DIST,
) -> FastAPI:
    config = load_experiments_config()
    web = config["web"]
    paths = model_paths or default_model_paths(config)
    summary_file = summary_path or results_root() / "summary.csv"
    inference_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.models = {key: load_model(path) for key, path in paths.items() if Path(path).exists()}
        warmup_image = np.zeros((640, 640, 3), dtype=np.uint8)
        for model in app.state.models.values():
            detect(warmup_image, model, "clahe", float(web["default_conf"]), device="cpu", config=config)
        yield
        app.state.models = {}

    app = FastAPI(title="Deteksi Lubang Jalan Low-Light", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=FRONTEND_ORIGINS, allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, error: RequestValidationError) -> JSONResponse:
        first = error.errors()[0] if error.errors() else {}
        field = ".".join(str(part) for part in first.get("loc", [])[1:]) or "input"
        message = first.get("msg", "periksa kembali nilainya")
        return JSONResponse(status_code=422, content={"detail": f"Input tidak valid pada '{field}': {message}."})

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, __: Exception) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": "Terjadi kesalahan saat memproses citra."})

    @app.get("/api/health")
    def health() -> Health:
        loaded = app.state.models
        models = [
            ModelStatus(
                key=key,
                label=web["models"][key]["label"],
                path=os.path.relpath(path, PROJECT_ROOT),
                loaded=key in loaded,
            )
            for key, path in paths.items()
        ]
        return Health(
            status="ok" if all(model.loaded for model in models) else "degraded",
            models=models,
            clahe=ClaheParams(**clahe_params(config), status=config["preprocess"]["clahe"].get("status", "default")),
            limits=Limits(
                max_upload_mb=web["max_upload_mb"],
                max_side=web["max_side"],
                conf_range=tuple(web["conf_range"]),
                default_conf=web["default_conf"],
                clip_limit_range=tuple(web["clip_limit_range"]),
                tiles=web["tiles"],
            ),
        )

    @app.get("/api/summary")
    def summary() -> Summary:
        baseline = read_metric_summary(summary_file, SUMMARY_PAIR["baseline"])
        clahe = read_metric_summary(summary_file, SUMMARY_PAIR["clahe"])
        if not baseline or not clahe:
            return Summary(available=False)
        return Summary(
            available=True,
            baseline=baseline,
            clahe=clahe,
            map50_difference=round(clahe.map50_mean - baseline.map50_mean, 4),
            map50_95_difference=round(clahe.map50_95_mean - baseline.map50_95_mean, 4),
        )

    @app.get("/api/examples")
    def examples() -> list[Example]:
        return [
            Example(name=path.name, url=f"/api/examples/files/{path.name}") for path in list_images(examples_dir)[:6]
        ]

    if examples_dir.is_dir():
        app.mount("/api/examples/files", StaticFiles(directory=examples_dir), name="examples")

    @app.post("/api/detect")
    async def detect_endpoint(
        file: Annotated[UploadFile, File()],
        mode: Annotated[Mode, Form()] = "compare",
        model: Annotated[ModelKey, Form()] = "e3",
        use_clahe: Annotated[bool, Form()] = True,
        conf: Annotated[float, Form(ge=web["conf_range"][0], le=web["conf_range"][1])] = web["default_conf"],
        clip_limit: Annotated[float | None, Form(ge=web["clip_limit_range"][0], le=web["clip_limit_range"][1])] = None,
        tile: Annotated[int | None, Form()] = None,
    ) -> DetectResponse:
        if tile is not None and tile not in web["tiles"]:
            raise HTTPException(422, f"Ukuran tile harus salah satu dari {web['tiles']}.")
        suffix = Path(file.filename or "").suffix.lower()
        if file.content_type not in ALLOWED_TYPES or suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(415, "Format file tidak didukung. Gunakan JPG, PNG, atau WEBP.")
        max_bytes = int(web["max_upload_mb"]) * 1024 * 1024
        content = await file.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise HTTPException(413, f"Ukuran file melebihi {web['max_upload_mb']} MB.")
        image = resize_max_side(decode_upload(content), int(web["max_side"]))

        plan = COMPARE_PLAN if mode == "compare" else ((model, "clahe" if use_clahe else "raw"),)
        missing = [key for key, _ in plan if key not in app.state.models]
        if missing:
            names = ", ".join(str(paths[key]) for key in missing)
            raise HTTPException(
                503, f"Bobot model belum tersedia ({names}). Salin hasil training ke folder backend/models/."
            )

        params = clahe_params(config, {"clip_limit": clip_limit, "tile": tile})
        bins = int(web["histogram_bins"])
        histogram_before = luminance_histogram(image, bins)
        results = []
        for model_key, preprocess in plan:
            with inference_lock:
                outcome = detect(
                    image,
                    app.state.models[model_key],
                    preprocess,
                    conf,
                    clahe_params=params,
                    device="cpu",
                    config=config,
                )
            results.append(
                DetectionResult(
                    label=result_label(preprocess == "clahe", web["models"][model_key]["label"]),
                    model=model_key,
                    preprocess=preprocess,
                    image=encode_jpeg_base64(outcome.processed),
                    detections=[
                        {"id": item["id"], "box": item["box"], "confidence": item["confidence"]}
                        for item in outcome.detections
                    ],
                    count=outcome.count,
                    timing_ms=outcome.timing_ms,
                    histogram={"before": histogram_before, "after": luminance_histogram(outcome.processed, bins)},
                )
            )
        height, width = image.shape[:2]
        return DetectResponse(
            width=width, height=height, clip_limit=params["clip_limit"], tile=params["tile"], conf=conf, results=results
        )

    if frontend_dist and frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")

    return app


app = create_app()
