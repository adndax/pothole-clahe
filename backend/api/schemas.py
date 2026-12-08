from typing import Literal

from pydantic import BaseModel

ModelKey = Literal["e1", "e3"]
Mode = Literal["compare", "single"]


class ModelStatus(BaseModel):
    key: ModelKey
    label: str
    path: str
    loaded: bool


class ClaheParams(BaseModel):
    clip_limit: float
    tile: int
    status: str


class Limits(BaseModel):
    max_upload_mb: int
    max_side: int
    conf_range: tuple[float, float]
    default_conf: float
    clip_limit_range: tuple[float, float]
    tiles: list[int]


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    models: list[ModelStatus]
    clahe: ClaheParams
    limits: Limits


class MetricSummary(BaseModel):
    experiment: str
    n_seeds: int
    map50_mean: float
    map50_std: float | None
    map50_95_mean: float
    map50_95_std: float | None


class Summary(BaseModel):
    available: bool
    baseline: MetricSummary | None = None
    clahe: MetricSummary | None = None
    map50_difference: float | None = None
    map50_95_difference: float | None = None


class Example(BaseModel):
    name: str
    url: str


class Detection(BaseModel):
    id: int
    box: tuple[float, float, float, float]
    confidence: float


class Timing(BaseModel):
    preprocess: float
    inference: float


class Histogram(BaseModel):
    before: list[float]
    after: list[float]


class DetectionResult(BaseModel):
    label: str
    model: ModelKey
    preprocess: Literal["raw", "clahe"]
    image: str
    detections: list[Detection]
    count: int
    timing_ms: Timing
    histogram: Histogram


class DetectResponse(BaseModel):
    width: int
    height: int
    clip_limit: float
    tile: int
    conf: float
    results: list[DetectionResult]
