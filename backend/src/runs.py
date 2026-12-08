import json
import platform
from datetime import UTC, datetime
from pathlib import Path

from src.config import results_root


def experiment_spec(experiment: str, config: dict) -> dict:
    if experiment not in config["experiments"]:
        raise KeyError(f"eksperimen '{experiment}' tidak ada di configs/experiments.yaml")
    return dict(config["experiments"][experiment])


def require_selected_clahe(spec: dict, config: dict, smoke: bool) -> None:
    uses_clahe = "clahe" in (spec.get("train"), spec.get("test"))
    if smoke or not uses_clahe or config["preprocess"]["clahe"].get("status") == "selected":
        return
    raise RuntimeError(
        "parameter CLAHE belum dipilih lewat tuning; jalankan `python -m src.tune_clahe` lebih dulu "
        "sampai configs/experiments.yaml berisi preprocess.clahe.status: selected"
    )


def results_base(smoke: bool) -> Path:
    return results_root() / "smoke" if smoke else results_root()


def run_dir(experiment: str, seed: int, smoke: bool = False) -> Path:
    return results_base(smoke) / experiment / f"seed{seed}"


def tuning_dir(clip_limit: float, tile: int, seed: int, smoke: bool = False) -> Path:
    return results_base(smoke) / "clahe_tuning" / f"c{float(clip_limit):.1f}_t{int(tile)}" / f"seed{seed}"


def weights_path(directory: Path, name: str = "best.pt") -> Path:
    return directory / "weights" / name


def training_finished(directory: Path) -> bool:
    import torch

    best = weights_path(directory, "best.pt")
    last = weights_path(directory, "last.pt")
    if not best.exists():
        return False
    if not last.exists():
        return True
    return torch.load(last, map_location="cpu", weights_only=False).get("epoch", -1) == -1


def environment_info(device: str) -> dict:
    import torch
    import ultralytics

    on_gpu = torch.cuda.is_available() and device not in ("cpu", "mps")
    return {
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if on_gpu else None,
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
    }


def timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def write_json(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, default=str))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())
