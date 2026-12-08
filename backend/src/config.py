import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_CONFIG = PROJECT_ROOT / "configs" / "experiments.yaml"
SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def load_experiments_config(path: Path = EXPERIMENTS_CONFIG) -> dict:
    with open(path) as handle:
        return yaml.safe_load(handle)


def save_experiments_config(config: dict, path: Path = EXPERIMENTS_CONFIG) -> None:
    with open(path, "w") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, default_flow_style=None)


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def data_root() -> Path:
    return resolve_project_path(os.environ.get("POTHOLE_DATA_ROOT", "data/interim"))


def processed_root() -> Path:
    return resolve_project_path(os.environ.get("POTHOLE_PROCESSED_ROOT", "data/processed"))


def results_root() -> Path:
    return resolve_project_path(os.environ.get("POTHOLE_RESULTS_ROOT", "results"))


def load_dataset_config(path: str | Path) -> dict:
    with open(resolve_project_path(path)) as handle:
        return yaml.safe_load(handle)


def dataset_root(dataset_config: dict) -> Path:
    path = Path(dataset_config["path"])
    return path if path.is_absolute() else data_root() / path


def dataset_class_names(dataset_config: dict) -> dict[int, str]:
    return {int(key): value for key, value in dataset_config["names"].items()}


def dataset_dir(dataset_name: str, config: dict) -> Path:
    return dataset_root(load_dataset_config(config["datasets"][dataset_name]))


def class_names(dataset_name: str, config: dict) -> dict[int, str]:
    return dataset_class_names(load_dataset_config(config["datasets"][dataset_name]))


def list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)


def label_path_for(image_path: Path) -> Path:
    parts = list(image_path.parts)
    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"
    return Path(*parts).with_suffix(".txt")
