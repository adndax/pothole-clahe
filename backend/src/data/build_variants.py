import argparse
import csv
import json
import shutil
import statistics
from pathlib import Path

import cv2
import yaml

from src.config import (
    SPLITS,
    class_names,
    dataset_dir,
    label_path_for,
    list_images,
    load_experiments_config,
    processed_root,
    results_root,
)
from src.data.synthetic import darken_level, level_parameters
from src.preprocess import get_preprocessor, image_quality, variant_tag


def is_synthetic(level: str | None, config: dict) -> bool:
    return level is not None and level_parameters(level, config) is not None


def variant_name(
    dataset: str, preprocess: str, level: str | None, config: dict, clahe_overrides: dict | None = None
) -> str:
    tag = variant_tag(preprocess, config, clahe_overrides)
    return f"{dataset}_{level}_{tag}" if is_synthetic(level, config) else f"{dataset}_{tag}"


def write_data_yaml(path: Path, root: Path, split_dirs: dict[str, str], names: dict[int, str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"path": str(root), **split_dirs, "names": names}, sort_keys=False))
    return path


def build_split(images: list[Path], target_root: Path, split: str, transform, jpeg_quality: int) -> None:
    (target_root / "images" / split).mkdir(parents=True, exist_ok=True)
    (target_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    for image_path in images:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"gagal membaca {image_path}")
        target_image = target_root / "images" / split / f"{image_path.stem}.jpg"
        cv2.imwrite(str(target_image), transform(image, image_path.name), [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        shutil.copy2(label_path_for(image_path), target_root / "labels" / split / f"{image_path.stem}.txt")


def ensure_variant(
    dataset: str,
    preprocess: str,
    level: str | None = None,
    config: dict | None = None,
    clahe_overrides: dict | None = None,
) -> Path:
    config = config or load_experiments_config()
    source_root = dataset_dir(dataset, config)
    names = class_names(dataset, config)
    synthetic = is_synthetic(level, config)
    variant_root = processed_root() / variant_name(dataset, preprocess, level, config, clahe_overrides)
    yaml_path = variant_root / "data.yaml"

    if preprocess == "raw" and not synthetic:
        return write_data_yaml(yaml_path, source_root, {split: f"images/{split}" for split in SPLITS}, names)

    splits = (config["synthetic"]["source_split"],) if synthetic else SPLITS
    source_images = {split: list_images(source_root / "images" / split) for split in splits}
    manifest = {
        "source": str(source_root),
        "variant_tag": variant_tag(preprocess, config, clahe_overrides),
        "level_parameters": level_parameters(level, config) if synthetic else None,
        "synthetic_seed": config["synthetic"]["seed"] if synthetic else None,
        "jpeg_quality": int(config["preprocess"]["jpeg_quality"]),
        "image_counts": {split: len(images) for split, images in source_images.items()},
    }
    manifest_path = variant_root / "variant.json"
    if not manifest_path.exists() or json.loads(manifest_path.read_text()) != manifest:
        shutil.rmtree(variant_root, ignore_errors=True)
        preprocessor = get_preprocessor(preprocess, config, clahe_overrides)

        def transform(image, name):
            return preprocessor(darken_level(image, name, level, config) if synthetic else image)

        for split, images in source_images.items():
            if not images:
                raise FileNotFoundError(f"tidak ada citra di {source_root / 'images' / split}")
            build_split(images, variant_root, split, transform, manifest["jpeg_quality"])
        manifest_path.write_text(json.dumps(manifest, indent=2))

    split_dirs = {split: f"images/{splits[0] if synthetic else split}" for split in SPLITS}
    return write_data_yaml(yaml_path, variant_root, split_dirs, names)


def write_darkness_levels(config: dict) -> Path:
    rows = []
    for level in (config["synthetic"]["reference_level"], *config["synthetic"]["levels"]):
        root = Path(yaml.safe_load(ensure_variant("day", "raw", level, config).read_text())["path"])
        images = list_images(root / "images" / config["synthetic"]["source_split"])
        parameters = level_parameters(level, config) or {"gamma": 1.0, "beta": 1.0, "sigma": 0}
        brightness = statistics.fmean(image_quality(cv2.imread(str(path)))["brightness"] for path in images)
        rows.append({"level": level, **parameters, "images": len(images), "mean_brightness": round(brightness, 3)})
    output = results_root() / "darkness_levels.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Bangun varian preprocessing di data/processed/")
    parser.add_argument("--dataset", required=True, choices=["night", "day"])
    parser.add_argument("--variants", nargs="+", default=["raw", "clahe", "he", "gamma"])
    parser.add_argument("--levels", nargs="*", default=[])
    parser.add_argument("--darkness-report", action="store_true")
    args = parser.parse_args()
    config = load_experiments_config()
    for preprocess in args.variants:
        for level in args.levels or [None]:
            print(ensure_variant(args.dataset, preprocess, level, config))
    if args.darkness_report:
        print(write_darkness_levels(config).read_text())


if __name__ == "__main__":
    main()
