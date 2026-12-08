import argparse
from pathlib import Path

import cv2
import yaml

from src.config import dataset_dir, label_path_for, list_images, load_experiments_config
from src.data.build_variants import ensure_variant
from src.data.labels import read_label_file
from src.inference import detect
from src.preprocess import clahe_params
from src.runs import (
    environment_info,
    experiment_spec,
    require_selected_clahe,
    run_dir,
    timestamp,
    weights_path,
    write_json,
)


def f1_score(precision: float, recall: float) -> float:
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def validate(model, data_yaml: Path, split: str, imgsz: int, device: str, config: dict, output_dir: Path) -> dict:
    evaluation = config["evaluation"]
    results = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=evaluation["batch"],
        conf=evaluation["conf"],
        iou=evaluation["iou"],
        device=device,
        plots=False,
        verbose=False,
        project=str(output_dir.parent),
        name=output_dir.name,
        exist_ok=True,
    )
    precision, recall = float(results.box.mp), float(results.box.mr)
    image_dir = Path(yaml.safe_load(data_yaml.read_text())["path"]) / "images" / split
    return {
        "images": len(list_images(image_dir)),
        "precision": precision,
        "recall": recall,
        "f1": f1_score(precision, recall),
        "map50": float(results.box.map50),
        "map50_95": float(results.box.map),
        "speed_ms": {key: float(value) for key, value in results.speed.items()},
    }


def collect_predictions(model, dataset: str, preprocess: str, imgsz: int, device: str, config: dict) -> list[dict]:
    evaluation = config["evaluation"]
    records = []
    for image_path in list_images(dataset_dir(dataset, config) / "images" / "test"):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        height, width = image.shape[:2]
        boxes = read_label_file(label_path_for(image_path))[0]
        result = detect(
            image,
            model,
            preprocess,
            evaluation["conf"],
            imgsz=imgsz,
            iou=evaluation["iou"],
            device=device,
            config=config,
        )
        records.append(
            {
                "image": image_path.name,
                "ground_truth": [[round(value, 1) for value in box.to_xyxy(width, height)] for box in boxes],
                "predictions": [{"box": item["box"], "confidence": item["confidence"]} for item in result.detections],
            }
        )
    return records


def evaluate_run(experiment: str, seed: int, device: str, smoke: bool = False) -> Path:
    from ultralytics import YOLO

    config = load_experiments_config()
    spec = experiment_spec(experiment, config)
    require_selected_clahe(spec, config, smoke)
    source_experiment = spec.get("weights_from", experiment)
    source_dir = run_dir(source_experiment, seed, smoke)
    weights = weights_path(source_dir)
    if not weights.exists():
        raise FileNotFoundError(
            f"{experiment} butuh bobot {weights}; jalankan training {source_experiment} seed {seed} dulu"
        )
    directory = run_dir(experiment, seed, smoke)
    imgsz = config["smoke"]["imgsz"] if smoke else config["train"]["imgsz"]
    model = YOLO(str(weights))

    metrics, test_data = {}, {}
    for level in spec.get("levels") or ["test"]:
        data_yaml = ensure_variant(spec["dataset"], spec["test"], None if level == "test" else level, config)
        test_data[level] = str(data_yaml)
        metrics[level] = validate(model, data_yaml, "test", imgsz, device, config, directory / "eval" / level)

    predictions_file = None
    if spec["dataset"] == "night" and seed == config["evaluation"]["bootstrap"]["seed_run"]:
        predictions_file = directory / "predictions_test.json"
        predictions = collect_predictions(model, spec["dataset"], spec["test"], imgsz, device, config)
        write_json(
            predictions_file,
            {"experiment": experiment, "seed": seed, "preprocess": spec["test"], "images": predictions},
        )

    train_args_file = source_dir / "args.yaml"
    metrics_path = directory / "metrics.json"
    write_json(
        metrics_path,
        {
            "experiment": experiment,
            "seed": seed,
            "smoke": smoke,
            "dataset": spec["dataset"],
            "train_preprocess": experiment_spec(source_experiment, config)["train"],
            "test_preprocess": spec["test"],
            "weights": str(weights),
            "clahe_params": {**clahe_params(config), "status": config["preprocess"]["clahe"].get("status")},
            "evaluation_args": {**config["evaluation"], "imgsz": imgsz, "split": "test"},
            "train_args": yaml.safe_load(train_args_file.read_text()) if train_args_file.exists() else None,
            "test_data": test_data,
            "metrics": metrics,
            "predictions_file": str(predictions_file) if predictions_file else None,
            "environment": environment_info(device),
            "created_at": timestamp(),
        },
    )
    return metrics_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi eksperimen di test set dan tulis metrics.json")
    parser.add_argument("--exp", required=True)
    parser.add_argument("--seed", type=int, nargs="+", default=[0])
    parser.add_argument("--device", default="0")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for seed in args.seed:
        print(evaluate_run(args.exp, seed, args.device, args.smoke))


if __name__ == "__main__":
    main()
