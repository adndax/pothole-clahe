import argparse
import statistics
from pathlib import Path

import cv2

from src.config import dataset_dir, list_images, load_experiments_config, resolve_project_path, results_root
from src.inference import detect, load_model
from src.runs import environment_info, experiment_spec, run_dir, timestamp, weights_path, write_json


def timing_weights(experiment: str, source: str, config: dict) -> Path:
    if source == "results":
        return weights_path(run_dir(experiment, config["evaluation"]["bootstrap"]["seed_run"]))
    web_model = next(item for item in config["web"]["models"].values() if item["experiment"] == experiment)
    return resolve_project_path(web_model["path"])


def summarize(values: list[float]) -> dict:
    return {
        "mean": round(statistics.fmean(values), 3),
        "std": round(statistics.stdev(values), 3) if len(values) > 1 else 0.0,
        "median": round(statistics.median(values), 3),
    }


def measure(experiment: str, device: str, source: str, config: dict) -> dict:
    spec = experiment_spec(experiment, config)
    weights = timing_weights(experiment, source, config)
    model = load_model(weights)
    warmup, count = int(config["timing"]["warmup"]), int(config["timing"]["images"])
    images = list_images(dataset_dir(spec["dataset"], config) / "images" / "test")[: warmup + count]
    timings = []
    for image_path in images:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        result = detect(
            image,
            model,
            spec["test"],
            config["web"]["default_conf"],
            imgsz=config["train"]["imgsz"],
            device=device,
            config=config,
        )
        timings.append(result.timing_ms)
    measured = timings[warmup:]
    return {
        "experiment": experiment,
        "preprocess": spec["test"],
        "weights": str(weights),
        "images_measured": len(measured),
        "warmup_discarded": warmup,
        "preprocess_ms": summarize([item["preprocess"] for item in measured]),
        "inference_ms": summarize([item["inference"] for item in measured]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ukur waktu preprocessing dan inferensi per citra")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--label", required=True, help="misalnya gpu-kaggle atau cpu-laptop")
    parser.add_argument("--weights-source", choices=["results", "models"], default="results")
    args = parser.parse_args()
    config = load_experiments_config()
    measurements = [
        measure(experiment, args.device, args.weights_source, config) for experiment in config["timing"]["pair"]
    ]
    output = results_root() / "timing" / f"{args.label}.json"
    write_json(
        output,
        {
            "label": args.label,
            "environment": environment_info(args.device),
            "measurements": measurements,
            "created_at": timestamp(),
        },
    )
    for item in measurements:
        preprocess_ms, inference_ms = item["preprocess_ms"]["mean"], item["inference_ms"]["mean"]
        print(f"{item['experiment']}: preprocess {preprocess_ms} ms, inferensi {inference_ms} ms")
    print(output)


if __name__ == "__main__":
    main()
