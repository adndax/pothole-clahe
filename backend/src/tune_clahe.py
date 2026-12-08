import argparse
import csv
from pathlib import Path

from src.config import load_experiments_config, save_experiments_config
from src.data.build_variants import ensure_variant
from src.evaluate import validate
from src.runs import (
    environment_info,
    read_json,
    results_base,
    timestamp,
    training_finished,
    tuning_dir,
    weights_path,
    write_json,
)
from src.train import train_model, training_arguments


def tune_candidate(clip_limit: float, tile: int, device: str, config: dict, smoke: bool) -> Path:
    from ultralytics import YOLO

    tuning = config["clahe_tuning"]
    directory = tuning_dir(clip_limit, tile, tuning["seed"], smoke)
    metrics_path = directory / "metrics.json"
    if metrics_path.exists():
        print(f"[lewati] {metrics_path} sudah ada")
        return metrics_path
    candidate = {"clip_limit": float(clip_limit), "tile": int(tile)}
    data_yaml = ensure_variant(tuning["dataset"], "clahe", config=config, clahe_overrides=candidate)
    arguments = training_arguments(config, smoke, epochs=tuning["epochs"])
    train_model(data_yaml, directory, tuning["seed"], device, arguments, config)
    if not training_finished(directory):
        raise RuntimeError(f"training kandidat {candidate} belum selesai")
    model = YOLO(str(weights_path(directory)))
    metrics = validate(model, data_yaml, "val", arguments["imgsz"], device, config, directory / "eval" / "val")
    write_json(
        metrics_path,
        {
            "candidate": candidate,
            "seed": tuning["seed"],
            "smoke": smoke,
            "split": "val",
            "data": str(data_yaml),
            "train_args": arguments,
            "metrics": {"val": metrics},
            "environment": environment_info(device),
            "created_at": timestamp(),
        },
    )
    return metrics_path


def select_best(config: dict, smoke: bool) -> dict:
    tuning = config["clahe_tuning"]
    rows = []
    for clip_limit, tile in tuning["candidates"]:
        metrics_path = tuning_dir(clip_limit, tile, tuning["seed"], smoke) / "metrics.json"
        if not metrics_path.exists():
            raise FileNotFoundError(f"hasil tuning belum lengkap: {metrics_path}")
        values = read_json(metrics_path)["metrics"]["val"]
        rows.append(
            {
                "clip_limit": float(clip_limit),
                "tile": int(tile),
                **{f"val_{key}": round(values[key], 5) for key in ("map50_95", "map50", "precision", "recall")},
            }
        )
    metric_column = f"val_{tuning['metric']}"
    best = max(rows, key=lambda row: row[metric_column])
    for row in rows:
        row["selected"] = row is best
    output = results_base(smoke) / "clahe_tuning.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(output.read_text())
    if not smoke:
        config["preprocess"]["clahe"] = {
            "clip_limit": best["clip_limit"],
            "tile": best["tile"],
            "status": "selected",
            "selected_by": f"{metric_column} tertinggi di {output.name}",
        }
        save_experiments_config(config)
        print(f"configs/experiments.yaml diperbarui: clip_limit={best['clip_limit']}, tile={best['tile']}")
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Tuning parameter CLAHE di validation set D1")
    parser.add_argument("--device", default="0")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--select-only", action="store_true")
    args = parser.parse_args()
    config = load_experiments_config()
    if not args.select_only:
        for clip_limit, tile in config["clahe_tuning"]["candidates"]:
            print(tune_candidate(clip_limit, tile, args.device, config, args.smoke))
    select_best(config, args.smoke)


if __name__ == "__main__":
    main()
