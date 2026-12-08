import argparse
import time
from pathlib import Path

from src.config import load_experiments_config, resolve_project_path
from src.data.build_variants import ensure_variant
from src.runs import experiment_spec, require_selected_clahe, run_dir, training_finished, weights_path, write_json


def training_arguments(config: dict, smoke: bool, epochs: int | None = None) -> dict:
    train = config["train"]
    arguments = {
        "imgsz": train["imgsz"],
        "epochs": epochs or train["epochs"],
        "patience": train["patience"],
        "batch": train["batch"],
        "workers": train["workers"],
        "deterministic": train["deterministic"],
        **train["augment"],
    }
    if smoke:
        arguments.update(config["smoke"])
    return arguments


def train_model(data_yaml: Path, directory: Path, seed: int, device: str, arguments: dict, config: dict) -> None:
    from ultralytics import YOLO

    if training_finished(directory):
        print(f"[lewati] training {directory} sudah selesai")
        return
    started = time.time()
    last = weights_path(directory, "last.pt")
    resumed = last.exists()
    if resumed:
        print(f"[lanjut] melanjutkan training dari {last}")
        YOLO(str(last)).train(resume=True, device=device)
    else:
        YOLO(str(resolve_project_path(config["train"]["model"]))).train(
            data=str(data_yaml),
            project=str(directory.parent),
            name=directory.name,
            exist_ok=True,
            seed=seed,
            device=device,
            plots=False,
            **arguments,
        )
    write_json(directory / "train_time.json", {"seconds": round(time.time() - started, 1), "resumed": resumed})


def run_experiment(experiment: str, seed: int, device: str, smoke: bool = False) -> Path:
    from src.evaluate import evaluate_run

    config = load_experiments_config()
    spec = experiment_spec(experiment, config)
    require_selected_clahe(spec, config, smoke)
    metrics_path = run_dir(experiment, seed, smoke) / "metrics.json"
    if metrics_path.exists():
        print(f"[lewati] {metrics_path} sudah ada")
        return metrics_path
    if "train" in spec:
        data_yaml = ensure_variant(spec["dataset"], spec["train"], config=config)
        train_model(
            data_yaml, run_dir(experiment, seed, smoke), seed, device, training_arguments(config, smoke), config
        )
    return evaluate_run(experiment, seed, device, smoke)


def main() -> None:
    parser = argparse.ArgumentParser(description="Latih dan evaluasi satu eksperimen")
    parser.add_argument("--exp", required=True)
    parser.add_argument("--seed", type=int, nargs="+", default=[0])
    parser.add_argument("--device", default="0")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for seed in args.seed:
        print(run_experiment(args.exp, seed, args.device, args.smoke))


if __name__ == "__main__":
    main()
