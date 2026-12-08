import argparse
import csv
import json
import statistics
from pathlib import Path

import cv2
import numpy as np

from src.config import PROJECT_ROOT, dataset_dir, list_images, load_experiments_config, results_root
from src.data.synthetic import darken_level
from src.preprocess import get_preprocessor, image_quality

METRICS = {"map50": "mAP@0.5", "map50_95": "mAP@0.5:0.95", "precision": "Precision", "recall": "Recall", "f1": "F1"}
SERIES_COLORS = ("#257de0", "#f47230", "#00b894")
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e5e5e5"


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_summary(config: dict) -> list[dict]:
    rows = []
    for experiment, spec in config["experiments"].items():
        runs = [
            json.loads(path.read_text()) for path in sorted((results_root() / experiment).glob("seed*/metrics.json"))
        ]
        if not runs:
            continue
        for level in runs[0]["metrics"]:
            row = {
                "experiment": experiment,
                "dataset": spec["dataset"],
                "train_preprocess": runs[0]["train_preprocess"],
                "test_preprocess": runs[0]["test_preprocess"],
                "level": level,
                "n_seeds": len(runs),
                "seeds": " ".join(str(run["seed"]) for run in runs),
            }
            for metric in METRICS:
                values = [run["metrics"][level][metric] for run in runs]
                row[f"{metric}_mean"] = round(statistics.fmean(values), 4)
                row[f"{metric}_std"] = round(statistics.stdev(values), 4) if len(values) > 1 else None
            rows.append(row)
    return rows


def box_iou(box: list[float], others: np.ndarray) -> np.ndarray:
    top_left = np.maximum(box[:2], others[:, :2])
    bottom_right = np.minimum(box[2:], others[:, 2:])
    intersection = np.prod(np.clip(bottom_right - top_left, 0, None), axis=1)
    area = (box[2] - box[0]) * (box[3] - box[1])
    other_areas = np.prod(others[:, 2:] - others[:, :2], axis=1)
    return intersection / np.maximum(area + other_areas - intersection, 1e-9)


def match_image(record: dict, iou_threshold: float, min_confidence: float = 0.0) -> tuple[np.ndarray, np.ndarray, int]:
    ground_truth = np.array(record["ground_truth"], dtype=float).reshape(-1, 4)
    predictions = sorted(
        (item for item in record["predictions"] if item["confidence"] >= min_confidence),
        key=lambda item: -item["confidence"],
    )
    matched = np.zeros(len(ground_truth), dtype=bool)
    hits = []
    for prediction in predictions:
        overlaps = (
            np.where(matched, 0.0, box_iou(np.array(prediction["box"]), ground_truth))
            if len(ground_truth)
            else np.zeros(0)
        )
        best = int(np.argmax(overlaps)) if len(overlaps) else -1
        hit = best >= 0 and overlaps[best] >= iou_threshold
        if hit:
            matched[best] = True
        hits.append(float(hit))
    return np.array([item["confidence"] for item in predictions]), np.array(hits), len(ground_truth)


def average_precision(confidences: np.ndarray, hits: np.ndarray, ground_truth_count: int) -> float:
    from ultralytics.utils.metrics import compute_ap

    if ground_truth_count == 0 or len(confidences) == 0:
        return 0.0
    ordered_hits = hits[np.argsort(-confidences, kind="stable")]
    true_positives = np.cumsum(ordered_hits)
    recall = true_positives / ground_truth_count
    precision = true_positives / np.arange(1, len(ordered_hits) + 1)
    return float(compute_ap(recall, precision)[0])


def pooled_ap(matches: list[tuple[np.ndarray, np.ndarray, int]]) -> float:
    return average_precision(
        np.concatenate([item[0] for item in matches]),
        np.concatenate([item[1] for item in matches]),
        sum(item[2] for item in matches),
    )


def paired_bootstrap(
    first: list[dict], second: list[dict], iou_threshold: float, resamples: int, random_state: int
) -> dict:
    second_by_name = {record["image"]: record for record in second}
    shared = [record for record in first if record["image"] in second_by_name]
    first_matches = [match_image(record, iou_threshold) for record in shared]
    second_matches = [match_image(second_by_name[record["image"]], iou_threshold) for record in shared]
    generator = np.random.default_rng(random_state)
    differences = []
    for _ in range(resamples):
        indices = generator.integers(0, len(shared), len(shared))
        differences.append(
            pooled_ap([second_matches[i] for i in indices]) - pooled_ap([first_matches[i] for i in indices])
        )
    first_ap, second_ap = pooled_ap(first_matches), pooled_ap(second_matches)
    low, high = np.percentile(differences, [2.5, 97.5])
    return {
        "images": len(shared),
        "first_map50": round(first_ap, 4),
        "second_map50": round(second_ap, 4),
        "difference": round(second_ap - first_ap, 4),
        "ci95_low": round(float(low), 4),
        "ci95_high": round(float(high), 4),
        "share_positive": round(float(np.mean(np.array(differences) > 0)), 4),
        "resamples": resamples,
        "random_state": random_state,
    }


def load_predictions(experiment: str, seed: int) -> list[dict] | None:
    path = results_root() / experiment / f"seed{seed}" / "predictions_test.json"
    return json.loads(path.read_text())["images"] if path.exists() else None


def per_image_f1(record: dict, confidence: float, iou_threshold: float) -> float:
    _, hits, ground_truth_count = match_image(record, iou_threshold, confidence)
    if ground_truth_count == 0 and len(hits) == 0:
        return 1.0
    return 2 * float(hits.sum()) / (len(hits) + ground_truth_count)


def quality_rows(config: dict) -> list[dict]:
    synthetic = config["synthetic"]
    sources = [("night", "test", None, ("raw", "clahe", "he", "gamma"))]
    sources += [
        ("day", level, level, ("raw", "clahe")) for level in (synthetic["reference_level"], *synthetic["levels"])
    ]
    rows = []
    for dataset, split_label, level, variants in sources:
        split = "test" if dataset == "night" else synthetic["source_split"]
        images = list_images(dataset_dir(dataset, config) / "images" / split)
        if not images:
            continue
        preprocessors = {name: get_preprocessor(name, config) for name in variants}
        scores = {name: [] for name in variants}
        for image_path in images:
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if level:
                image = darken_level(image, image_path.name, level, config)
            for name, preprocessor in preprocessors.items():
                scores[name].append(image_quality(preprocessor(image)))
        for name, items in scores.items():
            averages = {key: round(statistics.fmean(item[key] for item in items), 3) for key in items[0]}
            rows.append(
                {"dataset": dataset, "level": split_label, "preprocess": name, "images": len(images), **averages}
            )
    return rows


def timing_rows() -> list[dict]:
    rows = []
    for path in sorted((results_root() / "timing").glob("*.json")):
        content = json.loads(path.read_text())
        hardware = content["environment"]["gpu"] or content["environment"]["processor"]
        for item in content["measurements"]:
            rows.append(
                {
                    "label": content["label"],
                    "hardware": hardware,
                    "experiment": item["experiment"],
                    "preprocess": item["preprocess"],
                    "images": item["images_measured"],
                    "preprocess_ms": item["preprocess_ms"]["mean"],
                    "inference_ms": item["inference_ms"]["mean"],
                }
            )
    return rows


def style_axes(axes) -> None:
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(GRID_COLOR)
    axes.tick_params(colors=TEXT_SECONDARY, labelsize=9, length=0)
    axes.yaxis.grid(True, color=GRID_COLOR, linewidth=1)
    axes.set_axisbelow(True)


def bar_chart(summary: list[dict], output: Path) -> Path | None:
    import matplotlib.pyplot as plt

    rows = [row for row in summary if row["dataset"] == "night"]
    if not rows:
        return None
    positions = np.arange(len(rows))
    width = 0.34
    figure, axes = plt.subplots(figsize=(7.2, 3.8), dpi=200)
    for offset, metric, color in ((-width / 2, "map50", SERIES_COLORS[0]), (width / 2, "map50_95", SERIES_COLORS[1])):
        means = [row[f"{metric}_mean"] for row in rows]
        stds = [row[f"{metric}_std"] or 0.0 for row in rows]
        error_style = {"ecolor": TEXT_SECONDARY, "elinewidth": 1, "capsize": 3}
        bars = axes.bar(
            positions + offset, means, width - 0.04, color=color, label=METRICS[metric], yerr=stds, error_kw=error_style
        )
        for bar, mean, std in zip(bars, means, stds, strict=True):
            axes.text(
                bar.get_x() + bar.get_width() / 2,
                mean + std + 0.01,
                f"{mean:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=TEXT_PRIMARY,
            )
    style_axes(axes)
    labels = [f"{row['experiment']}\n{row['train_preprocess']}→{row['test_preprocess']}" for row in rows]
    axes.set_xticks(positions, labels, fontsize=8.5, color=TEXT_PRIMARY)
    axes.set_ylabel("Nilai di test set D1", color=TEXT_SECONDARY, fontsize=9)
    axes.set_ylim(0, min(1.0, max(row["map50_mean"] for row in rows) * 1.25 + 0.05))
    axes.legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=TEXT_PRIMARY)
    figure.tight_layout()
    figure.savefig(output)
    plt.close(figure)
    return output


def darkness_chart(summary: list[dict], config: dict, output: Path) -> Path | None:
    import matplotlib.pyplot as plt

    rows = [row for row in summary if row["dataset"] == "day"]
    if not rows:
        return None
    level_order = [config["synthetic"]["reference_level"], *config["synthetic"]["levels"]]
    figure, axes = plt.subplots(figsize=(6.4, 3.8), dpi=200)
    experiments = sorted({row["experiment"] for row in rows})
    for color, experiment in zip(SERIES_COLORS, experiments, strict=False):
        by_level = {row["level"]: row for row in rows if row["experiment"] == experiment}
        levels = [level for level in level_order if level in by_level]
        values = [by_level[level]["map50_mean"] for level in levels]
        first = by_level[levels[0]]
        label = f"{experiment} ({first['train_preprocess']}→{first['test_preprocess']})"
        axes.plot(
            levels,
            values,
            color=color,
            linewidth=2,
            marker="o",
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label=label,
        )
        axes.text(len(levels) - 1 + 0.08, values[-1], f"{values[-1]:.3f}", va="center", fontsize=8, color=TEXT_PRIMARY)
    style_axes(axes)
    axes.set_xlabel("Tingkat kegelapan (L0 = citra siang asli)", color=TEXT_SECONDARY, fontsize=9)
    axes.set_ylabel("mAP@0.5", color=TEXT_SECONDARY, fontsize=9)
    axes.set_ylim(bottom=0)
    axes.legend(frameon=False, fontsize=8.5, labelcolor=TEXT_PRIMARY)
    figure.tight_layout()
    figure.savefig(output)
    plt.close(figure)
    return output


def draw_boxes(axes, record: dict, confidence: float) -> None:
    from matplotlib.patches import Rectangle

    for x1, y1, x2, y2 in record["ground_truth"]:
        axes.add_patch(
            Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="white", linewidth=1.2, linestyle=(0, (3, 2)))
        )
    for item in record["predictions"]:
        if item["confidence"] < confidence:
            continue
        x1, y1, x2, y2 = item["box"]
        axes.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=SERIES_COLORS[0], linewidth=1.6))
        label_box = {"facecolor": SERIES_COLORS[0], "edgecolor": "none", "pad": 1}
        axes.text(x1, y1, f"{item['confidence']:.2f}", fontsize=6, color="white", va="bottom", bbox=label_box)


def select_qualitative_cases(
    first: list[dict], second: list[dict], confidence: float, iou_threshold: float
) -> list[dict]:
    second_by_name = {record["image"]: record for record in second}
    scored = []
    for record in first:
        if record["image"] not in second_by_name or not record["ground_truth"]:
            continue
        first_f1 = per_image_f1(record, confidence, iou_threshold)
        second_f1 = per_image_f1(second_by_name[record["image"]], confidence, iou_threshold)
        scored.append(
            {"image": record["image"], "first_f1": first_f1, "second_f1": second_f1, "delta": second_f1 - first_f1}
        )
    scored.sort(key=lambda item: item["delta"])
    failures = [dict(item, kind="CLAHE lebih buruk") for item in scored[:2]]
    improvements = [dict(item, kind="CLAHE lebih baik") for item in scored[2:][-4:][::-1]]
    return improvements + failures


def qualitative_grid(config: dict, output: Path) -> list[dict]:
    import matplotlib.pyplot as plt

    first_name, second_name = config["evaluation"]["bootstrap"]["pair"]
    seed = config["evaluation"]["bootstrap"]["seed_run"]
    first, second = load_predictions(first_name, seed), load_predictions(second_name, seed)
    if not first or not second:
        return []
    confidence = float(config["web"]["default_conf"])
    cases = select_qualitative_cases(
        first, second, confidence, float(config["evaluation"]["bootstrap"]["iou_threshold"])
    )
    records = {
        name: {record["image"]: record for record in items}
        for name, items in ((first_name, first), (second_name, second))
    }
    preprocessors = {
        name: get_preprocessor(config["experiments"][name]["test"], config) for name in (first_name, second_name)
    }
    test_dir = dataset_dir("night", config) / "images" / "test"
    figure, axes_grid = plt.subplots(len(cases), 2, figsize=(7.2, 3.0 * len(cases)), dpi=170, squeeze=False)
    for row_axes, case in zip(axes_grid, cases, strict=True):
        image = cv2.imread(str(test_dir / case["image"]), cv2.IMREAD_COLOR)
        for axes, name, score in zip(
            row_axes, (first_name, second_name), (case["first_f1"], case["second_f1"]), strict=True
        ):
            axes.imshow(cv2.cvtColor(preprocessors[name](image), cv2.COLOR_BGR2RGB))
            draw_boxes(axes, records[name][case["image"]], confidence)
            axes.set_title(
                f"{name} · F1 citra {score:.2f} · {case['kind']}", fontsize=8, color=TEXT_PRIMARY, loc="left"
            )
            axes.axis("off")
    figure.tight_layout()
    figure.savefig(output)
    plt.close(figure)
    return cases


def markdown_table(rows: list[dict], columns: dict[str, str]) -> str:
    lines = ["| " + " | ".join(columns.values()) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    lines += ["| " + " | ".join(str(row.get(key, "")) for key in columns) + " |" for row in rows]
    return "\n".join(lines)


def mean_std_text(row: dict, metric: str) -> str:
    std = row[f"{metric}_std"]
    return f"{row[f'{metric}_mean']:.3f}" + ("" if std is None else f" ± {std:.3f}")


def write_tables(summary: list[dict], extras: dict[str, list[dict]], bootstrap: dict | None, output: Path) -> Path:
    columns = {
        "experiment": "Eksperimen",
        "train_preprocess": "Train",
        "test_preprocess": "Test",
        "level": "Level",
        "n_seeds": "Seed",
        **METRICS,
    }
    formatted = [{**row, **{metric: mean_std_text(row, metric) for metric in METRICS}} for row in summary]
    lines = [
        "# Tabel hasil (dibuat otomatis oleh `python -m src.report`)",
        "",
        "## Ringkasan metrik (mean ± std antar seed)",
        "",
    ]
    lines += [markdown_table(formatted, columns), ""]
    titles = {
        "tuning": "Tuning CLAHE (validation set D1)",
        "quality": "Kualitas citra rata-rata",
        "timing": "Waktu per citra",
        "darkness": "Tingkat kegelapan",
    }
    for key, title in titles.items():
        if extras.get(key):
            lines += [f"## {title}", "", markdown_table(extras[key], {column: column for column in extras[key][0]}), ""]
    if bootstrap:
        lines += [
            "## Bootstrap selisih mAP@0.5 (E3 − E1, seed 0)",
            "",
            "```json",
            json.dumps(bootstrap, indent=2),
            "```",
            "",
        ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Rekap summary.csv, grafik, dan tabel laporan")
    parser.add_argument("--skip-quality", action="store_true")
    parser.add_argument("--report-dir", default=str(PROJECT_ROOT / "report"))
    args = parser.parse_args()
    config = load_experiments_config()
    root = results_root()
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    summary = build_summary(config)
    if not summary:
        raise SystemExit(f"belum ada metrics.json di {root}/<exp>/seed<k>/; jalankan eksperimen dulu")
    write_csv(root / "summary.csv", summary)
    print(f"summary.csv: {len(summary)} baris")

    extras = {
        "tuning": read_csv(root / "clahe_tuning.csv"),
        "darkness": read_csv(root / "darkness_levels.csv"),
        "timing": timing_rows(),
    }
    if extras["timing"]:
        write_csv(root / "timing.csv", extras["timing"])
    if not args.skip_quality:
        extras["quality"] = quality_rows(config)
        if extras["quality"]:
            write_csv(root / "image_quality.csv", extras["quality"])

    bootstrap = None
    pair = config["evaluation"]["bootstrap"]
    first, second = (load_predictions(name, pair["seed_run"]) for name in pair["pair"])
    if first and second:
        bootstrap = paired_bootstrap(first, second, pair["iou_threshold"], pair["resamples"], pair["random_state"])
        (root / "bootstrap_e1_e3.json").write_text(json.dumps(bootstrap, indent=2))
        print(f"bootstrap: {bootstrap}")

    for path in (
        bar_chart(summary, figures / "map_e1_e5.png"),
        darkness_chart(summary, config, figures / "map_vs_darkness.png"),
    ):
        if path:
            print(path)
    cases = qualitative_grid(config, figures / "qualitative_raw_vs_clahe.png")
    if cases:
        (root / "qualitative_selection.json").write_text(json.dumps(cases, indent=2))
    print(write_tables(summary, extras, bootstrap, Path(args.report_dir) / "tabel_hasil.md"))


if __name__ == "__main__":
    main()
