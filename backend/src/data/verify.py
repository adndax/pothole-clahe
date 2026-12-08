import argparse
import sys
from collections import Counter
from pathlib import Path

from src.config import SPLITS, dataset_class_names, dataset_root, list_images, load_dataset_config
from src.data.labels import read_label_file


def verify_dataset(root: Path, class_names: dict[int, str]) -> dict:
    summary = {"root": str(root), "splits": {}, "duplicate_names": [], "problems": []}
    stems_by_split = {}
    for split in SPLITS:
        images = list_images(root / "images" / split)
        label_dir = root / "labels" / split
        labels = sorted(label_dir.glob("*.txt")) if label_dir.is_dir() else []
        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in labels}
        boxes_per_class = Counter()
        out_of_range, unknown_class, malformed = 0, 0, 0
        for label_path in labels:
            boxes, malformed_lines = read_label_file(label_path)
            malformed += malformed_lines
            for box in boxes:
                boxes_per_class[class_names.get(box.class_id, f"unknown_{box.class_id}")] += 1
                out_of_range += not box.is_valid()
                unknown_class += box.class_id not in class_names
        split_summary = {
            "images": len(images),
            "labels": len(labels),
            "images_without_label": len(image_stems - label_stems),
            "labels_without_image": len(label_stems - image_stems),
            "empty_labels": sum(1 for path in labels if not path.read_text().strip()),
            "boxes": dict(boxes_per_class),
            "boxes_out_of_range": out_of_range,
            "boxes_unknown_class": unknown_class,
            "malformed_lines": malformed,
        }
        summary["splits"][split] = split_summary
        stems_by_split[split] = image_stems
        if not images:
            summary["problems"].append(f"{split}: tidak ada citra")
        if split_summary["images"] != split_summary["labels"]:
            summary["problems"].append(f"{split}: jumlah citra {len(images)} != jumlah label {len(labels)}")
        for key in (
            "images_without_label",
            "labels_without_image",
            "boxes_out_of_range",
            "boxes_unknown_class",
            "malformed_lines",
        ):
            if split_summary[key]:
                summary["problems"].append(f"{split}: {key} = {split_summary[key]}")
    for first_index, first in enumerate(SPLITS):
        for second in SPLITS[first_index + 1 :]:
            for stem in sorted(stems_by_split[first] & stems_by_split[second]):
                summary["duplicate_names"].append(f"{first}/{second}: {stem}")
    if summary["duplicate_names"]:
        summary["problems"].append(f"{len(summary['duplicate_names'])} nama file muncul di lebih dari satu split")
    return summary


def print_summary(summary: dict) -> None:
    print(f"Dataset: {summary['root']}")
    print(f"{'split':<6} {'citra':>6} {'label':>6} {'box':>6} {'kosong':>7} {'di luar [0,1]':>14}  box per kelas")
    for split, values in summary["splits"].items():
        total_boxes = sum(values["boxes"].values())
        print(
            f"{split:<6} {values['images']:>6} {values['labels']:>6} {total_boxes:>6} "
            f"{values['empty_labels']:>7} {values['boxes_out_of_range']:>14}  {values['boxes']}"
        )
    print(f"Nama file duplikat antar split: {len(summary['duplicate_names'])}")
    if summary["problems"]:
        print("MASALAH:")
        for problem in summary["problems"]:
            print(f"  - {problem}")
    else:
        print("OK: jumlah citra = jumlah label di setiap split, semua koordinat di [0, 1].")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verifikasi dataset YOLO hasil konversi")
    parser.add_argument("--data", required=True, help="configs/night.yaml atau configs/day.yaml")
    args = parser.parse_args()
    dataset_config = load_dataset_config(args.data)
    summary = verify_dataset(dataset_root(dataset_config), dataset_class_names(dataset_config))
    print_summary(summary)
    sys.exit(1 if summary["problems"] else 0)


if __name__ == "__main__":
    main()
