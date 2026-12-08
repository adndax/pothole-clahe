import argparse
import json
import shutil
from pathlib import Path

from src.config import PROJECT_ROOT, data_root, list_images
from src.data.labels import read_label_file, write_label_file

ROBOFLOW_SPLIT_NAMES = {"train": "train", "valid": "val", "test": "test"}


def convert_roboflow_yolo(source: Path, destination: Path) -> dict:
    report = {"source": str(source), "destination": str(destination), "splits": {}}
    for source_split, target_split in ROBOFLOW_SPLIT_NAMES.items():
        image_dir = source / source_split / "images"
        label_dir = source / source_split / "labels"
        counts = {
            "images_in": 0,
            "images_out": 0,
            "images_without_label": 0,
            "boxes_out": 0,
            "invalid_boxes_removed": 0,
            "malformed_lines_removed": 0,
        }
        for image_path in list_images(image_dir):
            counts["images_in"] += 1
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                counts["images_without_label"] += 1
                continue
            boxes, malformed_lines = read_label_file(label_path)
            valid_boxes = [box for box in boxes if box.is_valid()]
            counts["invalid_boxes_removed"] += len(boxes) - len(valid_boxes)
            counts["malformed_lines_removed"] += malformed_lines
            counts["boxes_out"] += len(valid_boxes)
            counts["images_out"] += 1
            target_image = destination / "images" / target_split / image_path.name
            target_image.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_path, target_image)
            write_label_file(destination / "labels" / target_split / f"{image_path.stem}.txt", valid_boxes)
        report["splits"][target_split] = counts
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Salin dataset siang Roboflow (YOLO) ke data/interim/day")
    parser.add_argument("--source", default=str(PROJECT_ROOT / "data" / "raw" / "day"))
    parser.add_argument("--destination", default=None)
    args = parser.parse_args()
    destination = Path(args.destination) if args.destination else data_root() / "day"
    if destination.exists():
        shutil.rmtree(destination)
    report = convert_roboflow_yolo(Path(args.source), destination)
    (destination / "conversion_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
