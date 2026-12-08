import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image

from src.config import PROJECT_ROOT, SPLITS, data_root, list_images, load_experiments_config, resolve_project_path
from src.data.labels import read_label_file, write_label_file

SOURCE_SPLITS = ("train", "valid", "test")


def mean_luminance(image_path: Path) -> float:
    return float(cv2.cvtColor(cv2.imread(str(image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY).mean())


def group_by_phash(hashes: list[np.ndarray], max_distance: int) -> list[int]:
    bits = np.array(hashes, dtype=bool)
    parent = list(range(len(bits)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for index in range(len(bits)):
        distances = (bits[index + 1 :] != bits[index]).sum(axis=1)
        for offset in np.flatnonzero(distances <= max_distance):
            parent[find(index + 1 + int(offset))] = find(index)
    return [find(index) for index in range(len(bits))]


def assign_groups(group_ids: list[int], ratios: dict[str, float], seed: int) -> list[str]:
    members: dict[int, list[int]] = {}
    for index, group in enumerate(group_ids):
        members.setdefault(group, []).append(index)
    groups = list(members.values())
    order = np.random.default_rng(seed).permutation(len(groups))
    groups = sorted((groups[i] for i in order), key=len, reverse=True)
    total = len(group_ids)
    counts = dict.fromkeys(ratios, 0)
    assignment = [""] * total
    for group in groups:
        split = max(ratios, key=lambda name: ratios[name] * total - counts[name])
        counts[split] += len(group)
        for index in group:
            assignment[index] = split
    return assignment


def collect_candidates(source: Path, max_luminance: float) -> tuple[list[dict], dict]:
    candidates = []
    removed = Counter()
    for source_split in SOURCE_SPLITS:
        for image_path in list_images(source / source_split / "images"):
            label_path = source / source_split / "labels" / f"{image_path.stem}.txt"
            if not label_path.exists():
                removed["without_label"] += 1
                continue
            luminance = mean_luminance(image_path)
            if luminance > max_luminance:
                removed["too_bright"] += 1
                continue
            boxes, malformed = read_label_file(label_path)
            valid_boxes = [box for box in boxes if box.is_valid()]
            removed["invalid_boxes"] += len(boxes) - len(valid_boxes)
            removed["malformed_lines"] += malformed
            candidates.append(
                {
                    "image": image_path,
                    "boxes": valid_boxes,
                    "source_split": source_split,
                    "mean_luminance": round(luminance, 2),
                    "phash": np.array(imagehash.phash(Image.open(image_path)).hash, dtype=bool).ravel(),
                }
            )
    return candidates, dict(removed)


def write_split_files(candidates: list[dict], assignment: list[str], destination: Path, origin: str) -> dict:
    listing = {split: [] for split in SPLITS}
    for candidate, split in zip(candidates, assignment, strict=True):
        image_path = candidate["image"]
        target = destination / "images" / split / image_path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_path, target)
        write_label_file(destination / "labels" / split / f"{image_path.stem}.txt", candidate["boxes"])
        listing[split].append(
            {
                "file": image_path.name,
                "origin": origin,
                "source_split": candidate["source_split"],
                "mean_luminance": candidate["mean_luminance"],
                "boxes": len(candidate["boxes"]),
            }
        )
    return listing


def copy_web_examples(listing: list[dict], source_dir: Path, target_dir: Path, count: int) -> list[str]:
    with_boxes = sorted((item for item in listing if item["boxes"]), key=lambda item: item["mean_luminance"])
    positions = np.linspace(0, len(with_boxes) - 1, count).round().astype(int)
    chosen = [with_boxes[position]["file"] for position in positions]
    shutil.rmtree(target_dir, ignore_errors=True)
    target_dir.mkdir(parents=True)
    for name in chosen:
        shutil.copy2(source_dir / name, target_dir / name)
    return chosen


def prepare(config: dict) -> dict:
    settings = config["night_preparation"]
    source = resolve_project_path(settings["source"])
    destination = data_root() / "night"
    candidates, removed = collect_candidates(source, float(settings["max_mean_luminance"]))
    names = [candidate["image"].name for candidate in candidates]
    if len(set(names)) != len(names):
        raise ValueError("nama file citra tidak unik lintas split sumber")
    group_ids = group_by_phash([candidate["phash"] for candidate in candidates], int(settings["phash_max_distance"]))
    assignment = assign_groups(group_ids, settings["split_ratios"], int(settings["seed"]))

    shutil.rmtree(destination, ignore_errors=True)
    listing = write_split_files(candidates, assignment, destination, settings["origin"])
    examples = copy_web_examples(
        listing["test"],
        destination / "images" / "test",
        PROJECT_ROOT / "api" / "examples",
        int(settings["web_examples"]),
    )
    group_sizes = Counter(group_ids).values()
    report = {
        "source": str(source),
        "settings": settings,
        "images_in_source": sum(len(list_images(source / split / "images")) for split in SOURCE_SPLITS),
        "removed": removed,
        "images_kept": len(candidates),
        "phash_groups": len(group_sizes),
        "largest_group": max(group_sizes),
        "split_images": {split: len(items) for split, items in listing.items()},
        "split_boxes": {split: sum(item["boxes"] for item in items) for split, items in listing.items()},
        "web_examples": examples,
    }
    (destination / "splits.json").write_text(json.dumps({"report": report, "splits": listing}, indent=2))
    return report


def main() -> None:
    argparse.ArgumentParser(
        description="Filter low-light, bersihkan label, dan split ulang D1b berbasis phash"
    ).parse_args()
    print(json.dumps(prepare(load_experiments_config()), indent=2))


if __name__ == "__main__":
    main()
