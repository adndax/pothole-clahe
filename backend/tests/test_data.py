import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.config import PROJECT_ROOT, SPLITS, list_images
from src.data.build_variants import ensure_variant
from src.data.convert import convert_roboflow_yolo
from src.data.labels import Box, parse_label_lines
from src.data.prepare_night import assign_groups, group_by_phash
from src.data.verify import verify_dataset

NAMES = {0: "pothole"}


def write_split(root: Path, split: str, stems: list[str], label_text: str = "0 0.5 0.5 0.2 0.2\n") -> None:
    (root / "images" / split).mkdir(parents=True, exist_ok=True)
    (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    for index, stem in enumerate(stems):
        image = np.full((48, 64, 3), 40 + index * 30, dtype=np.uint8)
        cv2.imwrite(str(root / "images" / split / f"{stem}.jpg"), image)
        (root / "labels" / split / f"{stem}.txt").write_text(label_text)


@pytest.fixture
def tiny_dataset(tmp_path, monkeypatch) -> Path:
    data_root = tmp_path / "interim"
    for split in SPLITS:
        write_split(data_root / "day", split, [f"{split}_a", f"{split}_b"])
    monkeypatch.setenv("POTHOLE_DATA_ROOT", str(data_root))
    monkeypatch.setenv("POTHOLE_PROCESSED_ROOT", str(tmp_path / "processed"))
    return data_root / "day"


def test_box_validation_rejects_out_of_range_and_zero_size():
    assert Box(0, 0.5, 0.5, 0.2, 0.2).is_valid()
    assert not Box(0, 0.5, 0.5, 0.0, 0.2).is_valid()
    assert not Box(0, 1.2, 0.5, 0.1, 0.1).is_valid()
    assert not Box(0, 0.95, 0.5, 0.2, 0.1).is_valid()


def test_parse_label_lines_counts_malformed_lines():
    boxes, malformed = parse_label_lines("0 0.5 0.5 0.1 0.1\n0 0.5 0.5\n\nx 1 1 1 1\n0 0.2 0.2 0.1 0.1")
    assert len(boxes) == 2
    assert malformed == 2


def test_verify_reports_clean_dataset(tiny_dataset):
    summary = verify_dataset(tiny_dataset, NAMES)
    assert summary["problems"] == []
    assert all(values["images"] == values["labels"] == 2 for values in summary["splits"].values())


def test_verify_flags_duplicates_missing_labels_and_bad_boxes(tiny_dataset):
    write_split(tiny_dataset, "test", ["train_a"])
    (tiny_dataset / "labels" / "val" / "val_a.txt").unlink()
    (tiny_dataset / "labels" / "train" / "train_b.txt").write_text("0 1.5 0.5 0.2 0.2\n")
    problems = " ".join(verify_dataset(tiny_dataset, NAMES)["problems"])
    assert "lebih dari satu split" in problems
    assert "val: jumlah citra" in problems
    assert "boxes_out_of_range" in problems


def test_convert_renames_valid_split_and_drops_broken_boxes(tmp_path):
    source = tmp_path / "raw"
    for split in ("train", "valid", "test"):
        write_split(source / split, "", [f"{split}_x"], "0 0.5 0.5 0.2 0.2\n0 0.6 0.5 0.0 0.1\n")
        (source / split / "images" / "orphan.jpg").write_bytes(
            (source / split / "images" / f"{split}_x.jpg").read_bytes()
        )
    report = convert_roboflow_yolo(source, tmp_path / "out")
    assert set(report["splits"]) == {"train", "val", "test"}
    assert report["splits"]["val"]["images_without_label"] == 1
    assert report["splits"]["val"]["invalid_boxes_removed"] == 1
    assert (tmp_path / "out" / "labels" / "val" / "valid_x.txt").read_text().count("\n") == 1


def test_build_variants_keeps_labels_unchanged(tiny_dataset):
    data_yaml = ensure_variant("day", "clahe")
    variant_root = Path(yaml.safe_load(data_yaml.read_text())["path"])
    for split in SPLITS:
        originals = sorted((tiny_dataset / "labels" / split).glob("*.txt"))
        copies = sorted((variant_root / "labels" / split).glob("*.txt"))
        assert [path.name for path in originals] == [path.name for path in copies]
        assert all(original.read_bytes() == copy.read_bytes() for original, copy in zip(originals, copies, strict=True))
        assert len(list_images(variant_root / "images" / split)) == 2
    manifest = json.loads((variant_root / "variant.json").read_text())
    assert manifest["variant_tag"].startswith("clahe_c")


def test_raw_variant_points_to_original_files(tiny_dataset):
    data_yaml = ensure_variant("day", "raw")
    assert Path(yaml.safe_load(data_yaml.read_text())["path"]) == tiny_dataset


def test_synthetic_level_only_darkens_test_split(tiny_dataset):
    data_yaml = ensure_variant("day", "raw", level="L3")
    content = yaml.safe_load(data_yaml.read_text())
    variant_root = Path(content["path"])
    assert content["test"] == "images/test"
    assert not (variant_root / "images" / "train").exists()
    darkened = cv2.imread(str(list_images(variant_root / "images" / "test")[1]))
    original = cv2.imread(str(list_images(tiny_dataset / "images" / "test")[1]))
    assert darkened.mean() < original.mean()


@pytest.mark.parametrize("dataset", ["day", "night"])
def test_no_filename_shared_between_splits(dataset):
    root = PROJECT_ROOT / "data" / "interim" / dataset
    if not (root / "images").is_dir():
        pytest.skip(f"data/interim/{dataset} belum disiapkan")
    stems = {split: {path.stem for path in list_images(root / "images" / split)} for split in SPLITS}
    assert not stems["train"] & stems["val"]
    assert not stems["train"] & stems["test"]
    assert not stems["val"] & stems["test"]


def test_phash_groups_keep_near_duplicates_together():
    base = np.zeros(64, dtype=bool)
    near = base.copy()
    near[:5] = True
    far = ~base
    groups = group_by_phash([base, near, far, far.copy()], max_distance=8)
    assert groups[0] == groups[1]
    assert groups[2] == groups[3]
    assert groups[0] != groups[2]


def test_group_assignment_hits_ratios_without_splitting_groups():
    group_ids = [index // 3 for index in range(300)]
    assignment = assign_groups(group_ids, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=0)
    counts = {split: assignment.count(split) for split in ("train", "val", "test")}
    assert abs(counts["train"] - 210) <= 3 and abs(counts["test"] - 45) <= 3
    for group in set(group_ids):
        assert len({assignment[i] for i, g in enumerate(group_ids) if g == group}) == 1
