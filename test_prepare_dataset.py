import json
from pathlib import Path

import pytest

from scripts.prepare_dataset import collect_pairs, main, read_classes
from train import validate_dataset


def _make_dataset(tmp_path, count=12):
    source = tmp_path / "raw"
    images = source / "images"
    labels = source / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for index in range(count):
        (images / f"sample{index}.jpg").write_bytes(b"image")
        (labels / f"sample{index}.txt").write_text(
            "0 0.5 0.5 0.2 0.3\n",
            encoding="utf-8",
        )
    return source


def test_read_classes_rejects_malformed_yolo_label(tmp_path):
    label = tmp_path / "bad.txt"
    label.write_text("0 0.5 0.5 1.2 0.3\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"coordenadas"):
        read_classes(label)


def test_read_classes_accepts_valid_segmentation_polygon(tmp_path):
    label = tmp_path / "polygon.txt"
    label.write_text("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n", encoding="utf-8")

    assert read_classes(label) == {0}


def test_read_classes_accepts_empty_background_annotation(tmp_path):
    label = tmp_path / "background.txt"
    label.write_text("", encoding="utf-8")

    assert read_classes(label) == set()


def test_collect_pairs_omits_missing_or_invalid_labels(tmp_path):
    source = _make_dataset(tmp_path, count=2)
    (source / "labels" / "sample1.txt").write_text("not a yolo label\n", encoding="utf-8")

    pairs = collect_pairs(source)

    assert len(pairs) == 1
    assert pairs[0][0].name == "sample0.jpg"


def test_prepare_dataset_creates_splits_and_report(tmp_path):
    source = _make_dataset(tmp_path, count=20)
    output = tmp_path / "dataset"

    exit_code = main([
        "--source", str(source),
        "--output", str(output),
        "--train", "0.70",
        "--val", "0.15",
        "--seed", "42",
    ])

    assert exit_code == 0
    assert len(list((output / "images" / "train").glob("*"))) == 14
    assert len(list((output / "images" / "val").glob("*"))) == 3
    assert len(list((output / "images" / "test").glob("*"))) == 3

    report = json.loads((output / "split_report.json").read_text(encoding="utf-8"))
    assert report["seed"] == 42
    assert report["source_pairs"] == 20
    assert sum(split["images"] for split in report["splits"].values()) == 20


def test_prepare_dataset_rejects_invalid_ratio(tmp_path):
    source = _make_dataset(tmp_path)

    assert main(["--source", str(source), "--train", "0.8", "--val", "0.3"]) == 1


def test_validate_dataset_rejects_missing_split_images(tmp_path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        "\n".join([
            f"path: {tmp_path}",
            "train: images/train",
            "val: images/val",
            "names:",
            "  0: plastic",
            "  1: metal",
            "  2: glass",
            "  3: paper",
            "  4: organic",
            "  5: cardboard",
            "  6: trash",
        ]),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="No existe la carpeta train"):
        validate_dataset(data_yaml)


def test_validate_dataset_accepts_matching_train_and_val(tmp_path):
    for split in ("train", "val"):
        image_dir = tmp_path / "images" / split
        label_dir = tmp_path / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        (image_dir / "sample.jpg").write_bytes(b"image")
        (label_dir / "sample.txt").write_text(
            "0 0.5 0.5 0.2 0.3\n",
            encoding="utf-8",
        )

    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        "\n".join([
            f"path: {tmp_path}",
            "train: images/train",
            "val: images/val",
            "names:",
            "  0: plastic",
            "  1: metal",
            "  2: glass",
            "  3: paper",
            "  4: organic",
            "  5: cardboard",
            "  6: trash",
        ]),
        encoding="utf-8",
    )

    data = validate_dataset(data_yaml)

    assert data["train"] == "images/train"


def test_validate_dataset_requires_polygons_for_segmentation(tmp_path):
    for split in ("train", "val"):
        image_dir = tmp_path / "images" / split
        label_dir = tmp_path / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        (image_dir / "sample.jpg").write_bytes(b"image")
        (label_dir / "sample.txt").write_text(
            "0 0.5 0.5 0.2 0.3\n",
            encoding="utf-8",
        )

    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        "\n".join([
            f"path: {tmp_path}",
            "train: images/train",
            "val: images/val",
            "names:",
            "  0: plastic",
            "  1: metal",
            "  2: glass",
            "  3: paper",
            "  4: organic",
            "  5: cardboard",
            "  6: trash",
        ]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="las cajas YOLO no sirven"):
        validate_dataset(data_yaml, task="segment")

    polygon_label = "0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n"
    for split in ("train", "val"):
        (tmp_path / "labels" / split / "sample.txt").write_text(
            polygon_label,
            encoding="utf-8",
        )
    assert validate_dataset(data_yaml, task="segment")["train"] == "images/train"
