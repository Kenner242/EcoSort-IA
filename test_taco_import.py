import csv

from PIL import Image

from scripts.import_taco import build_yolo_labels, import_records


def _annotation_data():
    return {
        "categories": [
            {"id": 4, "name": "Clear plastic bottle"},
            {"id": 25, "name": "Food waste"},
            {"id": 58, "name": "Unlabeled litter"},
        ],
        "images": [
            {
                "id": 1,
                "width": 200,
                "height": 100,
                "license": None,
                "flickr_url": "https://example.test/1.jpg",
                "flickr_640_url": "https://example.test/1_640.jpg",
            },
            {
                "id": 2,
                "width": 200,
                "height": 100,
                "license": None,
                "flickr_url": "https://example.test/2.jpg",
            },
            {
                "id": 3,
                "width": 200,
                "height": 100,
                "license": "ODBL",
                "flickr_url": "https://example.test/3.jpg",
            },
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 4,
                "segmentation": [[20, 10, 180, 10, 180, 90, 20, 90]],
            },
            {
                "id": 2,
                "image_id": 2,
                "category_id": 58,
                "segmentation": [[20, 10, 180, 10, 180, 90]],
            },
            {
                "id": 3,
                "image_id": 3,
                "category_id": 25,
                "segmentation": [[20, 10, 180, 10, 180, 90]],
            },
        ],
    }


def test_taco_conversion_only_keeps_explicit_classes_and_default_cc_by():
    records, excluded = build_yolo_labels(_annotation_data())

    assert len(records) == 1
    assert records[0]["label_text"] == (
        "0 0.100000 0.100000 0.900000 0.100000 "
        "0.900000 0.900000 0.100000 0.900000\n"
    )
    assert records[0]["class_counts"] == {0: 1}
    assert excluded == {
        "unmapped_category": 1,
        "license_not_default_cc_by_4": 1,
    }


def test_taco_conversion_excludes_instances_without_single_valid_polygon():
    data = _annotation_data()
    data["annotations"][0]["segmentation"] = [
        [20, 10, 180, 10, 180, 90],
        [30, 20, 40, 20, 40, 30],
    ]

    records, excluded = build_yolo_labels(data)

    assert records == []
    assert excluded == {
        "license_not_default_cc_by_4": 1,
        "unmapped_category": 1,
        "unsupported_polygon": 1,
    }


def test_taco_import_preserves_image_source_and_does_not_overwrite(monkeypatch, tmp_path):
    records, _ = build_yolo_labels(_annotation_data())
    image_dir = tmp_path / "images"
    label_dir = tmp_path / "labels"
    manifest = tmp_path / "taco_attribution.csv"
    image_dir.mkdir()
    output = tmp_path / "one.jpg"
    Image.new("RGB", (640, 320), color="white").save(output, format="JPEG")
    image_bytes = output.read_bytes()

    def fake_download(url, _destination):
        assert url == "https://example.test/1_640.jpg"
        return image_bytes, 640, 320

    monkeypatch.setattr("scripts.import_taco._download_image", fake_download)
    downloaded, failures = import_records(records, image_dir, label_dir, manifest)

    assert downloaded == 1
    assert failures == []
    assert (label_dir / "taco_0001.txt").read_text(encoding="utf-8").startswith("0 ")
    with manifest.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["license"].startswith("CC BY 4.0")
    assert rows[0]["source_url"] == "https://example.test/1.jpg"

    downloaded, failures = import_records(records, image_dir, label_dir, manifest)
    assert downloaded == 0
    assert failures == []

    manifest.unlink()
    downloaded, failures = import_records(records, image_dir, label_dir, manifest)
    assert downloaded == 0
    assert failures == []
    with manifest.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1
