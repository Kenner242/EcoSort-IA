"""Importa las anotaciones compatibles del dataset TACO a YOLO Segmentation."""

import argparse
import csv
import io
import json
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
TACO_REVISION = "70479ad9adc3da971a8ae75ac97eb1026910eec7"
TACO_ANNOTATIONS_URL = (
    "https://raw.githubusercontent.com/pedropro/TACO/"
    f"{TACO_REVISION}/data/annotations.json"
)

# Only categories whose material or waste type is explicit in TACO are mapped.
TACO_TO_ECOSORT = {
    "Aluminium foil": 1,
    "Other plastic bottle": 0,
    "Clear plastic bottle": 0,
    "Glass bottle": 2,
    "Plastic bottle cap": 0,
    "Metal bottle cap": 1,
    "Broken glass": 2,
    "Food Can": 1,
    "Aerosol": 1,
    "Drink can": 1,
    "Toilet tube": 5,
    "Other carton": 5,
    "Egg carton": 5,
    "Corrugated carton": 5,
    "Pizza box": 5,
    "Paper cup": 3,
    "Disposable plastic cup": 0,
    "Foam cup": 0,
    "Glass cup": 2,
    "Other plastic cup": 0,
    "Food waste": 4,
    "Glass jar": 2,
    "Plastic lid": 0,
    "Metal lid": 1,
    "Other plastic": 0,
    "Magazine paper": 3,
    "Tissues": 3,
    "Wrapping paper": 3,
    "Normal paper": 3,
    "Paper bag": 3,
    "Plastic film": 0,
    "Six pack rings": 0,
    "Garbage bag": 0,
    "Other plastic wrapper": 0,
    "Single-use carrier bag": 0,
    "Polypropylene bag": 0,
    "Spread tub": 0,
    "Tupperware": 0,
    "Disposable food container": 0,
    "Foam food container": 0,
    "Other plastic container": 0,
    "Plastic glooves": 0,
    "Plastic utensils": 0,
    "Pop tab": 1,
    "Scrap metal": 1,
    "Plastic straw": 0,
    "Paper straw": 3,
    "Styrofoam piece": 0,
    "Cigarette": 6,
}
CLASS_NAMES = (
    "plastic",
    "metal",
    "glass",
    "paper",
    "organic",
    "cardboard",
    "trash",
)


def _polygon_to_yolo(segmentation, width, height):
    if not isinstance(segmentation, list) or len(segmentation) != 1:
        return None
    polygon = segmentation[0]
    if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
        return None
    try:
        coordinates = [float(value) for value in polygon]
    except (TypeError, ValueError):
        return None
    points = list(zip(coordinates[::2], coordinates[1::2]))
    if len(set(points)) < 3:
        return None
    if any(x < 0 or x > width or y < 0 or y > height for x, y in points):
        return None
    normalized = []
    for x, y in points:
        normalized.extend((x / width, y / height))
    return " ".join(f"{value:.6f}" for value in normalized)


def build_yolo_labels(annotation_data):
    """Return records only when every annotated object is safely mappable."""
    category_ids = {
        category["id"]: category["name"]
        for category in annotation_data.get("categories", [])
    }
    annotations_by_image = defaultdict(list)
    for annotation in annotation_data.get("annotations", []):
        annotations_by_image[annotation["image_id"]].append(annotation)

    records = []
    excluded = Counter()
    for image in annotation_data.get("images", []):
        if image.get("license") is not None:
            excluded["license_not_default_cc_by_4"] += 1
            continue
        image_annotations = annotations_by_image.get(image["id"], [])
        if not image_annotations:
            excluded["no_annotations"] += 1
            continue
        width, height = image.get("width", 0), image.get("height", 0)
        if not isinstance(width, (int, float)) or not isinstance(height, (int, float)):
            excluded["invalid_dimensions"] += 1
            continue
        if width <= 0 or height <= 0:
            excluded["invalid_dimensions"] += 1
            continue

        lines = []
        class_counts = Counter()
        reason = None
        for annotation in image_annotations:
            class_name = category_ids.get(annotation.get("category_id"))
            class_id = TACO_TO_ECOSORT.get(class_name)
            if class_id is None:
                reason = "unmapped_category"
                break
            polygon = _polygon_to_yolo(
                annotation.get("segmentation"), width, height
            )
            if polygon is None:
                reason = "unsupported_polygon"
                break
            lines.append(f"{class_id} {polygon}")
            class_counts[class_id] += 1
        if reason:
            excluded[reason] += 1
            continue
        records.append({
            "image": image,
            "label_text": "\n".join(lines) + "\n",
            "class_counts": class_counts,
        })
    return records, excluded


def load_annotations(annotation_path):
    annotation_path = Path(annotation_path)
    if not annotation_path.is_file():
        raise FileNotFoundError(f"No existe el JSON de TACO: {annotation_path}")
    try:
        return json.loads(annotation_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"No se pudo leer el JSON de TACO: {exc}") from exc


def download_annotations(destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        TACO_ANNOTATIONS_URL,
        headers={"User-Agent": "EcoSortAI-dataset-import/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            content = response.read()
        parsed = json.loads(content.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"No se pudieron descargar las anotaciones oficiales de TACO: {exc}") from exc
    destination.write_bytes(content)
    return parsed


def _download_image(url, destination):
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "EcoSortAI-dataset-import/1.0"},
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        content = response.read()
    with Image.open(io.BytesIO(content)) as image:
        image.verify()
        actual_width, actual_height = image.size
    return content, actual_width, actual_height


def import_records(records, image_dir, label_dir, manifest_path, dry_run=False):
    image_dir, label_dir, manifest_path = (
        Path(image_dir),
        Path(label_dir),
        Path(manifest_path),
    )
    if dry_run:
        return 0, []

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    existing_rows = {}
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                existing_rows[row["image_file"]] = row

    downloaded = 0
    failures = []
    for record in records:
        image = record["image"]
        image_id = image["id"]
        stem = f"taco_{image_id:04d}"
        image_path = image_dir / f"{stem}.jpg"
        label_path = label_dir / f"{stem}.txt"
        url = image.get("flickr_640_url") or image.get("flickr_url")
        if image_path.exists() or label_path.exists():
            if image_path.is_file() and label_path.is_file():
                if label_path.read_text(encoding="utf-8") != record["label_text"]:
                    failures.append(f"{stem}: etiqueta existente no coincide; no se sobrescribio")
                    continue
                existing_rows[image_path.name] = {
                    "image_file": image_path.name,
                    "image_id": str(image_id),
                    "source": "TACO",
                    "license": "CC BY 4.0 (licencia por defecto indicada por TACO)",
                    "source_url": image.get("flickr_url") or url,
                    "download_url": url,
                    "attribution": (
                        "TACO: Trash Annotations in Context (Proenca and Simoes, 2020); "
                        "see source_url"
                    ),
                }
                continue
            failures.append(f"{stem}: existe solo uno de los archivos; no se sobrescribio")
            continue

        if not url:
            failures.append(f"{stem}: TACO no proporciona URL de imagen")
            continue
        temporary_image = image_path.with_suffix(".jpg.part")
        temporary_label = label_path.with_suffix(".txt.part")
        try:
            content, actual_width, actual_height = _download_image(url, image_path)
            expected_ratio = image["width"] / image["height"]
            actual_ratio = actual_width / actual_height
            if abs(expected_ratio - actual_ratio) > 0.01:
                raise ValueError(
                    f"la proporcion de la imagen ({actual_width}x{actual_height}) "
                    "no coincide con las anotaciones fuente"
                )
            temporary_image.write_bytes(content)
            temporary_label.write_text(record["label_text"], encoding="utf-8")
            temporary_image.replace(image_path)
            temporary_label.replace(label_path)
            existing_rows[image_path.name] = {
                "image_file": image_path.name,
                "image_id": str(image_id),
                "source": "TACO",
                "license": "CC BY 4.0 (licencia por defecto indicada por TACO)",
                "source_url": image.get("flickr_url") or url,
                "download_url": url,
                "attribution": (
                    "TACO: Trash Annotations in Context (Proenca and Simoes, 2020); "
                    "see source_url"
                ),
            }
            downloaded += 1
            print(f"Descargada: {image_path.name}")
        except (OSError, ValueError, urllib.error.URLError) as exc:
            temporary_image.unlink(missing_ok=True)
            temporary_label.unlink(missing_ok=True)
            failures.append(f"{stem}: {exc}")

    fieldnames = (
        "image_file",
        "image_id",
        "source",
        "license",
        "source_url",
        "download_url",
        "attribution",
    )
    temporary_manifest = manifest_path.with_suffix(".csv.part")
    with temporary_manifest.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for key in sorted(existing_rows):
            writer.writerow(existing_rows[key])
    temporary_manifest.replace(manifest_path)
    return downloaded, failures


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Importa fotos y poligonos TACO compatibles con EcoSort"
    )
    parser.add_argument(
        "--annotations",
        help="JSON de TACO local; si se omite, descarga la version oficial fijada",
    )
    parser.add_argument("--dry-run", action="store_true", help="solo cuenta datos importables")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="limita descargas para una prueba; 0 importa todas las compatibles",
    )
    args = parser.parse_args(argv)
    if args.limit < 0:
        parser.error("--limit no puede ser negativo")

    raw_dir = ROOT / "dataset" / "raw"
    annotation_path = Path(args.annotations) if args.annotations else raw_dir / "taco_annotations.json"
    try:
        annotation_data = (
            load_annotations(annotation_path)
            if args.annotations or annotation_path.is_file()
            else download_annotations(annotation_path)
        )
        records, excluded = build_yolo_labels(annotation_data)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Fotos compatibles: {len(records)}")
    print("Instancias por ID:", dict(sorted(
        Counter(
            class_id
            for record in records
            for class_id, count in record["class_counts"].items()
            for _ in range(count)
        ).items()
    )))
    print("Exclusiones:", dict(sorted(excluded.items())))
    if args.dry_run:
        return 0
    if args.limit:
        records = records[:args.limit]

    downloaded, failures = import_records(
        records,
        raw_dir / "images",
        raw_dir / "labels",
        raw_dir / "taco_attribution.csv",
    )
    print(f"Fotos nuevas descargadas: {downloaded}")
    if failures:
        print(f"Fallos: {len(failures)}", file=sys.stderr)
        for failure in failures:
            print(f"ERROR: {failure}", file=sys.stderr)
        print("Vuelve a ejecutar el comando para reintentar los archivos fallidos.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
