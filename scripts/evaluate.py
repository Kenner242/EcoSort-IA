"""Evalúa carpetas por clase y conserva el modo explícito de validación Ultralytics.

Uso habitual:
    python scripts/evaluate.py

Las imágenes deben estar en dataset/prueba/<clase>/<imagen>. Para evaluar otro
directorio o modelo, usa --dataset y --model. El modo antiguo de data.yaml sigue
disponible indicando explícitamente --data.
"""

import argparse
import csv
import json
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import CLASS_CONFIDENCE_THRESHOLDS, CLASS_METADATA, SPANISH_ALIASES

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
NO_DETECTION = "__sin_deteccion__"
UNKNOWN_CLASS = "__clase_no_catalogada__"


def _normalize_label(label):
    normalized = unicodedata.normalize("NFKD", str(label).strip().lower())
    without_accents = "".join(
        character for character in normalized
        if not unicodedata.combining(character)
    )
    return " ".join(without_accents.replace("_", " ").replace("-", " ").split())


def _resolve_class_key(label):
    normalized = _normalize_label(label)
    for class_name in CLASS_METADATA:
        if _normalize_label(class_name) == normalized:
            return class_name
    for alias, category in SPANISH_ALIASES.items():
        if _normalize_label(alias) == normalized:
            return category
    for class_name, metadata in CLASS_METADATA.items():
        if _normalize_label(metadata["label_es"]) == normalized:
            return class_name
    return None


def _display_label(class_key):
    if class_key == NO_DETECTION:
        return "Sin detección"
    if class_key == UNKNOWN_CLASS:
        return "Clase no catalogada"
    metadata = CLASS_METADATA.get(class_key)
    return metadata["label_es"] if metadata else "Clase no catalogada"


def collect_dataset_samples(dataset_path):
    """Recorre dataset/prueba/<clase>/<imagen> y valida las clases de las carpetas."""
    dataset_path = Path(dataset_path)
    if not dataset_path.is_dir():
        return []

    samples = []
    for class_folder in sorted(path for path in dataset_path.iterdir() if path.is_dir()):
        class_key = _resolve_class_key(class_folder.name)
        if class_key is None:
            raise ValueError(
                f"La carpeta de clase '{class_folder.name}' no existe en el catálogo "
                "de etiquetas."
            )
        for image_path in sorted(class_folder.rglob("*")):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append((image_path, class_key))
    return samples


def predict_image(model, image_path, confidence, image_size, device):
    """Devuelve la etiqueta de mayor confianza tras aplicar sus umbrales configurados."""
    try:
        results = model.predict(
            source=str(image_path),
            conf=confidence,
            imgsz=image_size,
            device=device,
            verbose=False,
            agnostic_nms=True,
        )
    except Exception as exc:
        raise RuntimeError(f"No se pudo analizar '{image_path}': {exc}") from exc
    if not results:
        return NO_DETECTION

    result = results[0]
    names = result.names
    best_label = NO_DETECTION
    best_confidence = -1.0
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return best_label

    for box in boxes:
        class_id = int(box.cls[0])
        try:
            label = str(names[class_id])
        except (IndexError, KeyError, TypeError):
            label = str(class_id)
        box_confidence = float(box.conf[0])
        class_threshold = CLASS_CONFIDENCE_THRESHOLDS.get(
            label.strip().lower(),
            0.0,
        )
        if box_confidence < max(confidence, class_threshold):
            continue
        if box_confidence > best_confidence:
            best_confidence = box_confidence
            best_label = _resolve_class_key(label) or UNKNOWN_CLASS
    return best_label


def _load_font(size):
    for font_name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _short_label(label, maximum=16):
    return label if len(label) <= maximum else label[:maximum - 1] + "…"


def save_confusion_matrix_image(labels, matrix, output_path):
    """Guarda la matriz como PNG con etiquetas españolas."""
    cell_width = max(52, min(120, 1500 // max(1, len(labels))))
    cell_height = 48
    left_margin, top_margin = 190, 145
    image = Image.new(
        "RGB",
        (
            left_margin + cell_width * len(labels) + 20,
            top_margin + cell_height * len(labels) + 20,
        ),
        "white",
    )
    draw = ImageDraw.Draw(image)
    title_font = _load_font(20)
    label_font = _load_font(12)
    value_font = _load_font(14)
    display_names = [_display_label(label) for label in labels]
    maximum_count = max(
        (value for row in matrix for value in row),
        default=0,
    ) or 1

    draw.text((left_margin, 18), "Matriz de confusión", fill="#173f32", font=title_font)
    draw.text((left_margin, 52), "Predicción", fill="#333333", font=label_font)
    draw.text((12, top_margin - 24), "Clase real", fill="#333333", font=label_font)
    for column, label in enumerate(display_names):
        x = left_margin + column * cell_width + 4
        draw.text(
            (x, top_margin - 22),
            _short_label(label, max(7, cell_width // 7)),
            fill="#333333",
            font=label_font,
        )

    for row_index, row_label in enumerate(display_names):
        y = top_margin + row_index * cell_height
        draw.text(
            (8, y + 15),
            _short_label(row_label, 25),
            fill="#333333",
            font=label_font,
        )
        for column_index, count in enumerate(matrix[row_index]):
            x = left_margin + column_index * cell_width
            intensity = count / maximum_count
            color = (
                (int(242 - 85 * intensity), int(250 - 25 * intensity), int(242 - 85 * intensity))
                if row_index == column_index
                else (255, int(248 - 100 * intensity), int(248 - 100 * intensity))
            )
            draw.rectangle(
                [x, y, x + cell_width, y + cell_height],
                fill=color,
                outline="#d6ded9",
            )
            if count:
                draw.text(
                    (x + 6, y + 15),
                    str(count),
                    fill="#222222",
                    font=value_font,
                )
    image.save(output_path)


def evaluate_dataset(model, samples, reports_path, confidence=0.4, image_size=640, device="cpu"):
    """Calcula exactitud por clase y matriz de confusión por imagen."""
    observations = []
    for image_path, true_class in samples:
        predicted_class = predict_image(
            model,
            image_path,
            confidence=confidence,
            image_size=image_size,
            device=device,
        )
        observations.append((true_class, predicted_class))

    true_classes = sorted({true for true, _ in observations})
    matrix_labels = sorted(
        {label for observation in observations for label in observation}
        | {NO_DETECTION},
        key=lambda label: _display_label(label).casefold(),
    )
    label_indexes = {label: index for index, label in enumerate(matrix_labels)}
    matrix = [[0 for _ in matrix_labels] for _ in matrix_labels]
    for true_class, predicted_class in observations:
        matrix[label_indexes[true_class]][label_indexes[predicted_class]] += 1

    per_class = []
    for true_class in true_classes:
        row = matrix[label_indexes[true_class]]
        total = sum(row)
        correct = row[label_indexes[true_class]]
        per_class.append({
            "clase": _display_label(true_class),
            "muestras": total,
            "aciertos": correct,
            "exactitud": round(correct / total, 4) if total else 0.0,
        })

    confusions = []
    for true_class in true_classes:
        for predicted_class in matrix_labels:
            count = matrix[label_indexes[true_class]][label_indexes[predicted_class]]
            if true_class != predicted_class and count:
                confusions.append({
                    "clase_real": _display_label(true_class),
                    "prediccion": _display_label(predicted_class),
                    "cantidad": count,
                })
    confusions.sort(key=lambda row: (-row["cantidad"], row["clase_real"], row["prediccion"]))

    total_samples = len(observations)
    correct_total = sum(row["aciertos"] for row in per_class)
    summary = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "metodo": (
            "Clasificación por imagen mediante la detección de mayor confianza; "
            "no mide IoU."
        ),
        "muestras": total_samples,
        "aciertos": correct_total,
        "exactitud_general": round(correct_total / total_samples, 4),
        "exactitud_por_clase": per_class,
        "confusiones_frecuentes": confusions,
    }

    reports_path = Path(reports_path)
    reports_path.mkdir(parents=True, exist_ok=True)
    (reports_path / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with (reports_path / "evaluation_per_class.csv").open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as report_file:
        writer = csv.DictWriter(
            report_file,
            fieldnames=["clase", "muestras", "aciertos", "exactitud"],
        )
        writer.writeheader()
        writer.writerows(per_class)
    with (reports_path / "evaluation_confusions.csv").open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as report_file:
        writer = csv.DictWriter(
            report_file,
            fieldnames=["clase_real", "prediccion", "cantidad"],
        )
        writer.writeheader()
        writer.writerows(confusions)
    with (reports_path / "evaluation_confusion_matrix.csv").open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as report_file:
        writer = csv.writer(report_file)
        writer.writerow(["Clase real"] + [_display_label(label) for label in matrix_labels])
        for label, row in zip(matrix_labels, matrix):
            writer.writerow([_display_label(label)] + row)
    save_confusion_matrix_image(
        matrix_labels,
        matrix,
        reports_path / "evaluation_confusion_matrix.png",
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluación del detector EcoSort AI")
    parser.add_argument(
        "--dataset",
        default=str(ROOT / "dataset" / "prueba"),
        help="Carpetas por clase con imágenes de prueba.",
    )
    parser.add_argument("--reports", default=str(ROOT / "reports"))
    parser.add_argument(
        "--data",
        default=None,
        help="Modo compatible: evalúa el split Ultralytics indicado en data.yaml.",
    )
    parser.add_argument("--model", default=str(ROOT / "models" / "best.pt"))
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--conf", type=float, default=0.40)
    args = parser.parse_args(argv)

    if args.data is None:
        try:
            samples = collect_dataset_samples(args.dataset)
        except ValueError as exc:
            print(f"ERROR en el conjunto de prueba: {exc}")
            return 1
        if not samples:
            print(
                f"El conjunto de prueba no existe o está vacío: {args.dataset}. "
                "No se calcularon métricas."
            )
            return 0
        if not 0.0 < args.conf <= 1.0:
            print("ERROR: la confianza debe estar entre 0 y 1.")
            return 1
        if args.imgsz < 32:
            print("ERROR: el tamaño de imagen debe ser de al menos 32 píxeles.")
            return 1
        if not Path(args.model).exists():
            print(f"ERROR: no existe el modelo {args.model}.")
            return 1
        try:
            from ultralytics import YOLO
            model = YOLO(args.model)
            summary = evaluate_dataset(
                model,
                samples,
                args.reports,
                confidence=args.conf,
                image_size=args.imgsz,
                device=args.device,
            )
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            print(f"ERROR durante la evaluación: {exc}")
            return 1

        print(f"\nImágenes evaluadas: {summary['muestras']}")
        print(summary["metodo"])
        print(f"Exactitud general: {summary['exactitud_general']:.4f}")
        print("Exactitud por clase:")
        for row in summary["exactitud_por_clase"]:
            print(
                f"  {row['clase']}: {row['exactitud']:.4f} "
                f"({row['aciertos']}/{row['muestras']})"
            )
        print("Confusiones más frecuentes:")
        if summary["confusiones_frecuentes"]:
            for row in summary["confusiones_frecuentes"][:10]:
                print(
                    f"  {row['clase_real']} → {row['prediccion']}: "
                    f"{row['cantidad']}"
                )
        else:
            print("  No se observaron confusiones.")
        print(f"Archivos guardados en: {args.reports}")
        return 0

    if not Path(args.model).exists():
        print(f"ERROR: no existe el modelo {args.model}. Entrena primero.")
        return 1
    if not Path(args.data).exists():
        print(f"ERROR: no existe el archivo {args.data}.")
        return 1

    try:
        from ultralytics import YOLO
        model = YOLO(args.model)
        metrics = model.val(data=args.data, split=args.split, imgsz=args.imgsz,
                            device=args.device, project=str(ROOT / "runs"), name="eval", exist_ok=True)
    except Exception as exc:
        print(f"ERROR durante la evaluación Ultralytics: {exc}")
        return 1

    names = metrics.names
    rows = []
    for i, cls_idx in enumerate(metrics.box.ap_class_index):
        rows.append({
            "class": CLASS_METADATA.get(
                str(names[int(cls_idx)]).strip().lower(),
                {"label_es": "Sin clasificar"},
            )["label_es"],
            "precision": round(float(metrics.box.p[i]), 4),
            "recall": round(float(metrics.box.r[i]), 4),
            "AP50": round(float(metrics.box.ap50[i]), 4),
            "AP50-95": round(float(metrics.box.ap[i]), 4),
        })
    summary = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "split": args.split,
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50-95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "per_class": rows,
    }

    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(reports / "eval_per_class.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "precision", "recall", "AP50", "AP50-95"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n=== Resultados en {args.split} ===")
    print(f"mAP50 {summary['mAP50']} | mAP50-95 {summary['mAP50-95']} | "
          f"Precisión {summary['precision']} | Exhaustividad {summary['recall']}")
    for r in rows:
        print(
            f"  {r['class']:<24} Precisión={r['precision']:.3f} "
            f"Exhaustividad={r['recall']:.3f} AP50={r['AP50']:.3f}"
        )
    print(f"\nResultados guardados en {reports}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
