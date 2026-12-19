"""
prepare_dataset.py - Divide un dataset YOLO en train/val/test de forma reproducible.

Entrada (--source): carpeta con subcarpetas 'images/' y 'labels/' (formato YOLO
de cajas o polígonos de segmentación normalizados).
Salida: dataset/images/{train,val,test} y dataset/labels/{train,val,test},
más un reporte de la distribución de clases (para detectar desbalance).

Uso:
    python scripts/prepare_dataset.py --source dataset/raw --seed 42
"""

import argparse
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ROOT = Path(__file__).resolve().parent.parent
EXPECTED_CLASS_IDS = set(range(7))


def read_classes(label_path, allowed_classes=EXPECTED_CLASS_IDS):
    """Valida una etiqueta YOLO y devuelve el conjunto de clases presentes."""
    classes = set()
    lines = label_path.read_text(encoding="utf-8").splitlines()
    for line_number, line in enumerate(lines, start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5 and (len(parts) < 7 or (len(parts) - 1) % 2 != 0):
            raise ValueError(
                f"línea {line_number}: se espera una caja YOLO (5 columnas) "
                "o un polígono (clase y al menos 3 pares x,y)"
            )
        try:
            class_id = int(parts[0])
            coordinates = [float(value) for value in parts[1:]]
        except ValueError as exc:
            raise ValueError(f"línea {line_number}: valores numéricos inválidos") from exc
        if class_id not in allowed_classes:
            raise ValueError(f"línea {line_number}: clase inválida {class_id}")
        if not all(0.0 <= value <= 1.0 for value in coordinates):
            raise ValueError(f"línea {line_number}: coordenadas fuera de [0, 1]")
        if len(coordinates) == 4:
            if coordinates[2] <= 0 or coordinates[3] <= 0:
                raise ValueError(f"línea {line_number}: ancho o alto no positivos")
        elif len(set(zip(coordinates[::2], coordinates[1::2]))) < 3:
            raise ValueError(f"línea {line_number}: el polígono requiere 3 puntos distintos")
        classes.add(class_id)
    return classes


def collect_pairs(source):
    """Empareja imágenes con etiquetas válidas e informa pares omitidos."""
    images_dir, labels_dir = source / "images", source / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(f"Se esperan las carpetas {images_dir} y {labels_dir}")
    pairs = []
    ignored = []
    for img in sorted(images_dir.iterdir()):
        if img.suffix.lower() in IMAGE_EXTS:
            label = labels_dir / f"{img.stem}.txt"
            if not label.is_file():
                ignored.append(f"{img.name}: falta su archivo de etiquetas")
                continue
            try:
                read_classes(label)
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                ignored.append(f"{img.name}: etiqueta inválida ({exc})")
                continue
            pairs.append((img, label))
    for reason in ignored:
        print(f"AVISO: se omitió {reason}")
    return pairs


def split_pairs(pairs, train_ratio, val_ratio, seed):
    """Mezcla con semilla fija y reparte en train/val/test."""
    rng = random.Random(seed)
    shuffled = pairs[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Split reproducible de dataset YOLO")
    parser.add_argument("--source", default=str(ROOT / "dataset" / "raw"))
    parser.add_argument("--output", default=str(ROOT / "dataset"))
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if not 0 < args.train < 1 or not 0 < args.val < 1:
        print("ERROR: train y val deben ser proporciones mayores que 0 y menores que 1.")
        return 1
    if args.train + args.val >= 1.0:
        print("ERROR: train + val debe ser menor que 1.0 (el resto es test).")
        return 1
    try:
        pairs = collect_pairs(Path(args.source))
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}")
        return 1
    if len(pairs) < 10:
        print(f"ERROR: solo {len(pairs)} pares imagen/etiqueta; se necesitan al menos 10.")
        return 1

    splits = split_pairs(pairs, args.train, args.val, args.seed)
    out = Path(args.output)
    report = {
        "seed": args.seed,
        "ratios": {"train": args.train, "val": args.val, "test": 1 - args.train - args.val},
        "source_pairs": len(pairs),
        "splits": {},
    }
    for name, items in splits.items():
        img_dir, lbl_dir = out / "images" / name, out / "labels" / name
        for d in (img_dir, lbl_dir):
            if d.exists():
                shutil.rmtree(d)  # evita mezclar ejecuciones previas (data leakage)
            d.mkdir(parents=True)
        counts = Counter()
        for img, lbl in items:
            shutil.copy2(img, img_dir / img.name)
            shutil.copy2(lbl, lbl_dir / lbl.name)
            counts.update(read_classes(lbl))
        print(f"{name:<5}: {len(items):>5} imágenes | imágenes por clase: {dict(sorted(counts.items()))}")
        report["splits"][name] = {
            "images": len(items),
            "images_per_class": {str(class_id): counts[class_id] for class_id in sorted(counts)},
        }

    report_path = out / "split_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nSplit completado (seed={args.seed}). Salida: {out}")
    print(f"Reporte: {report_path}")
    print("Revisa que ninguna clase tenga muy pocas imágenes en val/test.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
