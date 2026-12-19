"""
train.py - Entrenamiento de YOLOv8 para EcoSort AI.

Valida el dataset, entrena, evalúa, guarda training_log.txt con las métricas
y exporta automáticamente el mejor modelo a NCNN (para Raspberry Pi).

Ejemplo:
    python train.py --data data.yaml --model yolov8n.pt --epochs 100 --imgsz 640 --batch 16 --device 0

Ejemplo de data.yaml para 6 clases:
    # data.yaml
    path: /ruta/absoluta/a/dataset      # raíz del dataset
    train: images/train                 # relativo a 'path'
    val: images/val
    test: images/test                   # opcional
    names:
      0: plastic
      1: metal
      2: glass
      3: paper
      4: organic
      5: cardboard
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import yaml

from config import BASE_DIR, CLASSES, MODELS_DIR, RUNS_DIR

logger = logging.getLogger(__name__)


def validate_dataset(data_yaml_path, task="detect"):
    """Verifica el YAML y que train/val contengan pares imagen-etiqueta YOLO.

    Returns:
        dict: contenido del YAML. Lanza FileNotFoundError/ValueError si es inválido.
    """
    if task not in ("detect", "segment"):
        raise ValueError("task debe ser 'detect' o 'segment'")
    path = Path(data_yaml_path)
    if not path.is_file():
        raise FileNotFoundError(f"No existe el archivo de dataset: {path}")
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ValueError(f"YAML inválido en {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"{path} debe contener un diccionario YAML")
    missing = [k for k in ("train", "val", "names") if k not in data]
    if missing:
        raise ValueError(f"Faltan claves en {path}: {', '.join(missing)}")
    if not data["names"]:
        raise ValueError("La clave 'names' está vacía")

    names = data["names"]
    if isinstance(names, dict):
        name_values = [names[key] for key in sorted(names, key=lambda key: int(key))]
    elif isinstance(names, list):
        name_values = names
    else:
        raise ValueError("La clave 'names' debe ser una lista o un diccionario")
    if name_values != CLASSES:
        raise ValueError(
            f"Las clases de names no coinciden con CLASSES: {name_values} != {CLASSES}"
        )

    base = Path(data.get("path", path.parent))
    if not base.is_absolute():
        base = (path.parent / base).resolve()

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for split in ("train", "val"):
        split_path = Path(data[split])
        if not split_path.is_absolute():
            split_path = (base / split_path).resolve()
        if not split_path.is_dir():
            raise FileNotFoundError(f"No existe la carpeta {split}: {split_path}")

        labels_path = split_path
        if "images" in split_path.parts:
            labels_path = Path(*(
                "labels" if part == "images" else part
                for part in split_path.parts
            ))
        else:
            labels_path = split_path.parent / "labels" / split_path.name

        pair_count = 0
        polygon_count = 0
        for image_path in split_path.iterdir():
            if image_path.is_file() and image_path.suffix.lower() in image_extensions:
                label_path = labels_path / f"{image_path.stem}.txt"
                if label_path.is_file():
                    pair_count += 1
                    if task == "segment":
                        try:
                            polygon_count += validate_segmentation_labels(
                                label_path, len(name_values)
                            )
                        except (OSError, UnicodeDecodeError, ValueError) as exc:
                            raise ValueError(
                                f"Etiqueta de segmentación inválida ({label_path}): {exc}"
                            ) from exc
        if pair_count == 0:
            raise ValueError(
                f"La carpeta {split} no contiene pares imagen/etiqueta válidos: {split_path}"
            )
        if task == "segment" and polygon_count == 0:
            raise ValueError(
                f"El split {split} no contiene polígonos de segmentación válidos."
            )
    return data


def validate_segmentation_labels(label_path, class_count):
    """Valida polígonos YOLO y devuelve cuántas instancias válidas contiene."""
    instance_count = 0
    for line_number, line in enumerate(
        Path(label_path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
            raise ValueError(
                f"línea {line_number}: se requiere clase y al menos 3 pares x,y; "
                "las cajas YOLO no sirven para segmentar"
            )
        try:
            class_id = int(parts[0])
            coordinates = [float(value) for value in parts[1:]]
        except ValueError as exc:
            raise ValueError(f"línea {line_number}: valores numéricos inválidos") from exc
        if not 0 <= class_id < class_count:
            raise ValueError(f"línea {line_number}: clase fuera del rango del dataset")
        if not all(0.0 <= value <= 1.0 for value in coordinates):
            raise ValueError(f"línea {line_number}: coordenadas fuera de [0, 1]")
        if len(set(zip(coordinates[::2], coordinates[1::2]))) < 3:
            raise ValueError(f"línea {line_number}: se requieren 3 puntos distintos")
        instance_count += 1
    return instance_count


def resolve_device(device):
    """Devuelve un dispositivo válido; si se pide CUDA y no hay, cae a CPU."""
    device = str(device).strip().lower()
    if device in ("", "cpu"):
        return device or "cpu"
    try:
        import torch
        if not torch.cuda.is_available():
            logger.warning("CUDA no disponible; usando CPU.")
            return "cpu"
    except ImportError:
        return "cpu"
    return device


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Entrenamiento YOLOv8 - EcoSort AI")
    parser.add_argument("--data", default="data.yaml", help="ruta a data.yaml")
    parser.add_argument("--task", choices=("detect", "segment"), default="detect")
    parser.add_argument(
        "--model",
        default=None,
        help="modelo base; por defecto se elige yolov8n.pt o yolov8n-seg.pt según --task",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu", help="'cpu', '0', '0,1' ...")
    return parser.parse_args(argv)


def write_training_log(metrics, args, export_path, log_path):
    """Guarda las métricas finales en training_log.txt."""
    lines = [
        f"Fecha: {datetime.now().isoformat(timespec='seconds')}",
        f"Modelo base: {args.model}",
        f"Tarea: {args.task}",
        f"Dataset: {args.data}",
        f"Epochs: {args.epochs} | imgsz: {args.imgsz} | batch: {args.batch} | device: {args.device}",
        f"mAP50: {metrics.box.map50:.4f}",
        f"mAP50-95: {metrics.box.map:.4f}",
        f"Precision: {metrics.box.mp:.4f}",
        f"Recall: {metrics.box.mr:.4f}",
        f"Exportación NCNN: {export_path}",
    ]
    if args.task == "segment" and hasattr(metrics, "seg"):
        lines.extend([
            f"Mask mAP50: {metrics.seg.map50:.4f}",
            f"Mask mAP50-95: {metrics.seg.map:.4f}",
        ])
    Path(log_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)

    try:
        validate_dataset(args.data, task=args.task)
    except (FileNotFoundError, ValueError) as exc:
        logger.error(exc)
        return 1

    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error("ultralytics no instalado: pip install ultralytics")
        return 1

    args.device = resolve_device(args.device)
    if args.model is None:
        args.model = "yolov8n-seg.pt" if args.task == "segment" else "yolov8n.pt"

    try:
        model = YOLO(args.model)
        model.train(
            data=str(Path(args.data).resolve()),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            project=str(RUNS_DIR),
            name="ecosort-segment" if args.task == "segment" else "ecosort",
            exist_ok=True,
        )
        best_pt = Path(model.trainer.best)
        best_model = YOLO(str(best_pt))
        metrics = best_model.val(data=str(Path(args.data).resolve()), device=args.device)
    except Exception as exc:
        logger.error("Fallo durante el entrenamiento/validación: %s", exc)
        return 1

    # La aplicación prioriza best_seg.pt para inferencia con máscaras.
    export_path = None
    try:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        output_name = "best_seg.pt" if args.task == "segment" else "best.pt"
        (MODELS_DIR / output_name).write_bytes(best_pt.read_bytes())
        export_path = best_model.export(format="ncnn")  # para Raspberry Pi
        logger.info("Modelo NCNN exportado en: %s", export_path)
    except Exception as exc:
        logger.error("Fallo exportando a NCNN (el modelo .pt sí se guardó): %s", exc)

    try:
        write_training_log(metrics, args, export_path, BASE_DIR / "training_log.txt")
        logger.info("Métricas guardadas en training_log.txt")
    except Exception as exc:
        logger.error("No se pudo escribir training_log.txt: %s", exc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
