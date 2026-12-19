"""Utilidades de análisis fotográfico para EcoSort Feria."""

import io

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps

from config import POTENTIAL_WASTE_CLASSES, SEGMENTATION_MODEL_PATH
from detectar_camara import best_waste
from detector import draw_detections
from twin.fusion import BIN_FOR_CATEGORY, BIN_NAMES, CONF_MIN, decide

PHOTO_CATEGORIES = (
    ("plastic", "Plástico"),
    ("metal", "Metal"),
    ("glass", "Vidrio"),
    ("paper", "Papel"),
    ("cardboard", "Cartón"),
    ("organic", "Orgánico"),
    ("trash", "Basura general · Revisión"),
    ("electronic", "Electrónico · Revisión"),
    ("hazardous", "Peligroso · Revisión"),
)


def preparar_foto(raw_bytes):
    """Normaliza la foto en memoria a 640 px de ancho máximo y crea su pHash."""
    with Image.open(io.BytesIO(raw_bytes)) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    if image.width > 640:
        height = max(1, round(image.height * 640 / image.width))
        image = image.resize((640, height), Image.Resampling.LANCZOS)
    photo_hash = str(imagehash.phash(image))
    image_bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    return image, image_bgr, photo_hash


def cargar_detector_segmentacion():
    """Carga solo un modelo que tenga máscaras de segmentación de instancias."""
    from detector import WasteDetector

    detector = WasteDetector(str(SEGMENTATION_MODEL_PATH), mode="segment")
    if detector.model is None:
        raise RuntimeError(
            "No se pudo cargar un modelo de segmentación. Comprueba los pesos "
            "models/best_seg.pt o la conexión a internet para descargar "
            "yolov8n-seg.pt."
        )
    if not detector.supports_segmentation:
        raise RuntimeError(
            "El modelo cargado no admite segmentación; no se mostrará una "
            "detección de cajas como si fuera una máscara."
        )
    return detector


def detecciones_para_mostrar(detections):
    """Filtra residuos y candidatos genéricos para no destacar personas u objetos ajenos."""
    preview_detections = []
    for detection in detections:
        is_candidate = (
            detection.get("is_waste", False)
            or detection.get("label_en", "").strip().lower()
            in POTENTIAL_WASTE_CLASSES
        )
        if not is_candidate:
            continue
        preview_detection = dict(detection)
        if not preview_detection.get("is_waste", False):
            preview_detection["label_es"] = (
                f"Sin clasificar · {preview_detection['label_es']}"
            )
        preview_detections.append(preview_detection)
    return preview_detections


def anotar_candidatos_segmentados(image_bgr, detections):
    """Anota residuos y candidatos genéricos sin atribuirles material."""
    return draw_detections(
        image_bgr,
        detecciones_para_mostrar(detections),
    )


def recomendar_deteccion(detections):
    """Devuelve un destino solo cuando la detección supera CONF_MIN."""
    detection = best_waste(detections)
    if detection is None or float(detection.get("confidence", 0.0)) < CONF_MIN:
        return None

    category = str(detection["category"])
    decision = decide(category, float(detection["confidence"]), None)
    container_name = BIN_NAMES[decision.bin]
    if decision.action == "depositar" and category != "trash":
        rationale = (
            f"El modelo clasificó el objeto como {detection['label_es']}; "
            f"esa categoría se separa en {container_name}."
        )
    else:
        rationale = decision.reason
    return {
        "label": detection["label_es"],
        "category": category,
        "category_es": detection["category_es"],
        "confidence": float(detection["confidence"]),
        "bin_key": decision.bin,
        "container": container_name,
        "rationale": rationale,
        "manual": False,
    }


def recomendacion_manual(category):
    """Construye la ruta seleccionada por la persona, nunca atribuida a la IA."""
    labels = dict(PHOTO_CATEGORIES)
    bin_key = BIN_FOR_CATEGORY.get(category, "revision")
    return {
        "label": labels.get(category, "Residuo"),
        "category": category,
        "category_es": labels.get(category, "Sin clasificar"),
        "confidence": 0.0,
        "bin_key": bin_key,
        "container": BIN_NAMES[bin_key],
        "rationale": "Categoría elegida por la persona; la cámara no la confirmó.",
        "manual": True,
    }
