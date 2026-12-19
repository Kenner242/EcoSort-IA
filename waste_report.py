"""Construye informes JSON de residuos a partir de las detecciones del modelo."""

import cv2
import numpy as np


CATEGORY_NAMES = {
    "plastic": "Plástico",
    "paper": "Papel y cartón",
    "cardboard": "Papel y cartón",
    "glass": "Vidrio",
    "metal": "Metal",
    "organic": "Orgánico",
    "electronic": "Electrónico",
    "hazardous": "Peligroso",
    "trash": "No identificado",
}

RECOMMENDATIONS = {
    "Plástico": "Vaciar y depositar en el contenedor de plásticos reciclables.",
    "Papel y cartón": "Depositar limpio y seco en el contenedor de papel y cartón.",
    "Vidrio": "Depositar en el contenedor de vidrio; proteger los fragmentos rotos.",
    "Metal": "Depositar en el contenedor de metales reciclables.",
    "Orgánico": "Separar para compostaje o depositar en el contenedor orgánico.",
    "Electrónico": "Llevar a un punto limpio o centro autorizado para residuos electrónicos.",
    "Peligroso": "No mezclar con otros residuos; llevar a un punto limpio o centro autorizado.",
    "No identificado": "Separar del reciclaje y consultar el servicio local de residuos.",
}

MIN_IMAGE_SIDE = 96
MIN_SHARPNESS = 12.0
MIN_BRIGHTNESS = 10.0
MAX_BRIGHTNESS = 245.0


def build_insufficient_report(warnings):
    """Crea un resultado válido cuando no se puede analizar la imagen."""
    return {
        "estado": "imagen_insuficiente",
        "resumen": "Imagen insuficiente para una detección confiable.",
        "objetos": [],
        "advertencias": list(warnings),
    }


def _overlap_ratio(first, second):
    """Calcula IoU entre dos cajas [x1, y1, x2, y2]."""
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def _quality_warnings(image):
    """Detecta limitaciones evidentes de tamaño, desenfoque o exposición."""
    warnings = []
    width, height = image.size
    if min(width, height) < MIN_IMAGE_SIDE:
        warnings.append("La resolución de la imagen es demasiado baja.")

    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if float(cv2.Laplacian(gray, cv2.CV_64F).var()) < MIN_SHARPNESS:
        warnings.append("La imagen está demasiado borrosa o carece de detalle.")

    brightness = float(np.mean(gray))
    if brightness < MIN_BRIGHTNESS or brightness > MAX_BRIGHTNESS:
        warnings.append("La iluminación de la imagen es insuficiente o está sobreexpuesta.")
    return warnings


def build_detection_report(
    image,
    detections,
    model_available=True,
    detector_mode=None,
    detector_source=None,
):
    """Devuelve el resultado con el esquema JSON requerido por la interfaz."""
    quality_warnings = _quality_warnings(image)
    objects = []
    for detection in detections:
        category = CATEGORY_NAMES.get(detection["category"])
        if category is None:
            continue
        objects.append({
            "etiqueta": detection["label_es"],
            "categoria": category,
            "confianza": round(float(detection["confidence"]), 4),
            "bbox": [int(round(value)) for value in detection["bbox"]],
            "recomendacion": RECOMMENDATIONS[category],
        })
    objects.sort(key=lambda item: item["confianza"], reverse=True)
    unique_objects = []
    for item in objects:
        if not any(_overlap_ratio(item["bbox"], kept["bbox"]) >= 0.85 for kept in unique_objects):
            unique_objects.append(item)
    objects = unique_objects

    if not model_available:
        return build_insufficient_report(["No hay un modelo de detección disponible."])

    if quality_warnings and not objects:
        return build_insufficient_report(quality_warnings)

    warnings = quality_warnings
    if not objects:
        warnings = warnings + ["No se identificaron residuos con suficiente confianza."]
        if detections:
            warnings.append("Se detectaron objetos, pero no fueron clasificados como residuos.")
        if detector_mode == "world":
            warnings.append(
                "Se está usando YOLO-World sin un modelo entrenado específico; "
                "los resultados pueden ser menos precisos."
            )
        elif detector_mode == "coco":
            warnings.append(
                "Se está usando el modelo general COCO; entrena EcoSort AI "
                "con residuos locales para mejorar la detección."
            )
        summary = "No se identificaron residuos en la imagen."
    elif len(objects) == 1:
        summary = "Se identificó 1 residuo."
    else:
        summary = f"Se identificaron {len(objects)} residuos."

    return {
        "estado": "deteccion_exitosa",
        "resumen": summary,
        "objetos": objects,
        "advertencias": warnings,
    }
