"""
detector.py - Detección de objetos y residuos con YOLOv8 / YOLO-World, todo en español.

WasteDetector elige automáticamente el mejor modelo disponible:
  1) "trained": models/best.pt (entrenado con tus residuos)  -> más preciso
  2) "world"  : YOLO-World, vocabulario abierto de ~45 residuos y objetos
  3) "coco"   : modelo general de 80 objetos (siempre disponible)
Cada detección trae nombre en español, categoría de residuo y si cuenta como residuo.
"""

import logging
import os
import zlib
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import (
    CLASS_CONFIDENCE_THRESHOLDS,
    DETECTION_MODE,
    FALLBACK_MODEL,
    FALLBACK_FAST_MODEL,
    MODE_THRESHOLDS,
    MODEL_PATH,
    POINTS_SYSTEM,
    POINTS_THRESHOLD,
    SEGMENTATION_FALLBACK_MODEL,
    SEGMENTATION_MODEL_PATH,
    WORLD_MODEL,
    WORLD_VOCAB,
    resolve_class_metadata,
)

logger = logging.getLogger(__name__)

try:
    import torch
except ImportError:
    torch = None

MODE_DESCRIPTIONS = {
    "trained": "Modelo entrenado en residuos",
    "segment": "Modelo de segmentación general YOLO",
    "world": "Vocabulario abierto (YOLO-World)",
    "coco": "Modelo general (80 objetos comunes)",
    "fast": "Modelo rápido de detección COCO",
}

# Colores de las cajas (RGB) según la categoría
COLOR_WASTE = (46, 160, 67)
COLOR_ELECTRONIC = (230, 140, 20)
COLOR_NONE = (130, 130, 130)


@lru_cache(maxsize=8)
def _load_font(size):
    """Carga una fuente TrueType con soporte de tildes y ñ; si no hay, usa la básica."""
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _detection_color(det):
    class_name = str(det.get("label_en", "")).strip().lower()
    if not class_name:
        category = det.get("category", "none")
        return (
            COLOR_ELECTRONIC if category == "electronic"
            else COLOR_WASTE if det.get("is_waste", False)
            else COLOR_NONE
        )
    hue = zlib.crc32(class_name.encode("utf-8")) % 180
    color = cv2.cvtColor(
        np.uint8([[[hue, 210, 230]]]),
        cv2.COLOR_HSV2RGB,
    )[0, 0]
    return tuple(int(channel) for channel in color)


def _detection_polygon(det):
    polygon = det.get("polygon")
    if polygon is None:
        polygon = det.get("segmentation")
    if polygon is None:
        return None
    points = np.asarray(polygon, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        return None
    return points


def draw_detections(image_bgr, detections, show_labels=True):
    """Dibuja máscaras semitransparentes o cajas, con etiquetas en español."""
    image_bgr = image_bgr.copy()
    height, width = image_bgr.shape[:2]
    for det in detections:
        polygon = _detection_polygon(det)
        if polygon is not None:
            polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
            polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)
            points = np.rint(polygon).astype(np.int32)
            color_rgb = _detection_color(det)
            color_bgr = tuple(reversed(color_rgb))
            overlay = image_bgr.copy()
            cv2.fillPoly(overlay, [points], color_bgr)
            image_bgr = cv2.addWeighted(overlay, 0.40, image_bgr, 0.60, 0)
            cv2.polylines(
                image_bgr,
                [points],
                isClosed=True,
                color=color_bgr,
                thickness=2,
                lineType=cv2.LINE_AA,
            )

    if not show_labels:
        for det in detections:
            if _detection_polygon(det) is not None:
                continue
            x1, y1, x2, y2 = (
                int(round(value))
                for value in det["bbox"]
            )
            x1 = min(max(0, x1), width - 1)
            y1 = min(max(0, y1), height - 1)
            x2 = min(max(0, x2), width - 1)
            y2 = min(max(0, y2), height - 1)
            cv2.rectangle(
                image_bgr,
                (x1, y1),
                (x2, y2),
                tuple(reversed(_detection_color(det))),
                thickness=max(2, width // 300),
            )
        return image_bgr

    pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = _load_font(max(14, min(22, pil.width // 40)))
    thickness = max(2, pil.width // 300)
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color = _detection_color(det)
        polygon = _detection_polygon(det)
        box_left = min(max(0, int(round(x1))), width - 1)
        box_top = min(max(0, int(round(y1))), height - 1)
        box_right = min(max(0, int(round(x2))), width - 1)
        box_bottom = min(max(0, int(round(y2))), height - 1)
        if polygon is None:
            draw.rectangle(
                [box_left, box_top, box_right, box_bottom],
                outline=color,
                width=thickness,
            )
        confidence_text = f"{det['confidence']:.2f}"
        label = str(det["label_es"])
        text = f"{label} {confidence_text}"
        max_text_width = max(1, width - 16)
        while label and draw.textbbox((0, 0), text, font=font)[2] > max_text_width:
            label = label[:-1]
            text = f"{label}… {confidence_text}" if label else confidence_text

        text_left, text_top, text_right, text_bottom = draw.textbbox(
            (0, 0),
            text,
            font=font,
        )
        text_width = text_right - text_left
        text_height = text_bottom - text_top
        label_width = min(width, text_width + 8)
        label_height = min(height, text_height + 8)
        if polygon is not None:
            centroid = det.get("centroid")
            if centroid is None:
                centroid = np.mean(polygon, axis=0).tolist()
            center_x = int(round(centroid[0]))
            center_y = int(round(centroid[1]))
            label_left = center_x - label_width // 2
            label_top = center_y - label_height // 2
        else:
            label_left = min(box_left, width - label_width)
            label_top = box_top - label_height - 4
            if label_top < 0:
                label_top = box_top + 4
        label_left = min(max(0, label_left), width - label_width)
        label_top = min(max(0, label_top), height - label_height)
        draw.rectangle(
            [
                label_left,
                label_top,
                label_left + label_width - 1,
                label_top + label_height - 1,
            ],
            fill=color,
        )
        draw.text(
            (label_left + 4 - text_left, label_top + 4 - text_top),
            text,
            fill=(255, 255, 255),
            font=font,
        )
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


class WasteDetector:
    """Detector de objetos y residuos con etiquetas en español."""

    def __init__(
        self,
        model_path=None,
        conf=None,
        mode=None,
        model=None,
        segment=False,
    ):
        """Carga el mejor modelo disponible.

        Args:
            model_path: ruta a un modelo entrenado (.pt o carpeta NCNN). Si no existe
                se usa YOLO-World o el modelo general.
            conf: confianza mínima para mostrar (si None, depende del modo).
            mode: "auto" | "world" | "coco" | "segment" (si None usa config.py).
            model: modelo ya cargado (para pruebas automáticas).
            segment: fuerza un modelo de segmentación de instancias.
        """
        self.model = None
        self.mode = None
        self.model_source = None
        self.segment_requested = bool(segment)
        if model is not None:
            self.model, self.mode = model, "trained"
            if self.segment_requested and not self.supports_segmentation:
                raise ValueError("El modelo proporcionado no admite segmentación.")
        else:
            wanted_mode = "segment" if self.segment_requested else (mode or DETECTION_MODE)
            self._load_best_model(model_path, wanted_mode)
        default_conf, self.points_threshold = MODE_THRESHOLDS.get(self.mode, (0.5, POINTS_THRESHOLD))
        self.conf = conf if conf is not None else default_conf

    # ------------------------------------------------------------------
    # Carga de modelo
    # ------------------------------------------------------------------
    def _load_best_model(self, model_path, wanted_mode):
        """Prioriza pesos propios y, para demo, intenta segmentación antes que detección."""
        try:
            from ultralytics import YOLO
        except ImportError:
            logger.error("ultralytics no está instalado (pip install ultralytics)")
            return
        if torch is not None:
            try:
                thread_count = max(1, min(4, os.cpu_count() or 1))
                torch.set_num_threads(thread_count)
                if hasattr(torch, "set_num_interop_threads"):
                    torch.set_num_interop_threads(1)
            except RuntimeError:
                pass

        if wanted_mode != "fast" and SEGMENTATION_MODEL_PATH.exists():
            try:
                candidate = YOLO(str(SEGMENTATION_MODEL_PATH))
                if getattr(candidate, "task", None) == "segment":
                    self.model = candidate
                    self.mode = "trained"
                    self.model_source = str(SEGMENTATION_MODEL_PATH)
                    logger.info("Modelo de segmentación entrenado cargado: %s", SEGMENTATION_MODEL_PATH)
                    return
                logger.warning("%s no es un modelo de segmentación.", SEGMENTATION_MODEL_PATH)
            except Exception as exc:
                logger.error("No se pudo cargar %s: %s", SEGMENTATION_MODEL_PATH, exc)

        if wanted_mode == "segment":
            # Para segmentación de residuos propia, anota polígonos y entrena
            # con `yolo segment train data=data.yaml model=yolov8n-seg.pt`.
            try:
                candidate = YOLO(SEGMENTATION_FALLBACK_MODEL)
                if getattr(candidate, "task", None) != "segment":
                    raise RuntimeError(
                        f"{SEGMENTATION_FALLBACK_MODEL} no admite segmentación."
                    )
                self.model = candidate
                self.mode = "segment"
                self.model_source = SEGMENTATION_FALLBACK_MODEL
                logger.info("Modelo de segmentación cargado: %s", SEGMENTATION_FALLBACK_MODEL)
                return
            except Exception as exc:
                logger.error("No se pudo cargar un modelo de segmentación: %s", exc)
                self.model = None
                return

        path = Path(model_path) if model_path else MODEL_PATH
        if path.exists():
            try:
                self.model, self.mode, self.model_source = YOLO(str(path)), "trained", str(path)
                logger.info("Modelo entrenado cargado: %s", path)
                return
            except Exception as exc:
                logger.error("No se pudo cargar %s: %s", path, exc)

        if wanted_mode == "auto":
            try:
                self.model = YOLO(SEGMENTATION_FALLBACK_MODEL)
                self.mode = "segment"
                self.model_source = SEGMENTATION_FALLBACK_MODEL
                logger.info("Modelo de segmentación de demostración cargado: %s",
                            SEGMENTATION_FALLBACK_MODEL)
                return
            except Exception as exc:
                logger.warning(
                    "No se pudo cargar el modelo de segmentación %s: %s",
                    SEGMENTATION_FALLBACK_MODEL,
                    exc,
                )

        if wanted_mode == "fast":
            try:
                self.model = YOLO(FALLBACK_FAST_MODEL)
                self.mode = "coco"
                self.model_source = FALLBACK_FAST_MODEL
                logger.info("Modelo rápido de detección cargado: %s", FALLBACK_FAST_MODEL)
                return
            except Exception as exc:
                logger.error("No se pudo cargar el modelo rápido %s: %s", FALLBACK_FAST_MODEL, exc)

        if wanted_mode in ("auto", "world"):
            try:
                from ultralytics import YOLOWorld
                world = YOLOWorld(WORLD_MODEL)
                world.set_classes(WORLD_VOCAB)
                self.model, self.mode, self.model_source = world, "world", WORLD_MODEL
                logger.info("YOLO-World cargado con %d términos", len(WORLD_VOCAB))
                return
            except Exception as exc:
                logger.warning("YOLO-World no disponible (%s). Se usa el modelo general.", exc)

        try:
            self.model, self.mode, self.model_source = YOLO(FALLBACK_MODEL), "coco", FALLBACK_MODEL
            logger.info("Modelo general cargado: %s", FALLBACK_MODEL)
        except Exception as exc:
            logger.error("No se pudo cargar ningún modelo: %s", exc)
            self.model = None

    @property
    def mode_description(self):
        """Descripción del modelo y de la tarea de inferencia que admite."""
        description = MODE_DESCRIPTIONS.get(self.mode, "Sin modelo cargado")
        if self.supports_segmentation:
            return f"{description} · segmentación de instancias"
        if self.model is not None:
            return f"{description} · cajas delimitadoras"
        return description

    @property
    def supports_segmentation(self):
        """Indica si el modelo cargado tiene una cabeza de segmentación."""
        return getattr(self.model, "task", None) == "segment"

    # ------------------------------------------------------------------
    # Utilidades internas
    # ------------------------------------------------------------------
    @staticmethod
    def _prepare_image(image):
        """Convierte la entrada (ndarray BGR, PIL o ruta) a ndarray BGR. Devuelve None si es inválida."""
        try:
            if image is None:
                return None
            if isinstance(image, (str, Path)):
                return cv2.imread(str(image))
            if isinstance(image, Image.Image):
                return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
            if isinstance(image, np.ndarray):
                if image.size == 0:
                    return None
                if image.ndim == 2:
                    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                return image
        except Exception as exc:
            logger.error("Error preparando la imagen: %s", exc)
        return None

    def _predict(self, image, conf=None, imgsz=None, max_det=100):
        """Ejecuta la inferencia. Devuelve (imagen_bgr | None, lista_de_detecciones)."""
        arr = self._prepare_image(image)
        if arr is None or self.model is None:
            return arr, []
        try:
            predict_conf = self.conf if conf is None else float(conf)
            if not 0.0 < predict_conf <= 1.0:
                raise ValueError("La confianza debe estar entre 0 y 1.")
            if max_det < 1:
                raise ValueError("max_det debe ser mayor que cero.")
            predict_options = {
                "source": arr,
                "conf": predict_conf,
                "max_det": int(max_det),
                "verbose": False,
                "augment": False,
                "iou": 0.45,
                "agnostic_nms": True,
            }
            if self.supports_segmentation:
                predict_options["retina_masks"] = False
            if imgsz is not None:
                if int(imgsz) < 32:
                    raise ValueError("imgsz debe ser al menos 32 píxeles.")
                predict_options["imgsz"] = int(imgsz)
            result = self.model.predict(**predict_options)[0]
            detections = []
            masks = getattr(result, "masks", None)
            instance_polygons = [] if masks is None else masks.xy
            for index, box in enumerate(result.boxes):
                label_en = str(result.names[int(box.cls[0])])
                class_threshold = CLASS_CONFIDENCE_THRESHOLDS.get(
                    label_en.strip().lower(),
                    0.0,
                )
                confidence = float(box.conf[0])
                if confidence < max(predict_conf, class_threshold):
                    continue
                metadata = resolve_class_metadata(label_en)
                label_es = metadata["label_es"]
                category = metadata["category"]
                segmentation = None
                mask_area = 0.0
                bbox = [float(v) for v in box.xyxy[0].tolist()]
                centroid = [
                    (bbox[0] + bbox[2]) / 2,
                    (bbox[1] + bbox[3]) / 2,
                ]
                if index < len(instance_polygons):
                    points = np.asarray(instance_polygons[index], dtype=np.float32)
                    if points.ndim == 2 and points.shape[1] == 2 and len(points) >= 3:
                        perimeter = cv2.arcLength(points.reshape(-1, 1, 2), True)
                        simplified = cv2.approxPolyDP(
                            points.reshape(-1, 1, 2),
                            max(0.75, perimeter * 0.001),
                            True,
                        )
                        if len(simplified) >= 3:
                            segmentation = simplified.reshape(-1, 2).tolist()
                            moments = cv2.moments(points.reshape(-1, 1, 2))
                            if moments["m00"]:
                                centroid = [
                                    float(moments["m10"] / moments["m00"]),
                                    float(moments["m01"] / moments["m00"]),
                                ]
                            mask_area = float(
                                abs(cv2.contourArea(points.reshape(-1, 1, 2)))
                            )
                detections.append({
                    "class_name": category,                 # categoría interna (para puntos y contenedores)
                    "category": category,
                    "label_en": label_en,
                    "label_es": label_es,                   # nombre en español del objeto
                    "category_es": metadata["category_es"],
                    "is_waste": metadata["is_waste"],
                    "confidence": confidence,
                    "bbox": bbox,
                    "segmentation": segmentation,
                    "polygon": segmentation,
                    "mask_area": mask_area,
                    "centroid": centroid,
                })
            detections.sort(key=lambda d: d["confidence"], reverse=True)
            return arr, detections
        except Exception as exc:
            logger.error("Error durante la inferencia: %s", exc)
            return arr, []

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------
    def detect(self, image, conf=None, imgsz=None, max_det=100):
        """Detecta objetos/residuos en una imagen.

        Returns:
            list[dict]: cada elemento trae class_name (categoría), label_es, label_en,
            category_es, is_waste, confidence y bbox. Lista vacía si la imagen es
            None/inválida o no hay detecciones.
        """
        try:
            _, detections = self._predict(
                image, conf=conf, imgsz=imgsz, max_det=max_det
            )
            return detections
        except Exception as exc:
            logger.error("Error en detect(): %s", exc)
            return []

    def detect_from_frame(self, frame):
        """Detecta sobre un frame y dibuja las etiquetas en español.

        Returns:
            tuple: (imagen_anotada_BGR, lista_de_detecciones). Si falla, devuelve el
            frame original (o None) y una lista vacía.
        """
        try:
            arr, detections = self._predict(frame)
            if arr is None:
                return frame, []
            return draw_detections(arr, detections), detections
        except Exception as exc:
            logger.error("Error en detect_from_frame(): %s", exc)
            return frame, []

    @staticmethod
    def get_points_for_detection(class_name, confidence, threshold=None):
        """Calcula los Eco-Puntos de una detección.

        Solo otorga puntos si confidence >= threshold (por defecto POINTS_THRESHOLD)
        y la categoría es un residuo con puntos; de lo contrario devuelve 0.
        """
        try:
            limit = POINTS_THRESHOLD if threshold is None else threshold
            if confidence is None or float(confidence) < limit:
                return 0
            return int(POINTS_SYSTEM.get(str(class_name).strip().lower(), 0))
        except Exception as exc:
            logger.error("Error calculando puntos: %s", exc)
            return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    detector = WasteDetector(str(MODEL_PATH))
    print("Modo activo:", detector.mode_description)
    blank = np.full((640, 640, 3), 255, dtype=np.uint8)
    print("Detecciones en imagen en blanco:", detector.detect(blank))
    annotated, dets = detector.detect_from_frame(blank)
    print("Frame anotado:", None if annotated is None else annotated.shape, "| detecciones:", dets)
    print("Puntos Plástico@0.9:", detector.get_points_for_detection("plastic", 0.9))
    print("Puntos Plástico@0.6:", detector.get_points_for_detection("plastic", 0.6))
