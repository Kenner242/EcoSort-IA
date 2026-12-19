"""Cámara y trabajador de inferencia desacoplados de la interfaz Streamlit."""

import sys
import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from config import (
    POTENTIAL_WASTE_CLASSES,
    TRACK_HISTORY_SIZE,
    TRACK_IOU_THRESHOLD,
    TRACK_MAX_MISSED_FRAMES,
    TRACK_MIN_LABEL_CONFIDENCE,
    TRACK_MIN_LABEL_VOTES,
    TRACK_MIN_VOTE_SHARE,
    resolve_class_metadata,
)
from detector import draw_detections
from detectar_camara import best_waste

_INFERENCE_LOCK = threading.Lock()


class DetectorLoader:
    """Carga el modelo en segundo plano sin bloquear la interfaz de cámara."""

    def __init__(self, factory):
        self._factory = factory
        self._lock = threading.Lock()
        self._detector = None
        self._error = None
        self._done = False
        self._started = False
        self._thread = threading.Thread(target=self._load, daemon=True)

    def start(self):
        with self._lock:
            if not self._started:
                self._started = True
                self._thread.start()
        return self

    def _load(self):
        try:
            detector = self._factory()
            error = None
        except Exception as exc:
            detector = None
            error = str(exc)
        with self._lock:
            self._detector = detector
            self._error = error
            self._done = True

    def latest(self):
        with self._lock:
            return self._detector, self._done, self._error


class CameraReader:
    """Lee continuamente la cámara y conserva solo el fotograma más reciente."""

    def __init__(self, index, width, height):
        self.index = index
        self.width = width
        self.height = height
        self.cap = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._frame = None
        self._captured_at = 0.0
        self._opening = False
        self._opened = False
        self._error = None
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        if not self._thread.is_alive() and not self._stop_event.is_set():
            self._opening = True
            self._thread.start()
        return self

    def _loop(self):
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        cap = None
        try:
            cap = cv2.VideoCapture(self.index, backend)
            if not cap.isOpened():
                raise RuntimeError(f"No se pudo abrir la cámara {self.index}.")

            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FPS, 30)
            with self._lock:
                self.cap = cap
                self._opened = True
                self._opening = False

            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if ok and frame is not None:
                    with self._lock:
                        self._frame = frame
                        self._captured_at = time.monotonic()
                else:
                    self._stop_event.wait(0.01)
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
                self._opening = False
        finally:
            if cap is not None:
                cap.release()
            with self._lock:
                self.cap = None
                self._opened = False
                self._opening = False

    def read(self, max_age=1.0):
        with self._lock:
            if self._frame is None:
                return False, None, 0.0
            frame = self._frame.copy()
            captured_at = self._captured_at
        return time.monotonic() - captured_at <= max_age, frame, captured_at

    @property
    def opening(self):
        with self._lock:
            return self._opening

    @property
    def opened(self):
        with self._lock:
            return self._opened

    @property
    def error(self):
        with self._lock:
            return self._error

    def stop(self):
        self._stop_event.set()
        with self._lock:
            cap = self.cap
        if cap is not None:
            cap.release()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


def encode_preview(frame, max_width=640, quality=72):
    """Redimensiona y comprime un fotograma para reducir CPU y tráfico de Streamlit."""
    if frame is None or frame.size == 0:
        raise ValueError("No se puede codificar un fotograma vacío.")
    if max_width < 1:
        raise ValueError("max_width debe ser mayor que cero.")
    if not 1 <= quality <= 100:
        raise ValueError("quality debe estar entre 1 y 100.")

    height, width = frame.shape[:2]
    preview = frame
    if width > max_width:
        preview_height = max(1, round(height * max_width / width))
        preview = cv2.resize(
            frame,
            (max_width, preview_height),
            interpolation=cv2.INTER_AREA,
        )
    success, encoded = cv2.imencode(
        ".jpg",
        preview,
        [cv2.IMWRITE_JPEG_QUALITY, quality],
    )
    if not success:
        raise RuntimeError("OpenCV no pudo codificar el fotograma de vista previa.")
    return encoded.tobytes()


def compose_live_preview(
    frame,
    detections,
    show_non_waste=False,
    show_segmentation=True,
):
    """Superpone las últimas máscaras/etiquetas sobre el fotograma actual de cámara."""
    if frame is None or frame.size == 0:
        raise ValueError("No se puede anotar un fotograma vacío.")
    if not detections:
        return frame.copy()

    visible_detections = (
        detections
        if show_non_waste
        else [
            detection
            for detection in detections
            if (
                detection.get("is_waste", False)
                or detection.get("is_waste_candidate", False)
            )
        ]
    )
    if not visible_detections:
        return frame.copy()
    if not show_segmentation:
        visible_detections = [
            {
                **detection,
                "polygon": None,
                "segmentation": None,
            }
            for detection in visible_detections
        ]
    return draw_detections(frame, visible_detections, show_labels=True)


@dataclass
class DetectionSnapshot:
    annotated: object
    detections: list
    best: object
    captured_at: float
    completed_at: float


class DetectionTracker:
    """Asocia cajas por IoU y estabiliza etiquetas con votos ponderados."""

    def __init__(
        self,
        history_size=TRACK_HISTORY_SIZE,
        min_label_votes=TRACK_MIN_LABEL_VOTES,
        min_label_confidence=TRACK_MIN_LABEL_CONFIDENCE,
        min_vote_share=TRACK_MIN_VOTE_SHARE,
        iou_threshold=TRACK_IOU_THRESHOLD,
        max_missed_frames=TRACK_MAX_MISSED_FRAMES,
    ):
        self.history_size = history_size
        self.min_label_votes = min_label_votes
        self.min_label_confidence = min_label_confidence
        self.min_vote_share = min_vote_share
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self._tracks = {}
        self._next_track_id = 1

    @staticmethod
    def _iou(first, second):
        x1 = max(first[0], second[0])
        y1 = max(first[1], second[1])
        x2 = min(first[2], second[2])
        y2 = min(first[3], second[3])
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
        second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
        union = first_area + second_area - intersection
        return intersection / union if union > 0 else 0.0

    def _assign_tracks(self, detections):
        available_tracks = set(self._tracks)
        assignments = {}
        overlaps = []
        for detection_index, detection in enumerate(detections):
            for track_id, track in self._tracks.items():
                overlap = self._iou(detection["bbox"], track["bbox"])
                if overlap >= self.iou_threshold:
                    overlaps.append((overlap, track_id, detection_index))

        for overlap, track_id, detection_index in sorted(overlaps, reverse=True):
            if track_id not in available_tracks or detection_index in assignments:
                continue
            assignments[detection_index] = track_id
            available_tracks.remove(track_id)

        for track_id in available_tracks:
            track = self._tracks[track_id]
            track["missed"] += 1
            if track["missed"] > self.max_missed_frames:
                del self._tracks[track_id]

        for detection_index, detection in enumerate(detections):
            if detection_index in assignments:
                continue
            track_id = self._next_track_id
            self._next_track_id += 1
            self._tracks[track_id] = {
                "bbox": detection["bbox"],
                "history": deque(maxlen=self.history_size),
                "missed": 0,
            }
            assignments[detection_index] = track_id

        return assignments

    def _label_vote(self, history):
        weights = {}
        confidences = {}
        for label, confidence, _is_waste in history:
            weights[label] = weights.get(label, 0.0) + confidence
            confidences.setdefault(label, []).append(confidence)
        if not weights:
            return "none", 0.0, False

        winner = max(weights, key=weights.get)
        mean_confidence = sum(confidences[winner]) / len(confidences[winner])
        total_weight = sum(weights.values())
        vote_share = weights[winner] / total_weight if total_weight else 0.0
        stable = (
            len(confidences[winner]) >= self.min_label_votes
            and mean_confidence >= self.min_label_confidence
            and vote_share >= self.min_vote_share
        )
        return winner, mean_confidence, stable

    def update(self, detections):
        """Devuelve las detecciones actuales con ID y etiqueta estable o no clasificada."""
        assignments = self._assign_tracks(detections)
        tracked = []
        for detection_index, detection in enumerate(detections):
            track_id = assignments[detection_index]
            track = self._tracks[track_id]
            track["bbox"] = detection["bbox"]
            track["missed"] = 0

            observed_label = str(
                detection.get("label_en", detection.get("class_name", "none"))
            ).strip().lower() or "none"
            confidence = max(0.0, float(detection.get("confidence", 0.0)))
            observed_metadata = resolve_class_metadata(observed_label)
            observed_is_candidate = (
                observed_metadata["is_waste"]
                or observed_label in POTENTIAL_WASTE_CLASSES
            )
            track["history"].append((
                observed_label,
                confidence,
                observed_is_candidate,
            ))
            winner, mean_confidence, label_stable = self._label_vote(track["history"])
            stable_detection = detection.copy()
            stable_detection["track_id"] = track_id
            stable_detection["label_stable"] = label_stable
            if label_stable:
                metadata = resolve_class_metadata(winner)
                is_waste_candidate = (
                    metadata["is_waste"]
                    or winner in POTENTIAL_WASTE_CLASSES
                )
                stable_detection["is_waste_candidate"] = is_waste_candidate
                candidate_label = (
                    f"{metadata['label_es'].capitalize()} · sin clasificar"
                    if is_waste_candidate and not metadata["is_waste"]
                    else metadata["label_es"]
                )
                stable_detection.update({
                    "class_name": metadata["category"],
                    "category": metadata["category"],
                    "label_en": winner,
                    "label_es": candidate_label,
                    "category_es": metadata["category_es"],
                    "is_waste": metadata["is_waste"],
                    "confidence": mean_confidence,
                })
            else:
                is_waste_candidate = any(item[2] for item in track["history"])
                stable_detection["is_waste_candidate"] = is_waste_candidate
                stable_detection.update({
                    "class_name": "none",
                    "category": "none",
                    "label_en": "none",
                    "label_es": "Sin clasificar",
                    "category_es": "Sin clasificar",
                    "is_waste": False,
                })
            tracked.append(stable_detection)
        return tracked


class DetectionWorker:
    """Procesa como máximo el fotograma pendiente más reciente."""

    def __init__(
        self,
        detector,
        analysis_width,
        confidence=0.4,
        max_detections=30,
        warmup=False,
        show_non_waste=False,
        show_segmentation=True,
    ):
        if analysis_width <= 0:
            raise ValueError("El ancho de análisis debe ser mayor que cero.")
        if not 0.0 < confidence <= 1.0:
            raise ValueError("La confianza debe estar entre 0 y 1.")
        if max_detections < 1:
            raise ValueError("El máximo de detecciones debe ser mayor que cero.")
        self.detector = detector
        self.analysis_width = analysis_width
        self.confidence = confidence
        self.max_detections = max_detections
        self.warmup = warmup
        self.show_non_waste = show_non_waste
        self.show_segmentation = show_segmentation
        self.tracker = DetectionTracker()
        self._condition = threading.Condition()
        self._pending = None
        self._snapshot = None
        self._version = 0
        self._error = None
        self._stopped = False
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        if not self._thread.is_alive():
            self._thread.start()
        return self

    def submit(self, frame, captured_at=None):
        if frame is None or frame.size == 0:
            return
        timestamp = time.monotonic() if captured_at is None else captured_at
        with self._condition:
            if self._stopped:
                return
            self._pending = (frame.copy(), timestamp)
            self._condition.notify()

    def _loop(self):
        if self.warmup:
            try:
                warmup_size = max(32, min(self.analysis_width, 320))
                warmup_frame = np.full(
                    (warmup_size, warmup_size, 3),
                    127,
                    dtype=np.uint8,
                )
                with _INFERENCE_LOCK:
                    self.detector.detect(
                        warmup_frame,
                        conf=self.confidence,
                        imgsz=warmup_size,
                        max_det=self.max_detections,
                    )
            except Exception:
                pass

        while True:
            with self._condition:
                while self._pending is None and not self._stopped:
                    self._condition.wait()
                if self._stopped:
                    return
                frame, captured_at = self._pending
                self._pending = None

            try:
                original_height, original_width = frame.shape[:2]
                scale = min(1.0, self.analysis_width / original_width)
                if scale < 1.0:
                    analysis_frame = cv2.resize(
                        frame,
                        None,
                        fx=scale,
                        fy=scale,
                        interpolation=cv2.INTER_AREA,
                    )
                else:
                    analysis_frame = frame

                with _INFERENCE_LOCK:
                    detections = self.detector.detect(
                        analysis_frame,
                        conf=self.confidence,
                        imgsz=self.analysis_width,
                        max_det=self.max_detections,
                    )
                if scale < 1.0:
                    scale_x = original_width / analysis_frame.shape[1]
                    scale_y = original_height / analysis_frame.shape[0]
                    for detection in detections:
                        x1, y1, x2, y2 = detection["bbox"]
                        detection["bbox"] = [
                            x1 * scale_x,
                            y1 * scale_y,
                            x2 * scale_x,
                            y2 * scale_y,
                        ]
                        if detection.get("segmentation"):
                            detection["segmentation"] = [
                                [x * scale_x, y * scale_y]
                                for x, y in detection["segmentation"]
                            ]
                        if detection.get("polygon"):
                            detection["polygon"] = [
                                [x * scale_x, y * scale_y]
                                for x, y in detection["polygon"]
                            ]
                        if detection.get("centroid") is not None:
                            detection["centroid"] = [
                                detection["centroid"][0] * scale_x,
                                detection["centroid"][1] * scale_y,
                            ]
                        if detection.get("mask_area") is not None:
                            detection["mask_area"] *= scale_x * scale_y

                tracked_detections = self.tracker.update(detections)
                annotation_detections = tracked_detections
                if not self.show_segmentation:
                    annotation_detections = [
                        {
                            **detection,
                            "polygon": None,
                            "segmentation": None,
                        }
                        for detection in tracked_detections
                    ]
                snapshot = DetectionSnapshot(
                    annotated=draw_detections(
                        frame,
                        (
                            annotation_detections
                            if self.show_non_waste
                            else [
                                detection
                                for detection in annotation_detections
                                if (
                                    detection.get("is_waste", False)
                                    or detection.get("is_waste_candidate", False)
                                )
                            ]
                        ),
                        show_labels=True,
                    ),
                    detections=tracked_detections,
                    best=best_waste(tracked_detections),
                    captured_at=captured_at,
                    completed_at=time.monotonic(),
                )
                with self._condition:
                    self._snapshot = snapshot
                    self._error = None
                    self._version += 1
            except Exception as exc:
                with self._condition:
                    self._error = str(exc)
                    self._version += 1

    def latest(self):
        with self._condition:
            return self._snapshot, self._version, self._error

    def stop(self):
        with self._condition:
            self._stopped = True
            self._pending = None
            self._condition.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
