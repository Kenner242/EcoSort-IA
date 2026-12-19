"""
detectar_camara.py - Detección automática de residuos con la cámara, en tiempo real.

Ejecutar con:  python detectar_camara.py
Opciones:      --camera 1   otra cámara      --conf 0.35   umbral de confianza
               --confirmar 5   fotogramas seguidos para confirmar un residuo
Teclas:        Q o ESC salir   |   S guardar captura   |   ESPACIO pausar

Qué hace:
  1. Detecta objetos en cada fotograma, con nombres en español.
  2. Cuando el mismo residuo se ve varios fotogramas seguidos, lo CONFIRMA
     y propone el contenedor con la regla de twin/fusion.py.
  3. Anota cada residuo confirmado en reports/detecciones.csv, útil como dato del piloto.

La primera vez puede descargar el modelo; necesita internet solo en ese momento.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import MODEL_PATH, resolve_class_metadata
from detector import WasteDetector
from twin.fusion import BIN_NAMES, decide

REPORTS = Path(__file__).resolve().parent / "reports"


class Stabilizer:
    """Confirma un residuo solo si se ve la misma categoría varios fotogramas seguidos."""

    def __init__(self, confirm_frames=5, clear_frames=12):
        self.confirm_frames, self.clear_frames = confirm_frames, clear_frames
        self.category, self.count, self.missing, self.confirmed = None, 0, 0, False
        self.identity = None

    def update(self, best):
        """best es la mejor detección de residuo o None. Devuelve la detección al confirmarse."""
        if best is None or not best.get("label_stable", True):
            self.missing += 1
            if not self.confirmed:
                self.category, self.count, self.identity = None, 0, None
            if self.missing >= self.clear_frames:
                self.category, self.count, self.confirmed = None, 0, False
                self.identity = None
            return None
        self.missing = 0
        if best.get("track_id") is None:
            identity = (best["category"], best.get("label_en"))
        else:
            identity = (best["track_id"], best.get("label_en"))
        if identity == self.identity:
            self.count += 1
        else:
            self.category, self.count, self.confirmed = best["category"], 1, False
            self.identity = identity
        if self.count >= self.confirm_frames and not self.confirmed:
            self.confirmed = True
            return best
        return None

    @property
    def analyzing(self):
        return self.category is not None and not self.confirmed


def best_waste(detections):
    wastes = [
        detection
        for detection in detections
        if detection.get("label_stable", True)
        and resolve_class_metadata(
            detection.get("label_en", detection.get("class_name", ""))
        )["is_waste"]
    ]
    return max(wastes, key=lambda d: d["confidence"]) if wastes else None


def decision_text(det):
    metadata = resolve_class_metadata(
        det.get("label_en", det.get("category", ""))
    )
    dec = decide(metadata["category"], det["confidence"], None)
    if dec.action == "depositar":
        return f"Depositar en {BIN_NAMES[dec.bin]}"
    return f"Revisar: {dec.reason}"


def log_row(path, det, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["fecha_hora", "objeto", "categoria", "confianza", "decision"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), det["label_es"], det["category_es"],
                    f"{det['confidence']:.2f}", text])


def _font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_banner(frame_bgr, lines, color, fps):
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img, "RGBA")
    h = 14 + 30 * len(lines)
    d.rectangle([0, img.height - h, img.width, img.height], fill=(0, 0, 0, 185))
    for i, (text, big) in enumerate(lines):
        d.text((14, img.height - h + 8 + i * 30), text, font=_font(24 if big else 18),
               fill=color if big else (235, 235, 235))
    d.text((img.width - 110, 8), f"{fps:4.1f} FPS", font=_font(18), fill=(255, 255, 255, 220))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def process_frame(detector, stabilizer, frame):
    """Detecta, estabiliza y devuelve (imagen anotada, detección confirmada o None, mejor)."""
    annotated, detections = detector.detect_from_frame(frame)
    best = best_waste(detections)
    return annotated, stabilizer.update(best), best


def main():
    ap = argparse.ArgumentParser(description="Detección automática de residuos con cámara")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--conf", type=float, default=None, help="Umbral de confianza, por ejemplo 0.35")
    ap.add_argument("--confirmar", type=int, default=5, help="Fotogramas seguidos para confirmar")
    ap.add_argument("--ancho", type=int, default=960)
    args = ap.parse_args()

    print("Cargando el detector. La primera vez puede tardar y descargar archivos...")
    detector = WasteDetector(str(MODEL_PATH), conf=args.conf)
    if detector.model is None:
        print("No se pudo cargar ningún modelo. Revisa ultralytics y tu conexión a internet.")
        return 1
    print("Modo activo:", detector.mode_description)

    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        print(f"No se pudo abrir la cámara {args.camera}. Prueba --camera 1 o cierra otras apps que la usen.")
        return 1

    stab = Stabilizer(args.confirmar)
    last_text, last_det, paused, frame_view, fps, t_prev = "", None, False, None, 0.0, time.time()
    print("Listo. Muestra un residuo a la cámara. Teclas: Q salir, S captura, ESPACIO pausar.")
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                print("La cámara dejó de responder.")
                break
            if frame.shape[1] > args.ancho:
                s = args.ancho / frame.shape[1]
                frame = cv2.resize(frame, (args.ancho, int(frame.shape[0] * s)))
            try:
                annotated, confirmed, best = process_frame(detector, stab, frame)
            except Exception as exc:
                print("Error al detectar:", exc)
                break
            if confirmed is not None:
                last_det, last_text = confirmed, decision_text(confirmed)
                print(f"[{time.strftime('%H:%M:%S')}] {confirmed['label_es']} "
                      f"({confirmed['category_es']}, {confirmed['confidence']:.0%}) -> {last_text}")
                log_row(REPORTS / "detecciones.csv", confirmed, last_text)
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3)
            t_prev = now

            if stab.confirmed and last_det is not None:
                lines = [(f"{last_det['label_es']}  →  {last_det['category_es']}", True),
                         (last_text, False)]
                color = (120, 230, 140)
            elif stab.analyzing and best is not None:
                lines = [(f"Analizando: {best['label_es']} ({best['confidence']:.0%})", True),
                         ("Mantén el objeto quieto frente a la cámara", False)]
                color = (255, 210, 90)
            else:
                lines = [("Coloca un residuo frente a la cámara", True),
                         (f"Modo: {detector.mode_description}", False)]
                color = (255, 255, 255)
            frame_view = draw_banner(annotated, lines, color, fps)
        if frame_view is not None:
            cv2.imshow("EcoSort AI - detección automática", frame_view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == 32:
            paused = not paused
        if key == ord("s") and frame_view is not None:
            REPORTS.mkdir(parents=True, exist_ok=True)
            path = REPORTS / f"captura_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(str(path), frame_view)
            print("Captura guardada:", path)
    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
