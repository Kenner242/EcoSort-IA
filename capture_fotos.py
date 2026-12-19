"""
capture_fotos.py - Toma fotos con tu cámara y las guarda ordenadas por clase.

Ejecutar con:  python capture_fotos.py
Teclas:
  1 a 6   elegir la clase (plástico, metal, vidrio, papel, orgánico, cartón)
  ESPACIO guardar una foto de la clase elegida
  T       alternar entre ENTRENAMIENTO y PRUEBA
  U       deshacer la última foto
  Q o ESC salir

Las fotos van a  dataset/raw/<clase>/  (entrenamiento) o  dataset/prueba/<clase>/  (prueba).
IMPORTANTE: las fotos de PRUEBA deben tomarse con otros objetos, otro fondo o en otro
momento que las de entrenamiento. Si no, el resultado de la evaluación sale inflado.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CLASSES = [
    ("plastic", "Plástico"),
    ("metal", "Metal"),
    ("glass", "Vidrio"),
    ("paper", "Papel"),
    ("organic", "Orgánico"),
    ("cardboard", "Cartón"),
]
ROOT = Path(__file__).resolve().parent / "dataset"
MODES = {"train": ("raw", "ENTRENAMIENTO"), "test": ("prueba", "PRUEBA")}


def count_images(base, mode, key):
    folder = base / MODES[mode][0] / key
    return len(list(folder.glob("*.jpg"))) if folder.exists() else 0


def save_frame(frame_bgr, base, mode, key):
    """Guarda el fotograma y devuelve la ruta del archivo."""
    folder = base / MODES[mode][0] / key
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{key}_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}.jpg"
    if not cv2.imwrite(str(path), frame_bgr):
        raise OSError(f"No se pudo guardar {path}")
    return path


def _font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_overlay(frame_bgr, idx, mode, counts, message):
    """Dibuja el panel con texto en español (PIL, para soportar tildes)."""
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img, "RGBA")
    f, fs = _font(22), _font(17)
    d.rectangle([0, 0, img.width, 74], fill=(0, 0, 0, 170))
    color = (80, 220, 120) if mode == "train" else (255, 190, 60)
    d.text((12, 8), f"Modo: {MODES[mode][1]}   Clase: {CLASSES[idx][1]}", font=f, fill=color)
    summary = "   ".join(f"{i + 1} {n}: {counts[k]}" for i, (k, n) in enumerate(CLASSES))
    d.text((12, 40), summary, font=fs, fill=(255, 255, 255))
    d.rectangle([0, img.height - 34, img.width, img.height], fill=(0, 0, 0, 170))
    d.text((12, img.height - 28), message or "ESPACIO guardar  |  1-6 clase  |  T modo  |  U deshacer  |  Q salir",
           font=fs, fill=(255, 255, 255))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser(description="Captura de fotos por clase para EcoSort AI")
    ap.add_argument("--camera", type=int, default=0, help="Número de cámara (0 es la principal)")
    ap.add_argument("--out", type=Path, default=ROOT, help="Carpeta base del dataset")
    args = ap.parse_args()

    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        print(f"No se pudo abrir la cámara {args.camera}. Prueba con --camera 1 o cierra otras apps que la usen.")
        return 1

    idx, mode, message, msg_until, history = 0, "train", "", 0.0, []
    counts = {m: {k: count_images(args.out, m, k) for k, _ in CLASSES} for m in MODES}
    print("Cámara lista. Teclas: 1-6 clase, ESPACIO guardar, T modo, U deshacer, Q salir.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("La cámara dejó de responder.")
            break
        if time.time() > msg_until:
            message = ""
        cv2.imshow("EcoSort - captura de fotos", draw_overlay(frame, idx, mode, counts[mode], message))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if ord("1") <= key <= ord("0") + len(CLASSES):
            idx = key - ord("1")
        elif key == ord("t"):
            mode = "test" if mode == "train" else "train"
        elif key == 32:
            k = CLASSES[idx][0]
            try:
                history.append((mode, k, save_frame(frame, args.out, mode, k)))
                counts[mode][k] += 1
                message, msg_until = f"Guardada: {CLASSES[idx][1]} número {counts[mode][k]}", time.time() + 1.2
            except OSError as exc:
                message, msg_until = str(exc), time.time() + 3
        elif key == ord("u") and history:
            m, k, path = history.pop()
            path.unlink(missing_ok=True)
            counts[m][k] = max(0, counts[m][k] - 1)
            message, msg_until = "Última foto borrada", time.time() + 1.2
    cap.release()
    cv2.destroyAllWindows()
    for m, (folder, label) in MODES.items():
        print(f"{label}: " + ", ".join(f"{k}={counts[m][k]}" for k, _ in CLASSES))
    return 0


if __name__ == "__main__":
    sys.exit(main())