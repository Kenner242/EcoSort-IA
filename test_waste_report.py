import json

import numpy as np
from PIL import Image

from config import resolve_label
from waste_report import build_detection_report, build_insufficient_report


def _detection(category, confidence, label="objeto", bbox=None):
    return {
        "category": category,
        "confidence": confidence,
        "label_es": label,
        "bbox": bbox or [10.2, 20.4, 50.6, 80.8],
    }


def _detailed_image():
    rng = np.random.default_rng(42)
    pixels = rng.integers(30, 220, size=(160, 160, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def test_report_includes_only_known_waste_and_sorts_by_confidence():
    report = build_detection_report(
        _detailed_image(),
        [
            _detection("plastic", 0.72, "botella de plástico"),
            _detection("plastic", 0.70, "botella", bbox=[10, 20, 51, 81]),
            _detection("none", 0.99, "persona"),
            _detection("hazardous", 0.88, "pila", bbox=[100, 20, 140, 80]),
            _detection("electronic", 0.91, "computador", bbox=[150, 20, 200, 80]),
            _detection("cardboard", 0.83, "caja de cartón", bbox=[210, 20, 260, 80]),
        ],
    )

    assert report["estado"] == "deteccion_exitosa"
    assert report["resumen"] == "Se identificaron 4 residuos."
    assert [item["categoria"] for item in report["objetos"]] == [
        "Electrónico", "Peligroso", "Papel y cartón", "Plástico",
    ]
    assert report["objetos"][-1]["bbox"] == [10, 20, 51, 81]
    assert all(item["recomendacion"] for item in report["objetos"])
    assert json.loads(json.dumps(report, ensure_ascii=False)) == report


def test_report_uses_singular_summary_for_one_object():
    report = build_detection_report(
        _detailed_image(),
        [_detection("glass", 0.9, "frasco de vidrio")],
    )

    assert report["resumen"] == "Se identificó 1 residuo."


def test_report_marks_low_quality_image_as_insufficient():
    image = Image.fromarray(np.full((32, 32, 3), 255, dtype=np.uint8))

    report = build_detection_report(image, [])

    assert report["estado"] == "imagen_insuficiente"
    assert report["objetos"] == []
    assert report["advertencias"]


def test_report_marks_missing_model_as_insufficient():
    report = build_detection_report(_detailed_image(), [], model_available=False)

    assert report["estado"] == "imagen_insuficiente"
    assert report["resumen"] == "Imagen insuficiente para una detección confiable."
    assert report["objetos"] == []
    assert report["advertencias"] == ["No hay un modelo de detección disponible."]


def test_report_explains_generic_model_when_no_waste_is_found():
    report = build_detection_report(
        _detailed_image(),
        [_detection("none", 0.92, "persona")],
        detector_mode="world",
        detector_source="yolov8s-worldv2.pt",
    )

    assert report["estado"] == "deteccion_exitosa"
    assert "Se detectaron objetos, pero no fueron clasificados como residuos." in report["advertencias"]
    assert "YOLO-World" in report["advertencias"][-1]


def test_insufficient_report_has_required_json_shape():
    report = build_insufficient_report(["Imagen ilegible."])

    assert set(report) == {"estado", "resumen", "objetos", "advertencias"}
    assert report["estado"] == "imagen_insuficiente"
    assert report["advertencias"] == ["Imagen ilegible."]


def test_batteries_are_classified_as_hazardous():
    assert resolve_label("battery") == ("pila o batería", "hazardous")
