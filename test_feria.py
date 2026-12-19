"""Pruebas deterministas de EcoSort Feria; no inician Streamlit ni túneles."""

from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

import config
import detector as detector_module
from eco_db import (
    apodo_disponible,
    hash_reciente,
    inicializar_db,
    por_contenedor,
    ranking,
    registrar_usuario,
    sumar_evento,
    totales,
)
from config import SEGMENTATION_MODEL_PATH
from feria_vision import (
    anotar_candidatos_segmentados,
    cargar_detector_segmentacion,
    detecciones_para_mostrar,
)
from feria_iniciar import extraer_url_cloudflared
from feria_vision import (
    preparar_foto,
    recomendar_deteccion,
    recomendacion_manual,
)
from qr_generar import generar_qr
from test_detector import FakeModel, _Box
from detector import WasteDetector
from twin.fusion import BIN_NAMES


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "feria.db"
    inicializar_db(path)
    return path


def _register(db_path, nickname):
    registrar_usuario(nickname, db_path)


def _event(db_path, nickname, category, image_hash, when):
    container = {
        "plastic": BIN_NAMES["reciclable"],
        "metal": BIN_NAMES["reciclable"],
    }[category]
    points = {"plastic": 150, "metal": 200}[category]
    return sumar_evento(
        nickname,
        category,
        container,
        points,
        image_hash,
        db_path,
        when,
    )


def test_nickname_is_unique_case_insensitively(db_path):
    _register(db_path, "EcoAmigo7")

    assert not apodo_disponible("ecoamigo7", db_path)
    with pytest.raises(ValueError, match="apodo"):
        registrar_usuario("ECOAMIGO7", db_path)


def test_event_adds_configured_points_and_updates_totals(db_path):
    _register(db_path, "Reciclador")
    now = datetime.now(timezone.utc)

    event_id = _event(db_path, "Reciclador", "plastic", "0" * 16, now)

    assert event_id == 1
    assert totales(db_path) == {
        "eventos": 1,
        "residuos": 1,
        "puntos": 150,
        "participantes": 1,
    }
    assert por_contenedor(db_path)["Reciclables"]["eventos"] == 1


def test_cooldown_and_recent_photo_are_enforced(db_path):
    _register(db_path, "EcoDos")
    now = datetime.now(timezone.utc)
    _event(db_path, "EcoDos", "plastic", "0" * 16, now)

    with pytest.raises(ValueError, match="Espera"):
        _event(
            db_path,
            "EcoDos",
            "metal",
            "f" * 16,
            now + timedelta(seconds=5),
        )

    assert hash_reciente(
        "0" * 16,
        10,
        db_path,
        now + timedelta(seconds=25),
    )
    with pytest.raises(ValueError, match="foto ya se registró"):
        _event(
            db_path,
            "EcoDos",
            "metal",
            "0" * 16,
            now + timedelta(seconds=25),
        )


def test_manual_category_is_used_when_model_confidence_is_low():
    model = FakeModel(
        {0: "plastic bottle"},
        [_Box(0, 0.59, [10, 10, 90, 90])],
    )
    detector = WasteDetector(model=model)
    detections = detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))

    assert recomendar_deteccion(detections) is None
    manual = recomendacion_manual("paper")
    assert manual["manual"] is True
    assert manual["confidence"] == 0
    assert manual["container"] == BIN_NAMES["papel"]
    assert "elegida por la persona" in manual["rationale"]


def test_mobile_detector_explicitly_requires_instance_segmentation(monkeypatch):
    observed = {}

    class SegmentDetector:
        model = object()
        supports_segmentation = True

    def factory(model_path, mode):
        observed["model_path"] = model_path
        observed["mode"] = mode
        return SegmentDetector()

    monkeypatch.setattr("detector.WasteDetector", factory)

    detector = cargar_detector_segmentacion()

    assert detector.supports_segmentation
    assert observed == {
        "model_path": str(SEGMENTATION_MODEL_PATH),
        "mode": "segment",
    }


def test_mobile_detector_rejects_models_without_segmentation(monkeypatch):
    class BoxDetector:
        model = object()
        supports_segmentation = False

    monkeypatch.setattr(
        "detector.WasteDetector",
        Mock(return_value=BoxDetector()),
    )

    with pytest.raises(RuntimeError, match="no admite segmentación"):
        cargar_detector_segmentacion()


def test_segment_preview_shows_only_waste_or_unclassified_candidates():
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    detections = [
        {
            "label_en": "plastic bottle",
            "label_es": "botella de plástico",
            "category": "plastic",
            "is_waste": True,
            "confidence": 0.9,
            "bbox": [10, 10, 50, 50],
            "segmentation": [[15, 15], [45, 15], [45, 45], [15, 45]],
        },
        {
            "label_en": "bottle",
            "label_es": "botella",
            "category": "none",
            "is_waste": False,
            "confidence": 0.8,
            "bbox": [60, 10, 100, 50],
            "segmentation": [[65, 15], [95, 15], [95, 45], [65, 45]],
        },
        {
            "label_en": "person",
            "label_es": "persona",
            "category": "none",
            "is_waste": False,
            "confidence": 0.95,
            "bbox": [10, 55, 50, 75],
            "segmentation": [[15, 56], [45, 56], [45, 74], [15, 74]],
        },
    ]

    annotated = anotar_candidatos_segmentados(image, detections)

    assert annotated.shape == image.shape
    assert np.any(annotated[25, 25] != image[25, 25])
    assert np.any(annotated[25, 75] != image[25, 75])
    assert np.array_equal(annotated[65, 25], image[65, 25])
    visible = detecciones_para_mostrar(detections)
    assert [item["label_es"] for item in visible] == [
        "botella de plástico",
        "Sin clasificar · botella",
    ]


def test_mobile_page_shows_original_and_segmented_photo(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    class FakeSegmentDetector:
        model = object()
        model_source = "yolov8n-seg.pt"
        mode_description = "COCO · segmentación de instancias"
        supports_segmentation = True

        def detect(self, image):
            assert image.shape == (100, 120, 3)
            return [{
                "label_en": "plastic bottle",
                "label_es": "botella de plástico",
                "category": "plastic",
                "category_es": "Plástico",
                "confidence": 0.94,
                "is_waste": True,
                "bbox": [10, 10, 90, 90],
                "polygon": [[15, 15], [85, 15], [85, 85], [15, 85]],
                "segmentation": [[15, 15], [85, 15], [85, 85], [15, 85]],
                "mask_area": 4900.0,
                "centroid": [50.0, 50.0],
            }]

    monkeypatch.setattr(config, "FERIA_DB_PATH", tmp_path / "feria.db")
    monkeypatch.setattr(
        detector_module,
        "WasteDetector",
        Mock(return_value=FakeSegmentDetector()),
    )
    photo_bytes = BytesIO()
    Image.new("RGB", (120, 100), "white").save(photo_bytes, format="JPEG")

    app = AppTest.from_file(
        str(Path(__file__).with_name("app_movil.py")),
        default_timeout=45,
    ).run()
    app.text_input[0].set_value("EcoPrueba")
    app.button[0].click()
    app.run()
    app.camera_input[0].set_value(
        ("residuo.jpg", photo_bytes.getvalue(), "image/jpeg")
    )
    app.run()

    assert not app.exception
    assert len(app.image) == 2
    assert len(app.dataframe) == 1
    assert len(app.session_state["feria_detecciones"]) == 1
    assert app.session_state["feria_detecciones"][0]["label_es"] == "botella de plástico"
    assert app.session_state["feria_imagen_anotada"].shape == (100, 120, 3)


def test_ranking_orders_users_by_points(db_path):
    _register(db_path, "Ana")
    _register(db_path, "Beto")
    now = datetime.now(timezone.utc)
    _event(db_path, "Ana", "plastic", "0" * 16, now)
    _event(db_path, "Beto", "metal", "f" * 16, now + timedelta(seconds=1))

    assert ranking(10, db_path) == [
        {"puesto": 1, "apodo": "Beto", "puntos": 200},
        {"puesto": 2, "apodo": "Ana", "puntos": 150},
    ]


def test_cloudflared_url_is_extracted_without_opening_tunnel():
    line = "2026-01-01 INF | https://green-river-123.trycloudflare.com"

    assert extraer_url_cloudflared(line) == "https://green-river-123.trycloudflare.com"
    assert extraer_url_cloudflared("sin enlace HTTPS") is None


def test_photo_is_resized_in_memory_and_qr_is_generated(tmp_path):
    source = BytesIO()
    Image.new("RGB", (1280, 720), "white").save(source, format="JPEG")

    image, bgr, photo_hash = preparar_foto(source.getvalue())

    assert image.size == (640, 360)
    assert bgr.shape == (360, 640, 3)
    assert len(photo_hash) == 16
    output = generar_qr(
        "https://green-river-123.trycloudflare.com",
        tmp_path / "qr_feria.png",
    )
    assert output.is_file()
    with Image.open(output) as qr_image:
        assert qr_image.format == "PNG"
