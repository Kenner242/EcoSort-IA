"""
test_detector.py - Pruebas automatizadas de EcoSort AI.

Ejecutar con:  pytest -v test_detector.py

Las pruebas con modelo falso (FakeModel) no necesitan internet ni descargar nada.
Las pruebas con modelo real se omiten automáticamente si no se puede cargar.
"""

import numpy as np
import pytest

from config import (
    CLASS_ALIASES,
    CLASS_METADATA,
    CLASS_NAMES_ES,
    MODEL_PATH,
    POINTS_SYSTEM,
    POINTS_THRESHOLD,
    SPANISH_ALIASES,
    WORLD_ITEMS,
    WORLD_VOCAB,
    display_name,
    resolve_class_metadata,
    resolve_label,
)
from detector import WasteDetector, draw_detections
from gamification import EcoPointsManager


# ---------------------------------------------------------------
# Modelo falso para pruebas rápidas y deterministas
# ---------------------------------------------------------------
class _Val:
    """Imita un tensor mínimo: soporta [0], float(), int() y tolist()."""
    def __init__(self, value):
        self.value = value

    def __getitem__(self, _):
        return self.value

    def tolist(self):
        return list(self.value)


class _Arr:
    """Imita un vector de coordenadas con método tolist()."""
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return list(self.values)


class _Box:
    def __init__(self, cls_id, conf, xyxy):
        self.cls, self.conf, self.xyxy = _Val(cls_id), _Val(conf), _Val(_Arr(xyxy))


class _Result:
    def __init__(self, names, boxes, masks=None):
        self.names, self.boxes, self.masks = names, boxes, masks


class _Masks:
    def __init__(self, polygons):
        self.xy = polygons


class FakeModel:
    """Devuelve siempre las mismas cajas, como si fuera YOLO."""
    def __init__(self, names, boxes):
        self._result = _Result(names, boxes)

    def predict(self, source, conf, verbose, **kwargs):
        self.last_options = {"source": source, "conf": conf, **kwargs}
        return [self._result]


@pytest.fixture
def fake_detector():
    names = {0: "bottle", 1: "person", 2: "remote"}
    boxes = [
        _Box(0, 0.88, [10, 10, 100, 200]),
        _Box(1, 0.95, [150, 20, 300, 300]),
        _Box(2, 0.60, [320, 40, 380, 120]),
    ]
    return WasteDetector(model=FakeModel(names, boxes))


# ---------------------------------------------------------------
# Pruebas con modelo falso
# ---------------------------------------------------------------
def test_detections_are_in_spanish(fake_detector):
    image = np.full((400, 400, 3), 255, dtype=np.uint8)
    dets = fake_detector.detect(image)
    by_en = {d["label_en"]: d for d in dets}
    assert by_en["bottle"]["label_es"] == "botella"
    assert by_en["bottle"]["category"] == "none"
    assert by_en["bottle"]["is_waste"] is False
    assert by_en["person"]["label_es"] == "persona" and by_en["person"]["is_waste"] is False
    assert by_en["remote"]["category"] == "electronic" and by_en["remote"]["is_waste"] is True
    assert dets[0]["confidence"] >= dets[-1]["confidence"]  # ordenadas de mayor a menor


def test_detection_options_reach_model_and_confidence_is_validated(fake_detector):
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    fake_detector.detect(image, conf=0.72, imgsz=416, max_det=25)

    assert fake_detector.model.last_options["conf"] == 0.72
    assert fake_detector.model.last_options["imgsz"] == 416
    assert fake_detector.model.last_options["max_det"] == 25
    assert fake_detector.model.last_options["agnostic_nms"] is True
    assert fake_detector.detect(image, conf=1.1) == []


def test_class_thresholds_filter_confusable_classes_without_lowering_global_confidence():
    model = FakeModel(
        {0: "cell phone", 1: "remote"},
        [
            _Box(0, 0.60, [0, 0, 20, 20]),
            _Box(1, 0.60, [30, 30, 60, 60]),
        ],
    )
    detector = WasteDetector(model=model)

    detections = detector.detect(np.zeros((80, 80, 3), dtype=np.uint8), conf=0.40)

    assert [item["label_en"] for item in detections] == ["remote"]
    assert model.last_options["conf"] == pytest.approx(0.40)
    assert model.last_options["agnostic_nms"] is True


def test_world_vocabulary_contains_only_waste_classes():
    excluded_terms = {
        "person", "face", "hand", "old clothes", "fruit", "vegetable",
        "table", "chair",
    }

    assert WORLD_VOCAB == [item[0] for item in WORLD_ITEMS]
    assert not excluded_terms.intersection(WORLD_VOCAB)
    assert all(category != "none" for _, _, category in WORLD_ITEMS)


def test_segmentation_model_returns_instance_polygons_and_draws_them():
    model = FakeModel(
        {0: "bottle"},
        [_Box(0, 0.9, [10, 10, 110, 110])],
    )
    model.task = "segment"
    model._result = _Result(
        {0: "bottle"},
        [_Box(0, 0.9, [10, 10, 110, 110])],
        _Masks([np.array([[20, 20], [90, 20], [90, 90], [20, 90]], dtype=np.float32)]),
    )
    detector = WasteDetector(model=model)
    image = np.zeros((120, 120, 3), dtype=np.uint8)

    detections = detector.detect(image)
    annotated = draw_detections(image, detections)

    assert detector.supports_segmentation
    assert len(detections[0]["segmentation"]) >= 3
    assert detections[0]["polygon"] == detections[0]["segmentation"]
    assert detections[0]["mask_area"] == pytest.approx(4900.0)
    assert detections[0]["centroid"] == pytest.approx([55.0, 55.0])
    assert model.last_options["retina_masks"] is False
    assert annotated.shape == image.shape
    assert np.any(annotated[50, 50] != image[50, 50])
    assert np.any(annotated[20, 40] != image[20, 40])
    assert tuple(annotated[109, 109]) == (0, 0, 0)


def test_segment_flag_loads_segmentation_model_even_if_world_was_requested(monkeypatch):
    import ultralytics
    from config import SEGMENTATION_FALLBACK_MODEL

    loaded = []

    class FakeSegmentationModel:
        task = "segment"

    def fake_yolo(model_name):
        loaded.append(model_name)
        return FakeSegmentationModel()

    monkeypatch.setattr(ultralytics, "YOLO", fake_yolo)

    detector = WasteDetector(mode="world", segment=True)

    assert detector.supports_segmentation
    assert detector.mode == "segment"
    assert detector.model_source == SEGMENTATION_FALLBACK_MODEL
    assert loaded == [SEGMENTATION_FALLBACK_MODEL]


def test_segmentation_draw_uses_different_color_per_model_class():
    image = np.zeros((100, 160, 3), dtype=np.uint8)
    detections = [
        {
            "label_en": "plastic bottle",
            "label_es": "botella de plástico",
            "category": "plastic",
            "is_waste": True,
            "confidence": 0.9,
            "bbox": [5, 5, 70, 70],
            "polygon": [[10, 10], [65, 10], [65, 65], [10, 65]],
            "centroid": [37, 37],
        },
        {
            "label_en": "glass bottle",
            "label_es": "botella de vidrio",
            "category": "glass",
            "is_waste": True,
            "confidence": 0.9,
            "bbox": [85, 5, 150, 70],
            "polygon": [[90, 10], [145, 10], [145, 65], [90, 65]],
            "centroid": [117, 37],
        },
    ]

    annotated = draw_detections(image, detections, show_labels=False)

    assert tuple(annotated[30, 30]) != tuple(annotated[30, 110])


def test_draw_detections_can_skip_labels_for_live_video():
    image = np.zeros((120, 120, 3), dtype=np.uint8)
    detections = [{
        "category": "plastic",
        "is_waste": True,
        "bbox": [10, 10, 110, 110],
        "segmentation": [[20, 20], [90, 20], [90, 90], [20, 90]],
    }, {
        "category": "glass",
        "is_waste": True,
        "bbox": [2, 2, 16, 16],
    }]

    annotated = draw_detections(image, detections, show_labels=False)

    assert annotated.shape == image.shape
    assert np.any(annotated[50, 50] != image[50, 50])
    assert tuple(annotated[109, 109]) == (0, 0, 0)
    assert np.any(annotated[2, 2] != image[2, 2])


def test_draw_detections_keeps_spanish_labels_inside_frame_edges():
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    detections = [{
        "category": "plastic",
        "is_waste": True,
        "label_es": "botella de plástico",
        "confidence": 0.94,
        "bbox": [112, 0, 120, 40],
        "segmentation": [[112, 0], [119, 0], [119, 40], [112, 40]],
    }]

    annotated = draw_detections(image, detections)

    assert annotated.shape == image.shape
    assert tuple(annotated[4, 119]) == (67, 160, 46)
    assert not np.any(annotated[79, 119] != image[79, 119])


def test_electronics_and_hazardous_items_count_as_waste():
    detector = WasteDetector(model=FakeModel(
        {0: "battery", 1: "cell phone"},
        [_Box(0, 0.9, [0, 0, 20, 20]), _Box(1, 0.9, [30, 30, 60, 60])],
    ))
    detections = detector.detect(np.zeros((80, 80, 3), dtype=np.uint8))

    assert all(item["is_waste"] for item in detections)


def test_draw_detections_keeps_shape(fake_detector):
    image = np.full((400, 400, 3), 255, dtype=np.uint8)
    annotated, dets = fake_detector.detect_from_frame(image)
    assert annotated.shape == image.shape
    assert len(dets) == 3
    assert not np.array_equal(annotated, image)  # se dibujó algo


def test_resolve_label_spanish_and_unknown():
    assert resolve_label("plastic bottle") == ("botella de plástico", "plastic")
    assert resolve_label("vidrio") == ("Vidrio", "glass")
    assert resolve_label("Cartón")[1] == "cardboard"
    assert resolve_label("objeto raro") == ("Sin clasificar", "none")
    assert display_name("plastic") == "Plástico"


def test_every_model_class_has_complete_spanish_metadata():
    assert CLASS_METADATA
    for model_class, metadata in CLASS_METADATA.items():
        assert metadata["label_es"].strip(), model_class
        assert metadata["category"] in CLASS_NAMES_ES, model_class
        assert metadata["category_es"] == CLASS_NAMES_ES[metadata["category"]], model_class
        assert isinstance(metadata["is_waste"], bool), model_class
    assert resolve_class_metadata("bus")["label_es"] == "autobús"
    assert resolve_class_metadata("frisbee")["label_es"] == "disco volador"
    assert resolve_class_metadata("snowboard")["label_es"] == "tabla de nieve"
    assert resolve_class_metadata("unseen-object")["label_es"] == "Sin clasificar"


def test_spanish_aliases_resolve_to_their_canonical_category_without_conflicts():
    assert CLASS_ALIASES is SPANISH_ALIASES
    for alias, category in SPANISH_ALIASES.items():
        metadata = resolve_class_metadata(alias)
        assert metadata["category"] == category, alias
        assert metadata["category_es"] == CLASS_NAMES_ES[category], alias


def test_ambiguous_coco_objects_are_not_forced_into_waste_categories():
    for model_class in ("bottle", "cup", "bowl", "vase", "book", "toothbrush"):
        metadata = resolve_class_metadata(model_class)
        assert metadata["category"] == "none", model_class
        assert metadata["is_waste"] is False, model_class


# ---------------------------------------------------------------
# Pruebas con modelo real (se omiten si no hay modelo/internet)
# ---------------------------------------------------------------
@pytest.fixture(scope="module")
def detector():
    pytest.importorskip("ultralytics")
    det = WasteDetector(str(MODEL_PATH))
    if det.model is None:
        pytest.skip("No se pudo cargar ningún modelo (¿sin internet para descargarlo?)")
    return det


def test_detect_blank_image(detector):
    blank = np.full((640, 640, 3), 255, dtype=np.uint8)
    result = detector.detect(blank)
    assert isinstance(result, list)
    assert all(d["confidence"] < 0.5 for d in result)  # una imagen en blanco no debe dar detecciones seguras


def test_detect_none_image(detector):
    assert detector.detect(None) == []


def test_detect_none_without_model():
    assert WasteDetector(model=FakeModel({}, [])).detect(None) == []


# ---------------------------------------------------------------
# Puntos y gamificación
# ---------------------------------------------------------------
def test_points_below_threshold():
    assert WasteDetector.get_points_for_detection("plastic", POINTS_THRESHOLD - 0.01) == 0
    assert WasteDetector.get_points_for_detection("plastic", 0.95) == POINTS_SYSTEM["plastic"]
    assert WasteDetector.get_points_for_detection("none", 0.99) == 0
    assert WasteDetector.get_points_for_detection("plastic", 0.40, threshold=0.35) == POINTS_SYSTEM["plastic"]


def test_gamification_flow(tmp_path):
    manager = EcoPointsManager(tmp_path / "test.db")
    user_id = manager.get_or_create_user("tester")
    assert manager.get_or_create_user("tester") == user_id  # no duplica usuarios

    manager.add_scan(user_id, "plastic", 150, 0.9, "h1")
    manager.add_scan(user_id, "metal", 200, 0.85, "h2")
    manager.add_scan(user_id, "paper", 100, 0.8, "h3")

    assert manager.get_user_points(user_id) == 450
    assert manager.is_duplicate_scan("h1", user_id) is True
    assert manager.is_duplicate_scan("otro", user_id) is False
    assert manager.get_user_badge(user_id) == "Reciclador Novato"
    assert len(manager.get_user_history(user_id, limit=5)) == 3
    assert manager.get_leaderboard()[0]["username"] == "tester"


def test_impact_metrics(tmp_path):
    from impact import compute_impact

    result = compute_impact({"plastic": 10, "metal": 10, "trash": 10})
    assert result["items"] == 30
    assert result["kg_trash"] == pytest.approx(0.5)
    assert 0 < result["diversion_rate"] < 1
    assert result["co2e_avoided"] > 0
    assert compute_impact({})["diversion_rate"] == 0.0

    manager = EcoPointsManager(tmp_path / "impact.db")
    a, b = manager.get_or_create_user("a"), manager.get_or_create_user("b")
    manager.add_scan(a, "plastic", 150, 0.9, "x1")
    manager.add_scan(a, "plastic", 150, 0.9, "x2")
    manager.add_scan(b, "metal", 200, 0.9, "x3")
    assert manager.get_category_counts(a) == {"plastic": 2}
    assert manager.get_category_counts() == {"plastic": 2, "metal": 1}
