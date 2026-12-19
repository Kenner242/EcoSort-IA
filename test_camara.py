"""test_camara.py - Pruebas de la lógica de detectar_camara.py sin cámara. Ejecutar con: pytest -v test_camara.py"""

import numpy as np

from detectar_camara import Stabilizer, best_waste, decision_text, log_row, process_frame
from detector import WasteDetector
from test_detector import FakeModel, _Box


def _detector(cls_name, conf):
    return WasteDetector(model=FakeModel({0: cls_name}, [_Box(0, conf, [10, 10, 100, 200])]))


def test_confirms_after_n_frames_and_only_once():
    det, stab = _detector("plastic bottle", 0.9), Stabilizer(confirm_frames=3)
    frame = np.full((300, 300, 3), 255, dtype=np.uint8)
    events = [process_frame(det, stab, frame)[1] for _ in range(6)]
    assert events[:2] == [None, None]
    assert events[2] is not None and events[2]["category"] == "plastic"
    assert events[3:] == [None, None, None]
    assert stab.confirmed


def test_resets_when_waste_disappears():
    stab = Stabilizer(confirm_frames=2, clear_frames=3)
    waste = best_waste(
        _detector("plastic bottle", 0.9).detect(
            np.full((200, 200, 3), 255, np.uint8)
        )
    )
    stab.update(waste); assert stab.update(waste) is not None
    for _ in range(3):
        stab.update(None)
    assert not stab.confirmed and stab.category is None


def test_stabilizer_requires_same_track_and_stable_label():
    stabilizer = Stabilizer(confirm_frames=2)
    first_track = {
        "track_id": 1,
        "label_en": "plastic bottle",
        "category": "plastic",
        "label_stable": True,
    }
    second_track = {
        "track_id": 2,
        "label_en": "plastic bottle",
        "category": "plastic",
        "label_stable": True,
    }
    uncertain = {
        "track_id": 2,
        "label_en": "none",
        "category": "none",
        "label_stable": False,
    }

    assert stabilizer.update(first_track) is None
    assert stabilizer.update(second_track) is None
    assert stabilizer.update(uncertain) is None
    assert stabilizer.update(second_track) is None
    assert stabilizer.update(second_track) == second_track


def test_non_waste_is_ignored():
    det = _detector("person", 0.95)
    dets = det.detect(np.full((200, 200, 3), 255, np.uint8))
    assert best_waste(dets) is None


def test_unstable_waste_label_is_not_used_for_decisions():
    uncertain = {
        "label_en": "plastic bottle",
        "category": "plastic",
        "is_waste": True,
        "label_stable": False,
        "confidence": 0.95,
    }

    assert best_waste([uncertain]) is None


def test_decision_and_log(tmp_path):
    waste = best_waste(
        _detector("plastic bottle", 0.9).detect(
            np.full((200, 200, 3), 255, np.uint8)
        )
    )
    text = decision_text(waste)
    assert "Reciclables" in text
    log_row(tmp_path / "d.csv", waste, text)
    assert len((tmp_path / "d.csv").read_text(encoding="utf-8").splitlines()) == 2


def test_electronic_and_hazardous_detection_routes_to_review():
    from twin.fusion import decide

    assert "punto limpio" in decision_text({
        "category": "electronic",
        "confidence": 0.9,
    }).lower()
    hazardous = decide("hazardous", 0.9)
    assert hazardous.action == "revisar"
    assert hazardous.bin == "revision"
