import time

import cv2
import numpy as np
import pytest

from video_stream import (
    CameraReader,
    DetectionTracker,
    DetectionWorker,
    DetectorLoader,
    compose_live_preview,
    encode_preview,
)


class _FakeDetector:
    def __init__(self):
        self.observed = []

    def detect(self, image, **kwargs):
        self.observed.append((image.shape[:2], float(image.mean())))
        self.options = kwargs
        return [{
            "class_name": "plastic",
            "category": "plastic",
            "label_en": "plastic bottle",
            "label_es": "botella de plástico",
            "category_es": "Plástico",
            "is_waste": True,
            "confidence": 0.9,
            "bbox": [10, 5, 30, 25],
            "segmentation": [[10, 5], [30, 5], [30, 25], [10, 25]],
            "polygon": [[10, 5], [30, 5], [30, 25], [10, 25]],
            "mask_area": 400.0,
            "centroid": [20.0, 15.0],
        }]


def _wait_for_result(worker, timeout=2.0, min_version=1):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result, version, error = worker.latest()
        if version >= min_version:
            return result, version, error
        time.sleep(0.01)
    raise AssertionError("El trabajador no produjo un resultado a tiempo.")


def _detection(label_en, confidence, bbox, segmentation=None):
    return {
        "label_en": label_en,
        "label_es": label_en,
        "category": "none",
        "category_es": "Sin clasificar",
        "class_name": "none",
        "is_waste": False,
        "confidence": confidence,
        "bbox": bbox,
        "segmentation": segmentation,
    }


def test_detector_loader_does_not_block_and_returns_cached_result():
    import threading

    release = threading.Event()
    expected = object()

    def factory():
        release.wait(timeout=2)
        return expected

    loader = DetectorLoader(factory).start()
    detector, done, error = loader.latest()
    assert detector is None
    assert not done
    assert error is None

    release.set()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        detector, done, error = loader.latest()
        if done:
            break
        time.sleep(0.01)

    assert done
    assert detector is expected
    assert error is None


def test_detector_loader_surfaces_factory_errors():
    loader = DetectorLoader(
        lambda: (_ for _ in ()).throw(RuntimeError("modelo no disponible"))
    ).start()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        _detector, done, error = loader.latest()
        if done:
            break
        time.sleep(0.01)

    assert done
    assert error == "modelo no disponible"


def test_camera_device_open_runs_outside_the_calling_thread(monkeypatch):
    import threading

    allow_open = threading.Event()
    opened = threading.Event()

    class FakeCapture:
        def isOpened(self):
            return True

        def set(self, *_args):
            return True

        def read(self):
            opened.set()
            return False, None

        def release(self):
            pass

    def slow_open(_index, _backend):
        allow_open.wait(timeout=2)
        return FakeCapture()

    monkeypatch.setattr(cv2, "VideoCapture", slow_open)
    reader = CameraReader(0, 640, 480)
    started = time.monotonic()
    reader.start()

    assert time.monotonic() - started < 0.1
    assert reader.opening
    allow_open.set()
    try:
        assert opened.wait(timeout=1)
        deadline = time.monotonic() + 1
        while reader.opening and time.monotonic() < deadline:
            time.sleep(0.01)
        assert reader.opened
        assert reader.error is None
    finally:
        reader.stop()


def test_preview_is_resized_and_jpeg_encoded():
    frame = np.zeros((480, 1280, 3), dtype=np.uint8)

    encoded = encode_preview(frame, max_width=640, quality=72)
    decoded = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)

    assert decoded.shape == (240, 640, 3)


def test_live_preview_draws_latest_masks_on_current_camera_frame():
    frame = np.full((80, 100, 3), 25, dtype=np.uint8)
    detections = [{
        **_detection("plastic bottle", 0.9, [10, 10, 60, 60]),
        "label_es": "botella de plástico",
        "category": "plastic",
        "category_es": "Plástico",
        "is_waste": True,
        "label_stable": True,
        "segmentation": [[15, 15], [55, 15], [55, 55], [15, 55]],
    }]

    preview = compose_live_preview(frame, detections)

    assert preview.shape == frame.shape
    assert not np.array_equal(preview, frame)
    assert np.array_equal(frame, np.full((80, 100, 3), 25, dtype=np.uint8))


def test_live_preview_can_hide_masks_without_mutating_detection_geometry():
    frame = np.zeros((80, 100, 3), dtype=np.uint8)
    detection = {
        **_detection("plastic bottle", 0.9, [10, 10, 60, 60]),
        "label_es": "botella de plástico",
        "category": "plastic",
        "is_waste": True,
        "polygon": [[15, 15], [55, 15], [55, 55], [15, 55]],
        "segmentation": [[15, 15], [55, 15], [55, 55], [15, 55]],
        "centroid": [35, 35],
    }

    preview = compose_live_preview(
        frame,
        [detection],
        show_segmentation=False,
    )

    assert not np.array_equal(preview, frame)
    assert detection["polygon"] is not None
    assert detection["segmentation"] is not None


def test_live_preview_hides_non_waste_and_keeps_uncertain_waste_visible():
    frame = np.zeros((80, 100, 3), dtype=np.uint8)
    person = {
        **_detection("person", 0.95, [10, 10, 60, 60]),
        "label_es": "persona",
        "is_waste": False,
    }
    uncertain_waste = {
        **_detection("plastic bottle", 0.60, [10, 10, 60, 60]),
        "label_es": "Sin clasificar",
        "category": "none",
        "is_waste": False,
        "is_waste_candidate": True,
        "label_stable": False,
    }

    hidden = compose_live_preview(frame, [person])
    visible_uncertain = compose_live_preview(frame, [uncertain_waste])
    visible_person = compose_live_preview(frame, [person], show_non_waste=True)

    assert np.array_equal(hidden, frame)
    assert not np.array_equal(visible_uncertain, frame)
    assert not np.array_equal(visible_person, frame)


def test_tracker_stabilizes_weighted_label_and_keeps_current_mask_with_track():
    tracker = DetectionTracker()
    boxes = [
        [10, 10, 60, 60],
        [11, 10, 61, 60],
        [12, 10, 62, 60],
    ]

    first = tracker.update([_detection("plastic bottle", 0.70, boxes[0])])[0]
    second = tracker.update([_detection("plastic bottle", 0.75, boxes[1])])[0]
    third = tracker.update([
        _detection(
            "plastic bottle",
            0.80,
            boxes[2],
            segmentation=[[12, 10], [62, 10], [62, 60]],
        )
    ])[0]

    assert first["label_es"] == "Sin clasificar"
    assert second["label_stable"] is False
    assert third["track_id"] == first["track_id"] == second["track_id"]
    assert third["label_stable"] is True
    assert third["label_es"] == "botella de plástico"
    assert third["category"] == "plastic"
    assert third["confidence"] == pytest.approx(0.75)
    assert third["segmentation"] == [[12, 10], [62, 10], [62, 60]]

    conflicting = tracker.update([
        _detection("glass bottle", 0.99, [13, 10, 63, 60])
    ])[0]
    assert conflicting["track_id"] == third["track_id"]
    assert conflicting["label_es"] == "botella de plástico"
    assert conflicting["label_stable"] is True


def test_tracker_returns_gray_unclassified_for_disagreement_or_low_confidence():
    tracker = DetectionTracker()

    tracker.update([_detection("remote", 0.80, [0, 0, 40, 40])])
    disagreement = tracker.update([
        _detection("cell phone", 0.90, [1, 0, 41, 40])
    ])[0]
    assert disagreement["label_es"] == "Sin clasificar"
    assert disagreement["category"] == "none"
    assert disagreement["is_waste"] is False
    assert disagreement["is_waste_candidate"] is True
    assert disagreement["label_stable"] is False

    low_confidence_tracker = DetectionTracker()
    low_confidence = None
    for offset in range(3):
        low_confidence = low_confidence_tracker.update([
            _detection("plastic bottle", 0.50, [offset, 0, 40 + offset, 40])
        ])[0]
    assert low_confidence["label_es"] == "Sin clasificar"
    assert low_confidence["label_stable"] is False

    weighted_tracker = DetectionTracker()
    weighted = None
    labels = [
        ("remote", 0.80),
        ("remote", 0.80),
        ("remote", 0.80),
        ("remote", 0.80),
        ("cell phone", 0.99),
        ("cell phone", 0.99),
        ("cell phone", 0.99),
    ]
    for label, confidence in labels:
        weighted = weighted_tracker.update([
            _detection(label, confidence, [0, 0, 40, 40])
        ])[0]
    assert weighted["label_es"] == "Sin clasificar"
    assert weighted["label_stable"] is False


def test_tracker_shows_generic_coco_waste_objects_as_unclassified_candidates():
    tracker = DetectionTracker()
    detection = None
    for offset in range(3):
        detection = tracker.update([
            _detection("bottle", 0.85, [10 + offset, 10, 60 + offset, 60])
        ])[0]

    assert detection["label_stable"] is True
    assert detection["label_es"] == "Botella · sin clasificar"
    assert detection["category"] == "none"
    assert detection["is_waste"] is False
    assert detection["is_waste_candidate"] is True


def test_tracker_does_not_keep_person_visible_as_waste_candidate():
    tracker = DetectionTracker()
    detections = None
    for offset in range(3):
        detections = tracker.update([
            _detection("bottle", 0.85, [10 + offset, 10, 60 + offset, 60]),
            _detection("person", 0.95, [100 + offset, 10, 150 + offset, 80]),
        ])

    assert detections[0]["is_waste_candidate"] is True
    assert detections[1]["label_es"] == "persona"
    assert detections[1]["is_waste_candidate"] is False


def test_tracker_assigns_distinct_ids_to_non_overlapping_objects():
    tracker = DetectionTracker()
    detections = tracker.update([
        _detection("plastic bottle", 0.8, [0, 0, 30, 30]),
        _detection("glass bottle", 0.8, [100, 100, 130, 130]),
    ])

    assert detections[0]["track_id"] != detections[1]["track_id"]


def test_worker_resizes_for_inference_and_maps_boxes_to_source_frame():
    detector = _FakeDetector()
    worker = DetectionWorker(detector, analysis_width=80)
    frame = np.full((120, 160, 3), 100, dtype=np.uint8)
    try:
        worker.submit(frame)
        worker.start()
        snapshot, version, error = _wait_for_result(worker)
        for expected_version in (2, 3):
            worker.submit(frame)
            snapshot, version, error = _wait_for_result(
                worker,
                min_version=expected_version,
            )
    finally:
        worker.stop()

    assert error is None
    assert version == 3
    assert detector.observed[0][0] == (60, 80)
    assert snapshot.annotated.shape == frame.shape
    assert snapshot.detections[0]["bbox"] == [20.0, 10.0, 60.0, 50.0]
    assert snapshot.best["category"] == "plastic"
    assert snapshot.detections[0]["segmentation"] == [
        [20.0, 10.0], [60.0, 10.0], [60.0, 50.0], [20.0, 50.0]
    ]
    assert snapshot.detections[0]["polygon"] == [
        [20.0, 10.0], [60.0, 10.0], [60.0, 50.0], [20.0, 50.0]
    ]
    assert snapshot.detections[0]["mask_area"] == pytest.approx(1600.0)
    assert snapshot.detections[0]["centroid"] == pytest.approx([40.0, 30.0])
    assert snapshot.detections[0]["label_stable"] is True
    assert detector.options["imgsz"] == 80
    assert detector.options["conf"] == pytest.approx(0.4)


def test_worker_draws_stable_generic_bottle_label_without_classifying_material():
    class GenericCocoDetector:
        def detect(self, _image, **_kwargs):
            return [{
                "class_name": "none",
                "category": "none",
                "label_en": "bottle",
                "label_es": "botella",
                "category_es": "Sin clasificar",
                "is_waste": False,
                "confidence": 0.85,
                "bbox": [10, 10, 60, 60],
                "segmentation": [[10, 10], [60, 10], [60, 60], [10, 60]],
            }]

    frame = np.zeros((80, 80, 3), dtype=np.uint8)
    worker = DetectionWorker(GenericCocoDetector(), analysis_width=80)
    try:
        worker.submit(frame)
        worker.start()
        snapshot, version, error = _wait_for_result(worker)
        for expected_version in (2, 3):
            worker.submit(frame)
            snapshot, version, error = _wait_for_result(
                worker,
                min_version=expected_version,
            )
    finally:
        worker.stop()

    detection = snapshot.detections[0]
    assert error is None
    assert version == 3
    assert detection["label_es"] == "Botella · sin clasificar"
    assert detection["is_waste_candidate"] is True
    assert detection["is_waste"] is False
    assert snapshot.best is None
    assert not np.array_equal(snapshot.annotated, frame)


@pytest.mark.parametrize(
    ("show_non_waste", "should_draw"),
    [(False, False), (True, True)],
)
def test_worker_hides_non_waste_by_default_without_using_it_for_decisions(
    show_non_waste,
    should_draw,
):
    class NonWasteDetector:
        def detect(self, _image, **_kwargs):
            return [{
                "class_name": "none",
                "category": "none",
                "label_en": "person",
                "label_es": "persona",
                "category_es": "Sin clasificar",
                "is_waste": False,
                "confidence": 0.9,
                "bbox": [5, 5, 40, 40],
                "segmentation": None,
            }]

    frame = np.zeros((60, 60, 3), dtype=np.uint8)
    worker = DetectionWorker(
        NonWasteDetector(),
        analysis_width=60,
        show_non_waste=show_non_waste,
    )
    try:
        worker.submit(frame)
        worker.start()
        snapshot, _version, error = _wait_for_result(worker)
    finally:
        worker.stop()

    assert error is None
    assert snapshot.best is None
    assert len(snapshot.detections) == 1
    assert bool(np.any(snapshot.annotated != frame)) is should_draw


def test_worker_keeps_only_the_most_recent_unprocessed_frame():
    detector = _FakeDetector()
    worker = DetectionWorker(detector, analysis_width=80)
    worker.submit(np.full((120, 160, 3), 10, dtype=np.uint8))
    worker.submit(np.full((120, 160, 3), 200, dtype=np.uint8))
    try:
        worker.start()
        _wait_for_result(worker)
    finally:
        worker.stop()

    assert len(detector.observed) == 1
    assert detector.observed[0][1] == pytest.approx(200)


def test_worker_rejects_non_positive_analysis_width():
    with pytest.raises(ValueError, match="mayor que cero"):
        DetectionWorker(_FakeDetector(), analysis_width=0)


def test_worker_surfaces_inference_errors():
    class BrokenDetector:
        def detect(self, _image, **_kwargs):
            raise RuntimeError("inferencia fallida")

    worker = DetectionWorker(BrokenDetector(), analysis_width=80)
    try:
        worker.submit(np.zeros((40, 60, 3), dtype=np.uint8))
        worker.start()
        _snapshot, version, error = _wait_for_result(worker)
    finally:
        worker.stop()

    assert version == 1
    assert error == "inferencia fallida"
