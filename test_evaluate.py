from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from scripts.evaluate import (
    collect_dataset_samples,
    evaluate_dataset,
    main,
)


class _Box:
    def __init__(self, class_id, confidence):
        self.cls = np.array([class_id])
        self.conf = np.array([confidence])


class _Result:
    names = {0: "remote", 1: "cell phone"}

    def __init__(self, boxes):
        self.boxes = boxes


class _FakeModel:
    def __init__(self, predictions):
        self.predictions = predictions
        self.options = []

    def predict(self, source, **options):
        self.options.append(options)
        return [_Result(self.predictions[Path(source).name])]


@pytest.mark.parametrize("create_dataset", [False, True])
def test_missing_or_empty_dataset_reports_warning_without_metrics(
    tmp_path,
    capsys,
    create_dataset,
):
    dataset_path = tmp_path / "dataset" / "prueba"
    if create_dataset:
        dataset_path.mkdir(parents=True)

    result = main([
        "--dataset", str(dataset_path),
        "--model", str(tmp_path / "modelo-inexistente.pt"),
        "--reports", str(tmp_path / "reports"),
    ])

    output = capsys.readouterr().out
    assert result == 0
    assert "no existe o está vacío" in output
    assert "No se calcularon métricas" in output
    assert "Exactitud" not in output
    assert not (tmp_path / "reports").exists()


def test_unknown_folder_class_fails_without_writing_metrics(tmp_path, capsys):
    dataset_path = tmp_path / "dataset" / "prueba" / "clase-desconocida"
    dataset_path.mkdir(parents=True)
    Image.new("RGB", (20, 20), color="white").save(dataset_path / "muestra.jpg")
    reports_path = tmp_path / "reports"

    result = main([
        "--dataset", str(dataset_path.parent),
        "--reports", str(reports_path),
    ])

    assert result == 1
    assert "no existe en el catálogo" in capsys.readouterr().out
    assert not reports_path.exists()


def test_folder_evaluation_writes_class_accuracy_confusions_and_matrix(tmp_path):
    dataset_path = tmp_path / "dataset" / "prueba"
    remote_folder = dataset_path / "control_remoto"
    phone_folder = dataset_path / "teléfono celular"
    remote_folder.mkdir(parents=True)
    phone_folder.mkdir(parents=True)

    filenames = (
        (remote_folder, "control-correcto.jpg"),
        (remote_folder, "control-confundido.jpg"),
        (phone_folder, "telefono-correcto.jpg"),
        (phone_folder, "telefono-sin-deteccion.jpg"),
    )
    for folder, filename in filenames:
        Image.new("RGB", (20, 20), color="white").save(folder / filename)

    model = _FakeModel({
        "control-correcto.jpg": [_Box(0, 0.90)],
        "control-confundido.jpg": [_Box(1, 0.91)],
        "telefono-correcto.jpg": [_Box(1, 0.92)],
        "telefono-sin-deteccion.jpg": [],
    })
    samples = collect_dataset_samples(dataset_path)
    reports_path = tmp_path / "reports"

    summary = evaluate_dataset(
        model,
        samples,
        reports_path,
        confidence=0.40,
        image_size=640,
        device="cpu",
    )

    assert summary["muestras"] == 4
    assert summary["exactitud_general"] == pytest.approx(0.5)
    accuracy = {row["clase"]: row["exactitud"] for row in summary["exactitud_por_clase"]}
    assert accuracy["control remoto"] == pytest.approx(0.5)
    assert accuracy["teléfono celular"] == pytest.approx(0.5)
    assert summary["confusiones_frecuentes"][0] == {
        "clase_real": "control remoto",
        "prediccion": "teléfono celular",
        "cantidad": 1,
    }
    assert any(
        row["prediccion"] == "Sin detección"
        for row in summary["confusiones_frecuentes"]
    )
    assert all(options["agnostic_nms"] for options in model.options)
    assert {
        "evaluation_summary.json",
        "evaluation_per_class.csv",
        "evaluation_confusions.csv",
        "evaluation_confusion_matrix.csv",
        "evaluation_confusion_matrix.png",
    }.issubset({path.name for path in reports_path.iterdir()})
    assert Image.open(reports_path / "evaluation_confusion_matrix.png").size[0] > 0
