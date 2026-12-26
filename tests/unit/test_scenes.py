"""Chaine V-JEPA testee avec un faux extracteur minuscule, sans telecharger 1,7 Go."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import onnx
import pandas as pd
import pytest
import yaml
from onnx import TensorProto, helper

from app.vision import Classifier, Space, scene_features
from ml import data, vjepa
from ml.evaluate import evaluate
from ml.train import run

HEIGHT, WIDTH = 96, 128


@pytest.fixture
def backbone(tmp_path: Path) -> Path:
    """Moyenne des couleurs par carre de 16 pixels, meme format de sortie que V-JEPA."""
    graph = helper.make_graph(
        [
            helper.make_node("AveragePool", ["photo"], ["pooled"], kernel_shape=[16, 16], strides=[16, 16]),
            helper.make_node("Transpose", ["pooled"], ["features"], perm=[0, 2, 3, 1]),
        ],
        "faux-vjepa",
        [helper.make_tensor_value_info("photo", TensorProto.FLOAT, [1, 3, HEIGHT, WIDTH])],
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 6, 8, 3])],
    )
    path = tmp_path / "backbone.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10), path)
    return path


@pytest.fixture
def scenes(tmp_path: Path) -> Path:
    """Photos avec 4 places : les places sombres sont occupees."""
    root, rows = tmp_path / "scenes", []
    root.mkdir()
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(root / "photos.zip", "w") as archive:
        for split, day, count in (("train", "d1", 12), ("val", "d2", 4), ("test", "d3", 4)):
            for index in range(count):
                image = np.full((480, 640, 3), 128, np.uint8)
                for slot in range(4):
                    label = int(rng.integers(0, 2)) if slot > 1 else slot
                    image[120:360, slot * 160 : slot * 160 + 160] = 30 if label else 220
                    rows.append(
                        (f"{split}{index}#{slot}", label, "SUNNY", day, 1, split)
                        + (f"{split}{index}.png", slot * 0.25, 0.25, 0.25, 0.5)
                    )
                archive.writestr(f"{split}{index}.png", cv2.imencode(".png", image)[1].tobytes())
    columns = ["path", "label", "weather", "day", "camera", "split", "photo", "x", "y", "w", "h"]
    pd.DataFrame(rows, columns=columns).to_csv(root / "labels.csv", index=False)
    (root / "meta.json").write_text(json.dumps({"version": "DS", "kind": "scenes"}))
    return root


def write_config(path: Path, architecture: str, params: dict) -> Path:
    path.write_text(yaml.safe_dump({"name": "CT", "architecture": architecture, "params": params}))
    return path


def test_features_follow_the_place_position(backbone: Path) -> None:
    import onnxruntime as ort

    image = np.zeros((480, 640, 3), np.uint8)
    image[:, 320:] = (0, 0, 255)  # moitie droite rouge en BGR
    values = scene_features(
        ort.InferenceSession(str(backbone)), image, [Space("A", 0, 0, 0.4, 1), Space("B", 0.6, 0, 0.4, 1)]
    )
    assert values.shape == (2, 12)
    assert values[0].max() == 0
    assert values[1].reshape(4, 3).tolist() == [[255, 0, 0]] * 4


def test_vjepa_training_and_serving(scenes: Path, backbone: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(vjepa, "prepare_backbone", lambda *_: backbone)
    config = write_config(
        tmp_path / "c.yaml", "VJepa21Head", {"height": HEIGHT, "width": WIDTH, "strength": 1.0}
    )
    card = run(scenes, tmp_path / "absent", config, tmp_path / "model", "commit")
    assert (card["architecture"], card["dvc_hash"]) == ("VJepa21Head", "non-suivi")
    assert card["metrics"]["f1_macro"] == 1.0
    classifier = Classifier(tmp_path / "model")
    assert classifier.reads_whole_scene
    dark_then_light = np.full((480, 640, 3), 220, np.uint8)
    dark_then_light[:, :320] = 30
    answer = classifier.predict(dark_then_light, [Space("A", 0, 0, 0.4, 1), Space("B", 0.6, 0, 0.4, 1)])
    assert answer.argmax(axis=1).tolist() == [1, 0]
    assert np.allclose(answer.sum(axis=1), 1)


def test_small_network_also_learns_from_scenes(scenes: Path, tmp_path: Path) -> None:
    """Necessaire pour comparer v3 et V-JEPA sur les memes photos."""
    params = {"channels": [4], "epochs": 8, "batch_size": 8, "learning_rate": 0.02, "seed": 0}
    config = write_config(tmp_path / "c.yaml", "SmallCNN", params)
    run(scenes, tmp_path / "absent", config, tmp_path / "model", "commit")
    assert evaluate(tmp_path / "model", scenes, "test")["f1_macro"] > 0.8


def test_vjepa_refuses_cropped_dataset(tmp_path: Path) -> None:
    (tmp_path / "meta.json").write_text(json.dumps({"version": "D2", "kind": "patches"}))
    with pytest.raises(data.DataValidationError, match="photos completes"):
        vjepa.train_vjepa_head(tmp_path, {"params": {}}, tmp_path)


def test_corrupted_download_is_removed(tmp_path: Path) -> None:
    path = tmp_path / "poids.pt"
    path.write_bytes(b"faux")
    with pytest.raises(RuntimeError, match="Empreinte inattendue"):
        vjepa.check_hash(path, vjepa.WEIGHTS_SHA256)
    assert not path.exists()
