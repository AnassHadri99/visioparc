"""Tests des donnees, de l'entrainement et de la regle de promotion."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from ml import data
from ml.promotion import decide
from ml.train import run

RULE = {"min_f1_macro": 0.9, "min_worst_camera_accuracy": 0.8, "min_gain": 0.0}


def scores(f1: float, worst: float = 0.9) -> dict:
    return {"f1_macro": f1, "worst_camera_accuracy": worst}


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """Jeu minuscule : places claires = libres, places sombres = occupees."""
    rows, root = [], tmp_path / "dataset"
    root.mkdir()
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(root / "patches.zip", "w") as archive:
        for split, day, count in (("train", "d1", 128), ("val", "d2", 16), ("test", "d3", 16)):
            for index in range(count):
                label = index % 2
                image = rng.integers(0, 40, (64, 64, 3), np.uint8) + (20 if label else 200)
                path = f"{split}/{index}.png"
                archive.writestr(path, cv2.imencode(".png", image.astype(np.uint8))[1].tobytes())
                rows.append((path, label, "SUNNY", day, 1 + index % 4 // 2, split))
    columns = ["path", "label", "weather", "day", "camera", "split"]
    pd.DataFrame(rows, columns=columns).to_csv(root / "labels.csv", index=False)
    (root / "meta.json").write_text(json.dumps({"version": "DT"}), encoding="utf-8")
    return root


def test_valid_dataset_is_accepted(dataset: Path) -> None:
    data.validate_labels(data.load_labels(dataset))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: t.drop(columns="camera"), "Colonnes manquantes"),
        (lambda t: t.iloc[0:0], "vide"),
        (lambda t: t.assign(label=t["label"].where(t.index != 0)), "manquantes"),
        (lambda t: pd.concat([t, t.head(1)]), "deux fois"),
        (lambda t: t.assign(label=7), "etiquettes"),
        (lambda t: t[t["split"] != "val"], "exactement"),
        (lambda t: t.assign(day="meme jour"), "Fuite"),
        (lambda t: t[(t["split"] != "val") | (t["label"] == 0)], "une classe"),
    ],
)
def test_bad_dataset_is_refused(dataset: Path, change, message: str) -> None:
    with pytest.raises(data.DataValidationError, match=message):
        data.validate_labels(change(data.load_labels(dataset)))


def test_missing_image_is_refused(dataset: Path) -> None:
    with pytest.raises(data.DataValidationError, match="absente"):
        data.load_images(dataset, ["inconnue.png"])


@pytest.mark.parametrize(
    ("candidate", "production", "promoted"),
    [
        (scores(0.95), None, True),
        (scores(0.95), scores(0.95), True),
        (scores(0.97), scores(0.95), True),
        (scores(0.94), scores(0.95), False),
        (scores(0.89), None, False),
        (scores(0.95, worst=0.7), None, False),
    ],
)
def test_promotion_rule(candidate: dict, production: dict | None, promoted: bool) -> None:
    decision = decide(candidate, production, RULE)
    assert decision.promoted is promoted
    assert decision.reasons


def test_training_exports_usable_model(dataset: Path, tmp_path: Path) -> None:
    config = tmp_path / "train.yaml"
    params = {"channels": [4], "epochs": 6, "batch_size": 16, "learning_rate": 0.02, "seed": 0}
    config.write_text(yaml.safe_dump({"name": "CT", "architecture": "SmallCNN", "params": params}))
    pointer = tmp_path / "dataset.dvc"
    pointer.write_text("outs:\n- md5: abc123.dir\n")
    metadata = run(dataset, pointer, config, tmp_path / "out", "commit-test")
    assert (tmp_path / "out" / "model.onnx").stat().st_size > 0
    assert metadata["dvc_hash"] == "abc123.dir"
    assert metadata["dataset_version"] == "DT"
    assert metadata["metrics"]["f1_macro"] > 0.9


def test_unknown_architecture_is_refused() -> None:
    from ml.model import build_model

    with pytest.raises(ValueError, match="Architecture inconnue"):
        build_model("Inconnue", {"channels": [4]})
