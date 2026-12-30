"""Mesures faites avec le code de l'API, donc sur le modele reellement servi."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from app.vision import Classifier
from ml import data


def compute_metrics(labels: pd.DataFrame, predicted: np.ndarray) -> dict[str, float]:
    truth = labels["label"].to_numpy()
    per_camera = [
        accuracy_score(truth[mask], predicted[mask])
        for camera in labels["camera"].unique()
        if (mask := (labels["camera"] == camera).to_numpy()).any()
    ]
    return {
        "f1_macro": round(float(f1_score(truth, predicted, average="macro")), 4),
        "accuracy": round(float(accuracy_score(truth, predicted)), 4),
        "worst_camera_accuracy": round(float(min(per_camera)), 4),
    }


def evaluate(model: Path, dataset: Path, split: str) -> dict[str, float]:
    """`model` est le dossier qui contient model.onnx et metadata.json."""
    labels = data.load_labels(dataset)
    labels = labels[labels["split"] == split].reset_index(drop=True)
    classifier = Classifier(model)
    if classifier.reads_whole_scene:
        if not data.has_scenes(dataset):
            raise data.DataValidationError(
                "V-JEPA a besoin des photos completes : utilisez D3 (scripts/build_scenes.py)."
            )
        predicted = np.empty(len(labels), int)
        for image, spaces, positions in data.scenes(dataset, labels):
            predicted[positions] = classifier.predict(image, spaces).argmax(axis=1)
    else:
        predicted = classifier.predict_patches(data.load_patches(dataset, labels)).argmax(axis=1)
    return compute_metrics(labels, predicted)
