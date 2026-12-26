"""Cycle complet du registre MLflow : v1 promue, candidat refuse, v1 conservee."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml
from mlflow.tracking import MlflowClient

from ml import registry
from tests.conftest import MODEL
from tests.unit.test_ml import dataset  # noqa: F401


@pytest.fixture
def candidate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "candidate"
    shutil.copytree(MODEL, folder)
    return folder


def write_scores(folder: Path, f1: float) -> None:
    path = folder / "metadata.json"
    card = json.loads(path.read_text())
    card["validation_metrics"] = {"f1_macro": f1, "accuracy": f1, "worst_camera_accuracy": f1}
    path.write_text(json.dumps(card))


def test_promote_then_refuse(candidate: Path, dataset: Path, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    rule = tmp_path / "rule.yaml"
    rule.write_text(yaml.safe_dump({"min_f1_macro": 0.5, "min_worst_camera_accuracy": 0.5, "min_gain": 0.0}))
    outputs = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    assert registry.download(MlflowClient(), None, tmp_path / "vide") is None

    write_scores(candidate, 0.95)
    first = registry.submit(candidate, dataset, rule, tmp_path / "w1")
    registry.publish_outputs(first)
    assert (first["promoted"], first["version"]) == (True, "v1")
    assert "promoted=true\nversion=v1" in outputs.read_text()
    registry.set_production("v1")

    write_scores(candidate, 0.1)
    second = registry.submit(candidate, dataset, rule, tmp_path / "w2")
    assert (second["promoted"], second["previous"]) == (False, "v1")
    assert MlflowClient().get_run(second["run_id"]).data.tags["promotion"] == "refusee"

    assert registry.download(MlflowClient(), None, tmp_path / "service") == "v1"
    card = json.loads((tmp_path / "service" / "metadata.json").read_text())
    assert (card["model_version"], card["mlflow_run_id"]) == ("v1", first["run_id"])
