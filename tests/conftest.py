from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).parent.parent
MODEL = ROOT / "tests" / "fixtures" / "model"
DEMO = ROOT / "app" / "demo"


def short_id(value: object) -> str | None:
    """Nom court pour les contenus longs : Windows refuse les noms de test trop longs."""
    if isinstance(value, bytes):
        return f"{len(value)}-octets"
    return f"{len(value)}-caracteres" if isinstance(value, str) and len(value) > 60 else None


@pytest.fixture(scope="session")
def demo() -> list[dict]:
    return json.loads((DEMO / "parkings.json").read_text(encoding="utf-8"))


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """API complete avec un vrai modele ONNX (v0-test)."""
    monkeypatch.setenv("MODEL_DIR", str(MODEL))
    from app.main import app

    with TestClient(app) as session:
        yield session
