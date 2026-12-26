"""Tests d'integration : API et vrai modele ONNX ensemble."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.conftest import DEMO, short_id

PARKING = "allee-centrale"


def send(client: TestClient, content: bytes, **form: str):
    return client.post("/predict", files={"photo": ("photo.jpg", content)}, data=form)


def photo(demo: list[dict], parking: int = 0, sample: int = 0) -> bytes:
    return (DEMO / demo[parking]["samples"][sample]["file"]).read_bytes()


def test_valid_photo_returns_prediction_and_version(client: TestClient, demo: list[dict]) -> None:
    answer = send(client, photo(demo), parking_id=PARKING)
    assert answer.status_code == 200
    body = answer.json()
    assert body["model_version"] == "v0-test"
    assert body["total"] == 46 == body["free"] + body["occupied"] == len(body["places"])


def test_model_agrees_with_ground_truth(client: TestClient, demo: list[dict]) -> None:
    """Sur toutes les photos de demonstration, au moins 85 % des places sont justes."""
    right = total = 0
    for parking in demo:
        for sample in parking["samples"]:
            content = (DEMO / sample["file"]).read_bytes()
            for place in send(client, content, parking_id=parking["id"]).json()["places"]:
                total += 1
                right += (place["state"] == "occupee") == bool(sample["truth"][place["id"]])
    assert total > 300
    assert right / total >= 0.85


def test_custom_plan(client: TestClient, demo: list[dict]) -> None:
    plan = json.dumps(demo[0]["spaces"][:3])
    body = send(client, photo(demo), spaces=plan).json()
    assert [place["id"] for place in body["places"]] == ["P1", "P2", "P3"]


@pytest.mark.parametrize(
    ("content", "form", "status", "code"),
    [
        (b"", {"parking_id": PARKING}, 400, "fichier_vide"),
        (b"bonjour", {"parking_id": PARKING}, 415, "format_refuse"),
        (None, {"parking_id": "inconnu"}, 404, "parking_inconnu"),
        (None, {}, 422, "aucune_place"),
        (b"\xff\xd8\xff" + b"0" * (10 * 1024 * 1024), {"parking_id": PARKING}, 413, "fichier_trop_lourd"),
    ],
    ids=short_id,
)
def test_invalid_then_valid(
    client: TestClient, demo: list[dict], content: bytes | None, form: dict, status: int, code: str
) -> None:
    refused = send(client, photo(demo) if content is None else content, **form)
    assert (refused.status_code, refused.json()["code"]) == (status, code)
    assert refused.json()["message"]
    assert send(client, photo(demo), parking_id=PARKING).status_code == 200


def test_missing_photo(client: TestClient) -> None:
    answer = client.post("/predict", data={"parking_id": PARKING})
    assert (answer.status_code, answer.json()["code"]) == (400, "photo_absente")


def test_photo_from_another_camera_is_refused(client: TestClient) -> None:
    portrait = cv2.imencode(".jpg", np.zeros((900, 500, 3), np.uint8))[1].tobytes()
    answer = send(client, portrait, parking_id=PARKING)
    assert (answer.status_code, answer.json()["code"]) == (422, "mauvaise_camera")


def test_driver_status_follows_last_photo(client: TestClient, demo: list[dict]) -> None:
    assert client.get(f"/parkings/{PARKING}/status").status_code == 404
    result = send(client, photo(demo), parking_id=PARKING).json()
    assert client.get(f"/parkings/{PARKING}/status").json()["free"] == result["free"]


def test_health_and_card_match_prediction(client: TestClient, demo: list[dict]) -> None:
    version = send(client, photo(demo), parking_id=PARKING).json()["model_version"]
    assert client.get("/health").json()["model_version"] == version
    card = client.get("/model-card").json()
    assert card["model_version"] == version
    assert {
        "architecture",
        "config",
        "params",
        "dataset_version",
        "dvc_hash",
        "git_commit",
        "mlflow_run_id",
        "metrics",
    } <= set(card)


def test_metrics_count_refusals(client: TestClient) -> None:
    send(client, b"bonjour", parking_id=PARKING)
    text = client.get("/metrics").text
    assert 'visioparc_rejected_inputs_total{reason="format_refuse"}' in text
    assert 'route="/predict",status="415"' in text


def test_public_list_hides_ground_truth(client: TestClient) -> None:
    assert all("truth" not in s for p in client.get("/parkings").json() for s in p["samples"])


@pytest.mark.parametrize("url", ["/", "/conducteur"])
def test_pages_are_served(client: TestClient, url: str) -> None:
    assert "VisioParc" in client.get(url).text


def frames(demo: list[dict], count: int) -> list[tuple]:
    day = demo[0]["day"]
    chosen = [day[round(i * (len(day) - 1) / (count - 1))]["file"] for i in range(count)]
    return [("photos", (name, (DEMO / name).read_bytes())) for name in chosen]


def test_layout_finds_most_places_without_drawing(client: TestClient, demo: list[dict]) -> None:
    body = client.post("/layout", files=frames(demo, 12)).json()
    found = 0
    for real in demo[0]["spaces"]:
        distances = [
            np.hypot(
                (p["x"] + p["w"] / 2 - real["x"] - real["w"] / 2) / real["w"],
                (p["y"] + p["h"] / 2 - real["y"] - real["h"] / 2) / real["h"],
            )
            for p in body["spaces"]
        ]
        found += min(distances) < 0.5
    assert found >= 0.85 * len(demo[0]["spaces"])
    # Le plan propose est directement utilisable par /predict.
    answer = send(client, photo(demo), spaces=json.dumps(body["spaces"]))
    assert answer.status_code == 200
    assert answer.json()["total"] == body["total"]


@pytest.mark.parametrize(
    ("count", "status", "code"), [(0, 400, "photo_absente"), (3, 422, "nombre_de_photos")]
)
def test_layout_refuses_too_few_photos(
    client: TestClient, demo: list[dict], count: int, status: int, code: str
) -> None:
    answer = client.post("/layout", files=frames(demo, count) if count else None)
    assert (answer.status_code, answer.json()["code"]) == (status, code)


def test_layout_refuses_too_many_photos(client: TestClient) -> None:
    answer = client.post("/layout", files=[("photos", ("p.jpg", b"x"))] * 25)
    assert answer.json()["code"] == "nombre_de_photos"


def test_layout_ignores_dark_photos(client: TestClient, demo: list[dict]) -> None:
    dark = cv2.imencode(".jpg", np.zeros((750, 1000, 3), np.uint8))[1].tobytes()
    answer = client.post("/layout", files=[("photos", ("nuit.jpg", dark))] * 6)
    assert answer.json()["code"] == "nombre_de_photos"


def test_dark_photo_is_refused(client: TestClient) -> None:
    dark = cv2.imencode(".jpg", np.zeros((750, 1000, 3), np.uint8))[1].tobytes()
    assert send(client, dark, parking_id=PARKING).json()["code"] == "image_trop_sombre"
