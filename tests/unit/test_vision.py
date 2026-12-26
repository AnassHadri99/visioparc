"""Tests unitaires du pretraitement."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from app.vision import InputError, Space, crop_spaces, decode_image, parse_spaces
from tests.conftest import short_id


def encoded(width: int, height: int, extension: str = ".png") -> bytes:
    return cv2.imencode(extension, np.full((height, width, 3), 128, np.uint8))[1].tobytes()


@pytest.mark.parametrize("extension", [".png", ".jpg"])
def test_accepts_jpg_and_png(extension: str) -> None:
    assert decode_image(encoded(640, 480, extension)).shape == (480, 640, 3)


@pytest.mark.parametrize(
    ("content", "status", "code"),
    [
        (b"", 400, "fichier_vide"),
        (b"%PDF-1.7 rapport", 415, "format_refuse"),
        (b"\xff\xd8\xff coupe", 400, "image_illisible"),
        (encoded(100, 80), 422, "image_trop_petite"),
        (encoded(6000, 5000), 413, "image_trop_grande"),
    ],
    ids=short_id,
)
def test_refuses_bad_files(content: bytes, status: int, code: str) -> None:
    with pytest.raises(InputError) as caught:
        decode_image(content)
    assert (caught.value.status, caught.value.code) == (status, code)


def test_crop_keeps_order_and_position() -> None:
    image = np.zeros((400, 400, 3), np.uint8)
    image[:200, 200:] = 255  # seul le quart en haut a droite est blanc
    patches = crop_spaces(image, [Space("P1", 0, 0, 0.5, 0.5), Space("P2", 0.5, 0, 0.5, 0.5)])
    assert patches.shape == (2, 64, 64, 3)
    assert patches[0].max() == 0
    assert patches[1].min() == 255


def test_crop_refuses_tiny_space() -> None:
    with pytest.raises(InputError) as caught:
        crop_spaces(np.zeros((400, 400, 3), np.uint8), [Space("P1", 0, 0, 0.01, 0.01)])
    assert caught.value.code == "place_trop_petite"


def test_parse_spaces_reads_plan() -> None:
    assert parse_spaces('[{"id": "A", "x": 0, "y": 0.1, "w": 0.2, "h": 0.3}]') == [
        Space("A", 0.0, 0.1, 0.2, 0.3)
    ]


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        ("pas du json", "places_invalides"),
        ('[{"id": "A"}]', "places_invalides"),
        ("[]", "aucune_place"),
        (json.dumps([{"id": "A", "x": 0.9, "y": 0, "w": 0.5, "h": 0.1}]), "place_hors_image"),
        (json.dumps([{"id": "A", "x": float("nan"), "y": 0, "w": 0.5, "h": 0.1}]), "place_hors_image"),
        (json.dumps([{"id": "A", "x": 0, "y": 0, "w": 0.1, "h": 0.1}] * 301), "trop_de_places"),
    ],
    ids=short_id,
)
def test_parse_spaces_refuses(raw: str, code: str) -> None:
    with pytest.raises(InputError) as caught:
        parse_spaces(raw)
    assert caught.value.code == code
