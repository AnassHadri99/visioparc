"""Tests de la recherche automatique des places."""

from __future__ import annotations

import numpy as np
import pytest

from app.layout import find_spaces, in_rows, recurring_places
from app.vision import InputError, check_quality

PARKED = [100.0, 100.0, 60.0, 50.0]


def test_parked_cars_become_places_and_moving_cars_are_ignored() -> None:
    detections = [np.array([PARKED, [200.0 + 90 * i, 300.0, 60.0, 50.0]]) for i in range(5)]
    places = recurring_places(detections, minimum=3)
    assert places.tolist() == [PARKED]


def test_same_place_is_proposed_once() -> None:
    detections = [np.array([[100.0 + shift, 100.0, 60.0, 50.0]]) for shift in (0, 3, 6, 20, 23, 26)]
    assert len(recurring_places(detections, minimum=3)) == 1


def test_no_detection_gives_no_place() -> None:
    assert recurring_places([np.empty((0, 4))] * 5, minimum=3).shape == (0, 4)


def test_reading_order() -> None:
    shuffled = np.array([[300.0, 12, 50, 50], [10, 200, 50, 50], [100, 10, 50, 50]])
    assert in_rows(shuffled)[:, 0].tolist() == [100, 300, 10]


def test_needs_enough_photos_from_one_camera() -> None:
    small, large = np.zeros((480, 640, 3), np.uint8), np.zeros((750, 1000, 3), np.uint8)
    with pytest.raises(InputError, match="entre 5 et 24"):
        find_spaces([small] * 4)
    with pytest.raises(InputError, match="une seule caméra"):
        find_spaces([small] * 4 + [large])


def test_empty_scene_gives_clear_message() -> None:
    with pytest.raises(InputError, match="Aucune place trouvée"):
        find_spaces([np.full((480, 640, 3), 120, np.uint8)] * 5)


def test_quality_refuses_dark_and_blurred_photos() -> None:
    noise = np.random.default_rng(0).integers(0, 255, (480, 640, 3), np.uint8)
    check_quality(noise)
    with pytest.raises(InputError, match="sombre"):
        check_quality(noise // 40)
    with pytest.raises(InputError, match="floue"):
        check_quality(np.full((480, 640, 3), 120, np.uint8))
