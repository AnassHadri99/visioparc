"""Trouve les places d'un parking sans dessin : la ou des voitures se garent souvent.

1. YOLOX-tiny (Apache-2.0) detecte les vehicules sur plusieurs photos de la meme camera.
2. Les positions qui reviennent sur plusieurs photos deviennent des places.
Une voiture qui roule n'apparait qu'une fois au meme endroit : elle est ignoree.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from app.vision import InputError, Space

MODEL = Path(__file__).parent / "models" / "yolox_tiny.onnx"
MIN_PHOTOS, MAX_PHOTOS = 5, 24
CONFIDENCE = 0.3
VEHICLES = [2, 5, 7]  # voiture, bus, camion dans COCO
SAME_PLACE = 0.5
OVERLAP = 0.35
CONTAINED = 0.6


@lru_cache(maxsize=1)
def _session() -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=1)
def _grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    cells, strides = [], []
    for stride in (8, 16, 32):
        count = size // stride
        rows, columns = np.mgrid[:count, :count]
        cells.append(np.stack([columns, rows], 2).reshape(-1, 2))
        strides.append(np.full((count * count, 1), stride))
    return np.concatenate(cells), np.concatenate(strides)


def _suppress(boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    if not len(boxes):
        return boxes
    kept = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.0, 0.5)
    return boxes[np.array(kept).reshape(-1).astype(int)]


def detect(image: np.ndarray) -> np.ndarray:
    """Vehicules sous forme (x, y, largeur, hauteur) en pixels."""
    session = _session()
    size = session.get_inputs()[0].shape[2]
    height, width = image.shape[:2]
    ratio = size / max(height, width)
    small = cv2.resize(image, (int(width * ratio), int(height * ratio)))
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[: small.shape[0], : small.shape[1]] = small
    batch = canvas.transpose(2, 0, 1)[None].astype(np.float32)
    output = session.run(None, {session.get_inputs()[0].name: batch})[0][0]
    cells, strides = _grid(size)
    centers = (output[:, :2] + cells) * strides
    sizes = np.exp(output[:, 2:4]) * strides
    scores = output[:, 4] * output[:, 5:][:, VEHICLES].max(axis=1)
    keep = scores > CONFIDENCE
    return _suppress(np.c_[centers - sizes / 2, sizes][keep] / ratio, scores[keep])


def detect_with_zoom(image: np.ndarray) -> np.ndarray:
    """Ajoute 6 zooms pour voir les petites voitures du fond."""
    height, width = image.shape[:2]
    found, edge = [detect(image)], 6
    tile_width, tile_height = width // 2, int(height * 0.6)
    for top in (0, height - tile_height):
        for left in (0, width // 4, width - tile_width):
            boxes = detect(image[top : top + tile_height, left : left + tile_width])
            right, bottom = boxes[:, 0] + boxes[:, 2], boxes[:, 1] + boxes[:, 3]
            # Une voiture coupee par le bord du zoom est ecartee.
            whole = (
                ((boxes[:, 0] > edge) | (left == 0))
                & ((boxes[:, 1] > edge) | (top == 0))
                & ((right < tile_width - edge) | (left + tile_width >= width))
                & ((bottom < tile_height - edge) | (top + tile_height >= height))
            )
            found.append(boxes[whole] + [left, top, 0, 0])
    boxes = np.concatenate(found)
    return _suppress(boxes, np.ones(len(boxes)))


def _intersection(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    width = np.minimum(box[0] + box[2], boxes[:, 0] + boxes[:, 2]) - np.maximum(box[0], boxes[:, 0])
    height = np.minimum(box[1] + box[3], boxes[:, 1] + boxes[:, 3]) - np.maximum(box[1], boxes[:, 1])
    return np.clip(width, 0, None) * np.clip(height, 0, None)


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    shared = _intersection(box, boxes)
    return shared / (box[2] * box[3] + boxes[:, 2] * boxes[:, 3] - shared)


def recurring_places(detections: list[np.ndarray], minimum: int) -> np.ndarray:
    """Regroupe les vehicules vus au meme endroit sur au moins `minimum` photos."""
    boxes = np.concatenate(detections)
    photo = np.concatenate([np.full(len(found), index) for index, found in enumerate(detections)])
    if not len(boxes):
        return np.empty((0, 4))
    similar = np.stack([_iou(box, boxes) for box in boxes]) > SAME_PLACE
    available = np.ones(len(boxes), bool)
    places: list[np.ndarray] = []
    while available.any():
        counts = [len(set(photo[similar[i] & available])) if available[i] else 0 for i in range(len(boxes))]
        best = int(np.argmax(counts))
        if counts[best] < minimum:
            break
        place = np.median(boxes[similar[best] & available], axis=0)
        places.append(place)
        smaller = np.minimum(place[2] * place[3], boxes[:, 2] * boxes[:, 3])
        available &= (_iou(place, boxes) <= OVERLAP) & (_intersection(place, boxes) / smaller <= CONTAINED)
        available[similar[best]] = False
    return np.array(places).reshape(-1, 4)


def in_rows(places: np.ndarray) -> np.ndarray:
    """Ordre de lecture : rangee par rangee, de gauche a droite."""
    rows: list[list[np.ndarray]] = []
    for place in sorted(places, key=lambda p: p[1] + p[3] / 2):
        center = place[1] + place[3] / 2
        if rows and center - (rows[-1][0][1] + rows[-1][0][3] / 2) < 0.6 * place[3]:
            rows[-1].append(place)
        else:
            rows.append([place])
    return np.array([p for row in rows for p in sorted(row, key=lambda p: p[0])]).reshape(-1, 4)


def find_spaces(images: list[np.ndarray]) -> list[Space]:
    if not MIN_PHOTOS <= len(images) <= MAX_PHOTOS:
        raise InputError(
            422, "nombre_de_photos", f"Envoyez entre {MIN_PHOTOS} et {MAX_PHOTOS} photos de la même caméra."
        )
    if len({image.shape for image in images}) > 1:
        raise InputError(
            422, "cameras_melangees", "Les photos n'ont pas la même taille. Prenez une seule caméra."
        )
    height, width = images[0].shape[:2]
    minimum = max(3, round(0.15 * len(images)))
    places = in_rows(recurring_places([detect_with_zoom(image) for image in images], minimum))
    if not len(places):
        raise InputError(
            422,
            "aucune_place_trouvee",
            "Aucune place trouvée. Envoyez des photos prises à des heures où des voitures sont garées.",
        )
    spaces = []
    for index, (x, y, w, h) in enumerate(places, 1):
        # Le classifieur a appris sur des carres centres sur la place.
        half, cx, cy = 0.45 * max(w, h), x + w / 2, y + h / 2
        left, top = max(0.0, cx - half), max(0.0, cy - half)
        right, bottom = min(float(width), cx + half), min(float(height), cy + half)
        values = (left / width, top / height, (right - left) / width, (bottom - top) / height)
        spaces.append(Space(f"P{index}", *(round(float(value), 4) for value in values)))
    return spaces
