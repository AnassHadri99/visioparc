"""Pretraitement et inference : une photo et des places donnent une reponse par place."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

PATCH_SIZE = 64
SCENE_POINTS = (0.3, 0.7)
MIN_WIDTH, MIN_HEIGHT = 320, 240
MIN_SPACE_PIXELS = 12
MAX_SPACES = 300
MAX_PIXELS = 25_000_000
MIN_BRIGHTNESS = 15  # sur 255
MIN_SHARPNESS = 15  # variance du laplacien, image ramenee a 640x480


class InputError(ValueError):
    """Entree refusee. Le message explique a l'utilisateur comment corriger."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


@dataclass(frozen=True)
class Space:
    """Place de parking, en fractions (0 a 1) de la largeur et de la hauteur."""

    id: str
    x: float
    y: float
    w: float
    h: float


def decode_image(content: bytes) -> np.ndarray:
    if not content:
        raise InputError(400, "fichier_vide", "Le fichier est vide. Ajoutez une photo du parking.")
    if not (content.startswith(b"\xff\xd8\xff") or content.startswith(b"\x89PNG\r\n\x1a\n")):
        raise InputError(415, "format_refuse", "Format non accepté. Envoyez une image JPG ou PNG.")
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise InputError(400, "image_illisible", "Image abîmée. Exportez-la à nouveau puis réessayez.")
    height, width = image.shape[:2]
    if width < MIN_WIDTH or height < MIN_HEIGHT:
        raise InputError(
            422,
            "image_trop_petite",
            f"Image trop petite ({width}x{height}). Envoyez la photo d'origine, "
            f"au moins {MIN_WIDTH}x{MIN_HEIGHT} pixels.",
        )
    if width * height > MAX_PIXELS:
        raise InputError(413, "image_trop_grande", "Image trop grande. Réduisez-la à 25 Mpx maximum.")
    return image


def check_quality(image: np.ndarray) -> None:
    """Refuse les photos inutilisables : le client n'a pas a les trier lui-meme."""
    grey = cv2.cvtColor(cv2.resize(image, (640, 480), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    if grey.mean() < MIN_BRIGHTNESS:
        raise InputError(422, "image_trop_sombre", "Photo trop sombre. Attendez l'image suivante.")
    if cv2.Laplacian(grey, cv2.CV_64F).var() < MIN_SHARPNESS:
        raise InputError(422, "image_floue", "Photo floue. Nettoyez ou réglez la caméra.")


def parse_spaces(raw: str) -> list[Space]:
    try:
        items = json.loads(raw)
        spaces = [Space(str(i["id"])[:20], *(float(i[key]) for key in ("x", "y", "w", "h"))) for i in items]
    except (ValueError, KeyError, TypeError) as error:
        raise InputError(
            422, "places_invalides", "Le plan des places est illisible. Redessinez les places."
        ) from error
    if not spaces:
        raise InputError(422, "aucune_place", "Dessinez d'abord au moins une place sur la photo.")
    if len(spaces) > MAX_SPACES:
        raise InputError(422, "trop_de_places", f"Maximum {MAX_SPACES} places par photo.")
    for space in spaces:
        inside = (
            0 <= space.x < 1
            and 0 <= space.y < 1
            and 0 < space.w <= 1
            and 0 < space.h <= 1
            and space.x + space.w <= 1.02
            and space.y + space.h <= 1.02
        )
        if not inside:
            raise InputError(422, "place_hors_image", f"La place {space.id} sort de la photo. Redessinez-la.")
    return spaces


def crop_spaces(image: np.ndarray, spaces: list[Space]) -> np.ndarray:
    """Decoupe chaque place en 64x64, comme pendant l'entrainement."""
    height, width = image.shape[:2]
    patches = np.empty((len(spaces), PATCH_SIZE, PATCH_SIZE, 3), np.uint8)
    for index, space in enumerate(spaces):
        left, top = round(space.x * width), round(space.y * height)
        right, bottom = round((space.x + space.w) * width), round((space.y + space.h) * height)
        patch = image[top:bottom, left:right]
        if min(patch.shape[:2]) < MIN_SPACE_PIXELS:
            raise InputError(
                422, "place_trop_petite", f"La place {space.id} est trop petite. Agrandissez-la."
            )
        patches[index] = cv2.resize(patch, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA)
    return patches


def scene_features(session: ort.InferenceSession, image: np.ndarray, spaces: list[Space]) -> np.ndarray:
    """Lit la photo entiere avec V-JEPA, puis garde 4 points par place : (N, 4 x canaux)."""
    entry = session.get_inputs()[0]
    height, width = entry.shape[2:]
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    batch = resized.transpose(2, 0, 1)[None].astype(np.float32)
    grid = session.run(None, {entry.name: batch})[0][0]
    rows, columns = grid.shape[:2]
    points = [
        ((space.x + space.w * u) * columns - 0.5, (space.y + space.h * v) * rows - 0.5)
        for space in spaces
        for v in SCENE_POINTS
        for u in SCENE_POINTS
    ]
    x, y = np.array(points, np.float32).T
    x, y = np.clip(x, 0, columns - 1), np.clip(y, 0, rows - 1)
    left, top = np.floor(x).astype(int), np.floor(y).astype(int)
    right, bottom = np.minimum(left + 1, columns - 1), np.minimum(top + 1, rows - 1)
    dx, dy = (x - left)[:, None], (y - top)[:, None]
    values = (grid[top, left] * (1 - dx) + grid[top, right] * dx) * (1 - dy) + (
        grid[bottom, left] * (1 - dx) + grid[bottom, right] * dx
    ) * dy
    return values.reshape(len(spaces), -1)


class Classifier:
    """Modele et sa fiche, charges une fois au demarrage.

    Deux familles : un petit reseau qui regarde chaque place decoupee, ou V-JEPA qui regarde
    la photo entiere, suivi d'une tete legere (fichier head.npz).
    """

    def __init__(self, folder: Path) -> None:
        self.metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        head = folder / "head.npz"
        self.head = dict(np.load(head)) if head.exists() else None
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.environ.get("MODEL_THREADS", 2)) if head.exists() else 1
        self.session = ort.InferenceSession(
            str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    @property
    def version(self) -> str:
        return str(self.metadata["model_version"])

    @property
    def reads_whole_scene(self) -> bool:
        return self.head is not None

    def predict(self, image: np.ndarray, spaces: list[Space]) -> np.ndarray:
        """Probabilites (N, 2) : libre, occupee."""
        patches = crop_spaces(image, spaces)  # controle aussi la taille des places
        if self.head is None:
            return self.predict_patches(patches)
        features = (scene_features(self.session, image, spaces) - self.head["mean"]) / self.head["scale"]
        occupied = 1 / (1 + np.exp(-(features @ self.head["weights"] + self.head["bias"])))
        return np.stack([1 - occupied, occupied], axis=1)

    def predict_patches(self, patches: np.ndarray, batch: int = 256) -> np.ndarray:
        name = self.session.get_inputs()[0].name
        outputs = [
            self.session.run(None, {name: patches[i : i + batch].transpose(0, 3, 1, 2).astype(np.float32)})[0]
            for i in range(0, len(patches), batch)
        ]
        return np.concatenate(outputs)
