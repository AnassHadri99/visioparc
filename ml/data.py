"""Lecture et controle du jeu de donnees versionne par DVC."""

from __future__ import annotations

import json
import zipfile
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from app.vision import PATCH_SIZE, Space, crop_spaces

CLASSES = ["libre", "occupee"]
COLUMNS = {"path", "split", "camera", "day", "weather", "label"}
SCENE_COLUMNS = {"photo", "x", "y", "w", "h"}
SPLITS = {"train", "val", "test"}


class DataValidationError(ValueError):
    """Le jeu de donnees ne respecte pas le contrat attendu."""


def load_labels(root: Path) -> pd.DataFrame:
    return pd.read_csv(root / "labels.csv")


def load_meta(root: Path) -> dict:
    return json.loads((root / "meta.json").read_text(encoding="utf-8"))


def has_scenes(root: Path) -> bool:
    """D1 et D2 contiennent des places decoupees ; D3 contient des photos completes."""
    return load_meta(root).get("kind") == "scenes"


def scenes(root: Path, labels: pd.DataFrame) -> Iterator[tuple[np.ndarray, list[Space], np.ndarray]]:
    """Parcourt les photos : image, plan des places, position des lignes dans `labels`."""
    if missing := SCENE_COLUMNS - set(labels.columns):
        raise DataValidationError(f"Colonnes manquantes : {sorted(missing)}")
    positions = np.arange(len(labels))
    with zipfile.ZipFile(root / "photos.zip") as archive:
        names = set(archive.namelist())
        for photo, group in labels.assign(position=positions).groupby("photo"):
            if photo not in names:
                raise DataValidationError(f"Photo absente : {photo}")
            image = cv2.imdecode(np.frombuffer(archive.read(photo), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise DataValidationError(f"Photo illisible : {photo}")
            spaces = [Space(str(r.position), r.x, r.y, r.w, r.h) for r in group.itertuples()]
            yield image, spaces, group["position"].to_numpy()


def dvc_hash(pointer: Path) -> str:
    """Empreinte DVC lue dans le fichier .dvc suivi par Git."""
    return str(yaml.safe_load(pointer.read_text(encoding="utf-8"))["outs"][0]["md5"])


def validate_labels(labels: pd.DataFrame) -> None:
    missing = COLUMNS - set(labels.columns)
    if missing:
        raise DataValidationError(f"Colonnes manquantes : {sorted(missing)}")
    if labels.empty:
        raise DataValidationError("Le jeu de donnees est vide.")
    if labels[sorted(COLUMNS)].isna().any().any():
        raise DataValidationError("Des valeurs sont manquantes dans labels.csv.")
    if labels["path"].duplicated().any():
        raise DataValidationError("Des images sont presentes deux fois.")
    if not set(labels["label"]) <= {0, 1}:
        raise DataValidationError("Les etiquettes doivent valoir 0 (libre) ou 1 (occupee).")
    if set(labels["split"]) != SPLITS:
        raise DataValidationError("Il faut exactement les parties train, val et test.")
    days = {name: set(group["day"]) for name, group in labels.groupby("split")}
    if days["train"] & days["val"] or days["train"] & days["test"] or days["val"] & days["test"]:
        raise DataValidationError("Fuite de donnees : un meme jour est dans deux parties.")
    for name, group in labels.groupby("split"):
        if group["label"].nunique() < 2:
            raise DataValidationError(f"La partie {name} ne contient qu'une classe.")


def load_patches(root: Path, labels: pd.DataFrame) -> np.ndarray:
    """Places decoupees en 64x64, quel que soit le format du jeu de donnees."""
    if not has_scenes(root):
        return load_images(root, labels["path"].tolist())
    patches = np.empty((len(labels), PATCH_SIZE, PATCH_SIZE, 3), np.uint8)
    for image, spaces, positions in scenes(root, labels):
        patches[positions] = crop_spaces(image, spaces)
    return patches


def load_images(root: Path, paths: list[str]) -> np.ndarray:
    """Retourne un tableau uint8 (N, 64, 64, 3) en BGR."""
    images = np.empty((len(paths), PATCH_SIZE, PATCH_SIZE, 3), np.uint8)
    with zipfile.ZipFile(root / "patches.zip") as archive:
        names = set(archive.namelist())
        absent = [path for path in paths if path not in names]
        if absent:
            raise DataValidationError(f"{len(absent)} image(s) absente(s), ex. {absent[0]}")
        for index, path in enumerate(paths):
            image = cv2.imdecode(np.frombuffer(archive.read(path), np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape != (PATCH_SIZE, PATCH_SIZE, 3):
                raise DataValidationError(f"Image illisible ou de mauvaise taille : {path}")
            images[index] = image
    return images
