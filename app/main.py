"""API et page web de VisioParc."""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from app.layout import MAX_PHOTOS, find_spaces
from app.vision import (
    Classifier,
    InputError,
    Space,
    check_quality,
    decode_image,
    parse_spaces,
)

BASE = Path(__file__).parent
MAX_BYTES = 10 * 1024 * 1024
UNCERTAIN_BELOW = 0.75
RATIO_TOLERANCE = 0.05
CAMERA_RATIO = 4 / 3

REQUESTS = Counter("visioparc_http_requests_total", "Requetes", ["method", "route", "status"])
LATENCY = Histogram(
    "visioparc_http_request_seconds",
    "Duree des requetes",
    ["route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
REJECTED = Counter("visioparc_rejected_inputs_total", "Entrees refusees", ["reason"])
SPACES = Counter("visioparc_spaces_total", "Places analysees", ["result"])
UNCERTAIN = Counter("visioparc_uncertain_spaces_total", "Places ou le modele hesite")
REASONS = [
    "photo_absente",
    "fichier_vide",
    "fichier_trop_lourd",
    "format_refuse",
    "image_illisible",
    "image_trop_petite",
    "image_trop_grande",
    "mauvaise_camera",
    "parking_inconnu",
    "places_invalides",
    "aucune_place",
    "trop_de_places",
    "place_hors_image",
    "place_trop_petite",
    "image_trop_sombre",
    "image_floue",
    "nombre_de_photos",
    "cameras_melangees",
    "aucune_place_trouvee",
    "analyse_en_cours",
]
for reason in REASONS:  # les compteurs partent de 0, sinon Prometheus rate les premiers refus
    REJECTED.labels(reason)
MODEL_INFO = Gauge("visioparc_model_info", "Modele en service", ["version", "dataset", "config"])


def load_parkings() -> dict[str, dict]:
    items = json.loads((BASE / "demo" / "parkings.json").read_text(encoding="utf-8"))
    return {item["id"]: item for item in items}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.classifier = Classifier(Path(os.environ.get("MODEL_DIR", "model")))
    app.state.parkings = load_parkings()
    app.state.latest = {}
    app.state.layout_lock = asyncio.Lock()
    card = app.state.classifier.metadata
    MODEL_INFO.clear()
    MODEL_INFO.labels(card["model_version"], card["dataset_version"], card["config"]).set(1)
    yield


app = FastAPI(title="VisioParc", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
app.mount("/demo", StaticFiles(directory=BASE / "demo"), name="demo")


@app.middleware("http")
async def observe(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = getattr(request.scope.get("route"), "path", "autre")
        if route != "/metrics":
            REQUESTS.labels(request.method, route, status).inc()
            LATENCY.labels(route).observe(time.perf_counter() - start)


@app.exception_handler(InputError)
async def refuse(_: Request, error: InputError) -> JSONResponse:
    REJECTED.labels(error.code).inc()
    return JSONResponse({"code": error.code, "message": error.message}, error.status)


@app.get("/", include_in_schema=False)
async def home() -> FileResponse:
    return FileResponse(BASE / "static" / "index.html")


@app.get("/conducteur", include_in_schema=False)
async def driver() -> FileResponse:
    return FileResponse(BASE / "static" / "conducteur.html")


@app.get("/health")
async def health() -> dict[str, str]:
    return {
        "status": "ok",
        "model_version": app.state.classifier.version,
        "release": os.environ.get("RELEASE", "local"),
    }


@app.get("/model-card")
async def model_card() -> dict:
    return app.state.classifier.metadata


@app.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/parkings")
async def parkings() -> list[dict]:
    return [
        {
            **parking,
            "samples": [{"file": s["file"], "title": s["title"]} for s in parking["samples"]],
        }
        for parking in app.state.parkings.values()
    ]


@app.get("/parkings/{parking_id}/status", responses={404: {"description": "Aucune analyse"}})
async def parking_status(parking_id: str) -> dict:
    if parking_id not in app.state.latest:
        raise HTTPException(404, "Aucune photo analysée pour ce parking.")
    return app.state.latest[parking_id]


def analyse(content: bytes, spaces: list[Space], known_camera: bool) -> list[dict]:
    image = decode_image(content)
    ratio = image.shape[1] / image.shape[0]
    if known_camera and abs(ratio / CAMERA_RATIO - 1) > RATIO_TOLERANCE:
        raise InputError(
            422,
            "mauvaise_camera",
            "Cette photo n'a pas le format de la caméra de ce parking (4:3). "
            "Choisissez « Mon parking » pour dessiner vos places.",
        )
    check_quality(image)
    probabilities = app.state.classifier.predict(image, spaces)
    places = []
    for space, (free, occupied) in zip(spaces, probabilities.tolist(), strict=True):
        confidence = max(free, occupied)
        places.append(
            {
                "id": space.id,
                "x": space.x,
                "y": space.y,
                "w": space.w,
                "h": space.h,
                "state": "libre" if free >= occupied else "occupee",
                "confidence": round(confidence, 4),
                "uncertain": confidence < UNCERTAIN_BELOW,
            }
        )
    return places


@app.post(
    "/predict", responses={code: {"description": "Entrée refusée"} for code in (400, 404, 413, 415, 422)}
)
async def predict(
    photo: Annotated[UploadFile | None, File()] = None,
    parking_id: Annotated[str, Form()] = "",
    spaces: Annotated[str, Form()] = "",
) -> dict:
    if photo is None:
        raise InputError(400, "photo_absente", "Ajoutez une photo du parking (JPG ou PNG).")
    content = await photo.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise InputError(413, "fichier_trop_lourd", "Fichier trop lourd. Maximum 10 Mo.")
    if parking_id:
        parking = app.state.parkings.get(parking_id)
        if parking is None:
            raise InputError(404, "parking_inconnu", "Ce parking n'existe pas. Choisissez-en un autre.")
        plan = [Space(**item) for item in parking["spaces"]]
    elif spaces:
        plan = parse_spaces(spaces)
    else:
        raise InputError(422, "aucune_place", "Choisissez un parking ou dessinez vos places.")

    places = await run_in_threadpool(analyse, content, plan, bool(parking_id))
    free = sum(place["state"] == "libre" for place in places)
    uncertain = sum(place["uncertain"] for place in places)
    SPACES.labels("libre").inc(free)
    SPACES.labels("occupee").inc(len(places) - free)
    UNCERTAIN.inc(uncertain)
    result = {
        "model_version": app.state.classifier.version,
        "total": len(places),
        "free": free,
        "occupied": len(places) - free,
        "uncertain": uncertain,
        "analysed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "places": places,
    }
    if parking_id:
        app.state.latest[parking_id] = {"name": app.state.parkings[parking_id]["name"], **result}
    return result


def usable_images(contents: list[bytes]) -> list[np.ndarray]:
    """Garde les photos exploitables ; les photos sombres ou floues sont ignorees."""
    images = []
    for content in contents:
        image = decode_image(content)
        try:
            check_quality(image)
        except InputError:
            continue
        images.append(image)
    return images


@app.post(
    "/layout", responses={code: {"description": "Entrée refusée"} for code in (400, 413, 415, 422, 429)}
)
async def layout(photos: Annotated[list[UploadFile] | None, File()] = None) -> dict:
    """Propose le plan des places a partir de plusieurs photos de la meme camera."""
    if not photos:
        raise InputError(400, "photo_absente", "Ajoutez plusieurs photos de la caméra (JPG ou PNG).")
    if len(photos) > MAX_PHOTOS:
        raise InputError(422, "nombre_de_photos", f"Maximum {MAX_PHOTOS} photos à la fois.")
    contents = []
    for photo in photos:
        content = await photo.read(MAX_BYTES + 1)
        if len(content) > MAX_BYTES:
            raise InputError(413, "fichier_trop_lourd", "Une photo est trop lourde. Maximum 10 Mo.")
        contents.append(content)
    if app.state.layout_lock.locked():  # calcul long : un seul a la fois
        raise InputError(
            429, "analyse_en_cours", "Une autre analyse est en cours. Réessayez dans une minute."
        )
    async with app.state.layout_lock:
        images = await run_in_threadpool(usable_images, contents)
        spaces = await run_in_threadpool(find_spaces, images)
    return {"photos_used": len(images), "total": len(spaces), "spaces": [asdict(space) for space in spaces]}
