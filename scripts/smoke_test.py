"""Verifie un service deploye : sante, prediction, refus, puis fiche du modele.

L'adresse vient de la variable d'environnement APP_URL (par defaut, le service local).
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

PHOTO = Path(__file__).parent.parent / "app" / "demo" / "allee-centrale-2015-12-03-0948.jpg"


def call(url: str, data: bytes | None = None, headers: dict | None = None) -> tuple[int, dict]:
    request = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=15) as answer:
            return answer.status, json.load(answer)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def predict(url: str, content: bytes) -> tuple[int, dict]:
    edge = uuid.uuid4().hex
    body = (
        (
            f'--{edge}\r\nContent-Disposition: form-data; name="parking_id"\r\n\r\nallee-centrale\r\n'
            f'--{edge}\r\nContent-Disposition: form-data; name="photo"; filename="photo.jpg"\r\n'
            f"Content-Type: image/jpeg\r\n\r\n"
        ).encode()
        + content
        + f"\r\n--{edge}--\r\n".encode()
    )
    return call(f"{url}/predict", body, {"Content-Type": f"multipart/form-data; boundary={edge}"})


def wait_ready(url: str, release: str, seconds: int) -> dict:
    limit = time.monotonic() + seconds
    last: object = None
    while time.monotonic() < limit:
        try:
            status, last = call(f"{url}/health")
            if status == 200 and (not release or last["release"] == release):
                return last
        except (OSError, ValueError) as error:
            last = error
        time.sleep(2)
    raise SystemExit(f"ECHEC sante : {last}")


def check(condition: bool, label: str, detail: object = "") -> None:
    print(("OK     " if condition else "ECHEC  ") + label, detail)
    if not condition:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="", help="version de modele attendue")
    parser.add_argument("--release", default="", help="version d'image attendue")
    parser.add_argument("--wait", type=int, default=120)
    args = parser.parse_args()
    url = os.environ.get("APP_URL", "http://127.0.0.1:8000").rstrip("/")
    if not url.startswith(("http://", "https://")):
        raise SystemExit("APP_URL doit commencer par http:// ou https://")

    health = wait_ready(url, args.release, args.wait)
    print("OK     sante", health)
    status, result = predict(url, PHOTO.read_bytes())
    check(status == 200 and result["total"] == 46, "prediction", f"{result.get('free')} places libres / 46")
    status, refused = predict(url, b"ceci n'est pas une image")
    check(status == 415, "entree invalide refusee", refused["message"])
    status, result = predict(url, PHOTO.read_bytes())
    check(status == 200, "requete valide suivante acceptee")
    _, card = call(f"{url}/model-card")
    check(card["model_version"] == result["model_version"], "fiche = prediction", card["model_version"])
    if args.version:
        check(card["model_version"] == args.version, "version attendue", args.version)


if __name__ == "__main__":
    main()
