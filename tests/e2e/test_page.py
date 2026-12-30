"""Test de bout en bout : un vrai navigateur utilise la page."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("playwright")
from playwright.sync_api import Page, expect, sync_playwright  # noqa: E402

ROOT = Path(__file__).parent.parent.parent
PORT = 8765


@pytest.fixture(scope="module")
def url() -> Iterator[str]:
    """APP_URL permet de lancer le meme test sur le site deja deploye."""
    if target := os.environ.get("APP_URL"):
        yield target.rstrip("/")
        return
    environment = {**os.environ, "MODEL_DIR": str(ROOT / "tests" / "fixtures" / "model")}
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(PORT)],
        cwd=ROOT,
        env=environment,
    )
    address = f"http://127.0.0.1:{PORT}"
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"{address}/health", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        yield address
    finally:
        server.terminate()
        server.wait(10)


@pytest.fixture
def page(url: str) -> Iterator[Page]:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        tab = browser.new_page()
        tab.goto(url)
        yield tab
        browser.close()


PHOTO = str(ROOT / "app/demo/allee-centrale-2015-12-03-0948.jpg")
DAY = sorted((ROOT / "app/demo/journee").glob("allee-centrale-*.jpg"))


def test_camera_plays_alone(page: Page) -> None:
    """Le client ne fait rien : les photos de la camera s'enchainent."""
    expect(page.locator("#phrase")).to_contain_text("sur 46")
    first = page.locator("#horloge").text_content()
    expect(page.locator("#horloge")).not_to_have_text(first, timeout=10_000)
    page.get_by_role("button", name="Pause").click()
    expect(page.get_by_role("button", name="Reprendre")).to_be_visible()


def test_example_photo_shows_free_places(page: Page) -> None:
    page.get_by_role("button", name="Matin couvert").click()
    expect(page.locator("#phrase")).to_have_text("places libres sur 46")
    expect(page.locator("#calque rect")).to_have_count(46)


def test_wrong_file_then_valid_photo(page: Page) -> None:
    expect(page.locator("#resultat")).to_be_visible()
    page.set_input_files(
        "#fichier", files=[{"name": "a.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.7"}]
    )
    expect(page.locator("#erreur")).to_contain_text("JPG ou PNG")
    page.set_input_files("#fichier", PHOTO)
    expect(page.locator("#phrase")).to_have_text("places libres sur 46")
    expect(page.locator("#erreur")).to_be_hidden()


def test_new_parking_without_drawing(page: Page) -> None:
    """Un nouveau client donne des photos ; les places sont trouvees seules."""
    page.get_by_role("button", name="Mon parking").click()
    page.set_input_files("#fichiers", [str(path) for path in DAY[::2]])
    expect(page.locator("#aide")).to_contain_text("places trouvées", timeout=90_000)
    found = page.locator("#calque rect").count()
    assert found >= 35
    # Un clic au centre d'un cadre le retire.
    area = page.locator("#calque rect").first.bounding_box()
    page.mouse.click(area["x"] + area["width"] / 2, area["y"] + area["height"] / 2)
    expect(page.locator("#calque rect")).to_have_count(found - 1)
    page.set_input_files("#fichier", PHOTO)
    expect(page.locator("#phrase")).to_contain_text(f"sur {found - 1}")


def test_visitor_without_photos_can_try(page: Page) -> None:
    page.get_by_role("button", name="Mon parking").click()
    page.get_by_role("button", name="Essayer sans photos").click()
    expect(page.locator("#aide")).to_contain_text("places trouvées", timeout=90_000)
    page.get_by_role("button", name="Compter les places libres").click()
    expect(page.locator("#phrase")).to_contain_text("sur")
