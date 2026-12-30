"""Telecharge CNR-EXT (environ 450 Mo) depuis le depot de ses auteurs, puis l'extrait dans raw/."""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/fabiocarrara/deep-parking/releases/download/archive/CNR-EXT-Patches-150x150.zip"


def progress(blocks: int, size: int, total: int) -> None:
    print(f"\r{min(100, 100 * blocks * size // max(total, 1))} %", end="", flush=True)


def main() -> None:
    raw = Path("raw")
    raw.mkdir(exist_ok=True)
    archive = raw / "patches.zip"
    if not (raw / "PATCHES").exists():
        urllib.request.urlretrieve(URL, archive, progress)
        print("\nExtraction...")
        with zipfile.ZipFile(archive) as content:
            content.extractall(raw)
        archive.unlink()
    print("Donnees brutes pretes dans raw/")


if __name__ == "__main__":
    main()
