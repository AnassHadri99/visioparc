"""Prepare D3 : des photos completes, necessaires a V-JEPA qui regarde toute la scene.

L'archive des auteurs (1,1 Go) est lue au fil du telechargement : seules les photos choisies
sont gardees sur le disque (environ 65 Mo).

  python scripts/build_scenes.py --labels raw/LABELS --version D3
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://github.com/fabiocarrara/deep-parking/releases/download/archive/CNR-EXT_FULL_IMAGE_1000x750.tar"
PHOTOS_PER_CAMERA = {"train": 22, "val": 10, "test": 16}
FULL_WIDTH, FULL_HEIGHT = 2592, 1944  # echelle des fichiers cameraN.csv
PATTERN = r"^(\w+)/([\d-]+)/camera(\d)/\w_[\d-]+_(\d\d)\.(\d\d)_C\d+_(\d+)\.jpg$"


def choose(labels: Path) -> pd.DataFrame:
    parts = []
    for split, count in PHOTOS_PER_CAMERA.items():
        lines = (labels / f"{split}.txt").read_text(encoding="utf-8").split("\n")
        table = pd.DataFrame([line.split() for line in lines if line], columns=["path", "label"])
        fields = table["path"].str.extract(PATTERN)
        table["weather"], table["day"], table["camera"] = fields[0], fields[1], fields[2].astype(int)
        table["slot"], table["split"] = fields[5].astype(int), split
        table["photo"] = (
            fields[0]
            + "/"
            + fields[1]
            + "/camera"
            + fields[2]
            + "/"
            + fields[1]
            + "_"
            + fields[3]
            + fields[4]
            + ".jpg"
        )
        photos = table.drop_duplicates("photo")
        kept = [
            group.sample(min(count, len(group)), random_state=0)["photo"]
            for _, group in photos.groupby("camera")
        ]
        parts.append(table[table["photo"].isin(set(pd.concat(kept)))])
    return pd.concat(parts, ignore_index=True)


def download(wanted: set[str]) -> tuple[dict[str, bytes], dict[int, pd.DataFrame]]:
    photos, cameras = {}, {}
    with urllib.request.urlopen(URL) as stream, tarfile.open(fileobj=stream, mode="r|") as archive:
        for member in archive:
            name = member.name.removeprefix("./").removeprefix("FULL_IMAGE_1000x750/")
            if name in wanted:
                photos[name] = archive.extractfile(member).read()
                print(f"\r{len(photos)}/{len(wanted)} photos", end="", flush=True)
            elif name.startswith("camera") and name.endswith(".csv"):
                content = io.BytesIO(archive.extractfile(member).read())
                cameras[int(name[6])] = pd.read_csv(content).set_index("SlotId")
    print()
    return photos, cameras


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("raw/LABELS"))
    parser.add_argument("--version", default="D3")
    parser.add_argument("--output", type=Path, default=Path("data/dataset"))
    args = parser.parse_args()

    table = choose(args.labels)
    photos, cameras = download(set(table["photo"]))
    table = table[table["photo"].isin(photos)].copy()
    boxes = [cameras[row.camera].loc[row.slot] for row in table.itertuples()]
    table["x"] = [round(box.X / FULL_WIDTH, 4) for box in boxes]
    table["y"] = [round(box.Y / FULL_HEIGHT, 4) for box in boxes]
    table["w"] = [round(box.W / FULL_WIDTH, 4) for box in boxes]
    table["h"] = [round(box.H / FULL_HEIGHT, 4) for box in boxes]

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "patches.zip").unlink(missing_ok=True)
    with zipfile.ZipFile(args.output / "photos.zip", "w", zipfile.ZIP_STORED) as archive:
        for name in sorted(photos):
            archive.writestr(zipfile.ZipInfo(name, (2020, 1, 1, 0, 0, 0)), photos[name])
    table.drop(columns="slot").to_csv(args.output / "labels.csv", index=False, lineterminator="\n")
    meta = {"version": args.version, "kind": "scenes", "source": "CNRPark-EXT (ODbL 1.0)"}
    (args.output / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(table.groupby("split").agg(photos=("photo", "nunique"), places=("path", "size")))


if __name__ == "__main__":
    main()
