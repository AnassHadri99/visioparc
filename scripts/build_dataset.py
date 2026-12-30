"""Prepare D1 ou D2 a partir de CNR-EXT (archives telechargees et extraites).

Exemples :
  python scripts/build_dataset.py --raw raw --version D1 --cameras 1,2
  python scripts/build_dataset.py --raw raw --version D2 --cameras 1,2,3,4,5,6,7,8,9
Les jeux val et test sont identiques dans D1 et D2 : toutes les cameras, d'autres jours.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import cv2
import pandas as pd

LIMITS = {"train": 1100, "val": 150, "test": 220}  # maximum par camera et par classe


def read_split(raw: Path, split: str) -> pd.DataFrame:
    lines = (raw / "LABELS" / f"{split}.txt").read_text(encoding="utf-8").split("\n")
    table = pd.DataFrame([line.split() for line in lines if line], columns=["path", "label"])
    parts = table["path"].str.split("/", expand=True)
    table["label"] = table["label"].astype(int)
    table["weather"], table["day"] = parts[0], parts[1]
    table["camera"] = parts[2].str[-1].astype(int)
    table["split"] = split
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="dossier contenant PATCHES et LABELS")
    parser.add_argument("--version", required=True)
    parser.add_argument("--cameras", required=True, help="cameras d'entrainement, ex. 1,2")
    parser.add_argument("--output", type=Path, default=Path("data/dataset"))
    args = parser.parse_args()
    cameras = [int(value) for value in args.cameras.split(",")]

    table = pd.concat([read_split(args.raw, name) for name in LIMITS])
    table = table[(table["split"] != "train") | table["camera"].isin(cameras)]
    groups = table.groupby(["split", "camera", "label"])
    table = pd.concat(
        [g.sample(min(len(g), LIMITS[key[0]]), random_state=0) for key, g in groups]
    ).sort_values("path")

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "photos.zip").unlink(missing_ok=True)
    with zipfile.ZipFile(args.output / "patches.zip", "w", zipfile.ZIP_STORED) as archive:
        for path in table["path"]:
            image = cv2.imread(str(args.raw / "PATCHES" / path))
            image = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
            _, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            # Date fixe : la meme commande produit la meme empreinte DVC.
            archive.writestr(zipfile.ZipInfo(path, (2020, 1, 1, 0, 0, 0)), encoded.tobytes())
    table.to_csv(args.output / "labels.csv", index=False, lineterminator="\n")
    meta = {
        "version": args.version,
        "kind": "patches",
        "train_cameras": cameras,
        "source": "CNRPark-EXT (ODbL 1.0)",
    }
    (args.output / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(table.groupby(["split", "label"]).size().unstack())


if __name__ == "__main__":
    main()
