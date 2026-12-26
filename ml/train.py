"""Entraine un candidat et l'exporte en ONNX avec ses metadonnees."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from ml import data
from ml.evaluate import evaluate
from ml.model import WithSoftmax, build_model
from ml.vjepa import train_vjepa_head


def fit(images: np.ndarray, labels: np.ndarray, config: dict) -> torch.nn.Module:
    params = config["params"]
    torch.manual_seed(params["seed"])
    rng = np.random.default_rng(params["seed"])
    x = torch.from_numpy(images).permute(0, 3, 1, 2)
    y = torch.from_numpy(labels.astype(np.int64))
    size = params["batch_size"]
    steps = max(1, len(y) // size)
    model = build_model(config["architecture"], params)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, params["learning_rate"], total_steps=params["epochs"] * steps + 1
    )
    for epoch in range(params["epochs"]):
        model.train()
        order, total = rng.permutation(len(y)), 0.0
        for step in range(steps):
            index = order[step * size : (step + 1) * size]
            batch = x[index].float()
            if rng.random() < 0.5:
                batch = batch.flip(3)
            # Variation de lumiere : jour, nuit, pluie.
            gain = 0.7 + 0.6 * torch.rand(len(index), 1, 1, 1)
            shift = 51 * (torch.rand(len(index), 1, 1, 1) - 0.5)
            loss = F.cross_entropy(model((batch * gain + shift).clamp(0, 255)), y[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()
        print(f"epoque {epoch + 1}/{params['epochs']}  perte {total / steps:.4f}", flush=True)
    return model.eval()


def export_onnx(model: torch.nn.Module, path: Path) -> None:
    sample = torch.zeros(2, 3, data.PATCH_SIZE, data.PATCH_SIZE)
    torch.onnx.export(
        WithSoftmax(model).eval(),
        (sample,),
        str(path),
        input_names=["patches"],
        output_names=["probabilities"],
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        dynamo=True,
        external_data=False,
    )


def train_small_cnn(dataset: Path, config: dict, output: Path) -> int:
    labels = data.load_labels(dataset)
    labels = labels[labels["split"] == "train"].reset_index(drop=True)
    model = fit(data.load_patches(dataset, labels), labels["label"].to_numpy(), config)
    export_onnx(model, output / "model.onnx")
    return len(labels)


def run(dataset: Path, pointer: Path, config_path: Path, output: Path, commit: str) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data.validate_labels(data.load_labels(dataset))
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True)

    start = time.perf_counter()
    train = train_vjepa_head if config["architecture"] == "VJepa21Head" else train_small_cnn
    count = train(dataset, config, output)
    duration = round(time.perf_counter() - start, 1)

    metadata = {
        "model_version": "candidat",
        "architecture": config["architecture"],
        "config": config["name"],
        "params": config["params"],
        "dataset_version": data.load_meta(dataset)["version"],
        "dvc_hash": data.dvc_hash(pointer) if pointer.exists() else "non-suivi",
        "git_commit": commit,
        "mlflow_run_id": None,
        "classes": data.CLASSES,
        "training_seconds": duration,
        "training_images": count,
    }
    card = output / "metadata.json"
    card.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    metadata["validation_metrics"] = evaluate(output, dataset, "val")
    metadata["metrics"] = evaluate(output, dataset, "test")
    card.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--pointer", type=Path, default=Path("data/dataset.dvc"))
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/candidate"))
    parser.add_argument("--commit", default="local")
    args = parser.parse_args()
    print(json.dumps(run(args.dataset, args.pointer, args.config, args.output, args.commit), indent=2))


if __name__ == "__main__":
    main()
