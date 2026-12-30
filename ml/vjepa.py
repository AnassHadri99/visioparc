"""V-JEPA 2.1 (Meta, mars 2026) comme extracteur de contexte, avec une tete legere.

Le modele de Meta n'est pas modifie. Il est telecharge, verifie par empreinte, converti en ONNX
et compresse en 8 bits. Seule la tete (une regression logistique) est entrainee sur nos donnees.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import types
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from sklearn.linear_model import LogisticRegression

from app.vision import scene_features
from ml import data

COMMIT = "204698b45b3712590f06245fbfba32d3be539812"
CODE_URL = f"https://codeload.github.com/facebookresearch/vjepa2/zip/{COMMIT}"
WEIGHTS_URL = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt"
WEIGHTS_SHA256 = "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d"
CHANNELS = 768
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def cache_folder() -> Path:
    return Path(os.environ.get("VJEPA_CACHE", Path.home() / ".cache" / "visioparc"))


def check_hash(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    if digest.hexdigest() != expected:
        path.unlink()
        raise RuntimeError(f"Empreinte inattendue pour {path.name} : fichier supprime.")


class PhotoEncoder(torch.nn.Module):
    """Photo RGB 0-255 en entree, grille de caracteristiques en sortie."""

    def __init__(self, encoder: torch.nn.Module, height: int, width: int) -> None:
        super().__init__()
        self.encoder, self.rows, self.columns = encoder, height // 16, width // 16
        self.register_buffer("mean", 255 * torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", 255 * torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, photo: torch.Tensor) -> torch.Tensor:
        tokens = self.encoder(((photo - self.mean) / self.std)[:, :, None])
        return tokens[..., -CHANNELS:].reshape(1, self.rows, self.columns, CHANNELS)


def load_encoder(cache: Path) -> torch.nn.Module:
    code, weights = cache / f"vjepa2-{COMMIT}", cache / "vjepa2_1_vitb.pt"
    if not code.exists():
        archive, _ = urllib.request.urlretrieve(CODE_URL)  # noqa: S310
        with zipfile.ZipFile(archive) as content:
            content.extractall(cache)
        Path(archive).unlink()
    if not weights.exists():
        partial = weights.with_suffix(".tmp")
        urllib.request.urlretrieve(WEIGHTS_URL, partial)  # noqa: S310
        partial.rename(weights)
    check_hash(weights, WEIGHTS_SHA256)

    # Le code de Meta n'utilise de timm que drop_path, inactif hors entrainement.
    layers = types.ModuleType("timm.models.layers")
    layers.drop_path = lambda x, *_: x
    for name in ("timm", "timm.models"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules.setdefault("timm.models.layers", layers)
    # Le depot de Meta a aussi un paquet "app" : on isole le notre pendant l'import.
    ours = {name: sys.modules.pop(name) for name in list(sys.modules) if name.split(".")[0] == "app"}
    paths = sys.path[:]
    sys.path[:] = [str(code)] + [p for p in paths if not (Path(p or ".") / "app" / "__init__.py").exists()]
    try:
        from app.vjepa_2_1.models.vision_transformer import vit_base
    finally:
        sys.path[:] = paths
        for name in [name for name in sys.modules if name.split(".")[0] == "app"]:
            del sys.modules[name]
        sys.modules.update(ours)

    encoder = vit_base(
        patch_size=16,
        img_size=(384, 384),
        num_frames=64,
        tubelet_size=2,
        use_sdpa=True,
        use_SiLU=False,
        wide_SiLU=True,
        uniform_power=False,
        use_rope=True,
        img_temporal_dim_size=1,
        interpolate_rope=True,
        handle_nonsquare_inputs=True,
    )
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)["ema_encoder"]
    encoder.load_state_dict(
        {k.replace("module.", "").replace("backbone.", ""): v.clone().float() for k, v in state.items()}
    )
    return encoder.eval()


def prepare_backbone(height: int, width: int) -> Path:
    """Retourne le fichier ONNX compresse, cree une seule fois puis garde en cache."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    cache = cache_folder()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"vjepa21_vitb_{height}x{width}_int8.onnx"
    if target.exists():
        return target
    full = cache / "vjepa_full.onnx"
    torch.onnx.export(
        PhotoEncoder(load_encoder(cache), height, width).eval(),
        (torch.zeros(1, 3, height, width),),
        str(full),
        input_names=["photo"],
        output_names=["features"],
        dynamo=True,
        external_data=False,
    )
    partial = target.with_suffix(".tmp")
    quantize_dynamic(
        full, partial, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"], per_channel=True
    )
    partial.rename(target)
    full.unlink()
    (cache / "vjepa2_1_vitb.pt").unlink(missing_ok=True)  # 1,7 Go dont on n'a plus besoin
    return target


def fit_head(features: np.ndarray, labels: np.ndarray, strength: float) -> dict[str, np.ndarray]:
    mean, scale = features.mean(axis=0), features.std(axis=0) + 1e-6
    head = LogisticRegression(C=strength, max_iter=500).fit((features - mean) / scale, labels)
    values = {"mean": mean, "scale": scale, "weights": head.coef_[0], "bias": head.intercept_[0]}
    return {name: np.asarray(value, np.float32) for name, value in values.items()}


def train_vjepa_head(dataset: Path, config: dict, output: Path) -> int:
    """Ecrit model.onnx (V-JEPA) et head.npz (la tete). Retourne le nombre de places apprises."""
    if not data.has_scenes(dataset):
        raise data.DataValidationError("V-JEPA a besoin des photos completes : utilisez D3.")
    params = config["params"]
    shutil.copy(prepare_backbone(params["height"], params["width"]), output / "model.onnx")
    labels = data.load_labels(dataset)
    labels = labels[labels["split"] == "train"].reset_index(drop=True)
    session = ort.InferenceSession(str(output / "model.onnx"), providers=["CPUExecutionProvider"])
    features = None
    for index, (image, spaces, positions) in enumerate(data.scenes(dataset, labels), 1):
        values = scene_features(session, image, spaces)
        if features is None:
            features = np.empty((len(labels), values.shape[1]), np.float32)
        features[positions] = values
        if index % 25 == 0:
            print(f"{index} photos lues par V-JEPA", flush=True)
    np.savez(output / "head.npz", **fit_head(features, labels["label"].to_numpy(), params["strength"]))
    return len(labels)
