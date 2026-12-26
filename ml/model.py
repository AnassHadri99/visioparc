"""Architectures disponibles. Le choix se fait dans configs/train.yaml."""

from __future__ import annotations

import torch
from torch import nn


class SmallCNN(nn.Module):
    """Petit reseau convolutif : un bloc (conv, norm, relu, pooling) par valeur de channels."""

    def __init__(self, channels: list[int], dropout: float = 0.2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = 3
        for width in channels:
            layers += [
                nn.Conv2d(previous, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
            previous = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(previous, 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features((x / 255.0 - 0.5) / 0.25))


class WithSoftmax(nn.Module):
    """Version exportee : pixels 0-255 en entree, probabilites en sortie."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.model(x), dim=1)


ARCHITECTURES = {"SmallCNN": SmallCNN}


def build_model(architecture: str, params: dict) -> nn.Module:
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Architecture inconnue : {architecture}. Choix : {list(ARCHITECTURES)}")
    return ARCHITECTURES[architecture](list(params["channels"]))
