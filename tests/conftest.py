from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn


class TinyCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(7)
        self.features = nn.Sequential(
            nn.Conv2d(3, 4, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(4, 8, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(8, 3)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = self.features(value)
        value = self.pool(value).flatten(1)
        return self.classifier(value)


@pytest.fixture
def tiny_model() -> TinyCNN:
    return TinyCNN()


@pytest.fixture
def image_path(tmp_path: Path) -> Path:
    path = tmp_path / "sample.png"
    pixels = np.zeros((24, 32, 3), dtype=np.uint8)
    pixels[:, :16] = (225, 70, 30)
    pixels[:, 16:] = (30, 90, 220)
    Image.fromarray(pixels).save(path)
    return path


def tensor_transform(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)
