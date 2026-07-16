"""Minimal custom-model integration example (random weights, not meaningful predictions)."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from vision_explain import ImageExplainer


class SmallClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(8, 3)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(value)).flatten(1))


def preprocess(image: Image.Image) -> torch.Tensor:
    resized = image.resize((224, 224))
    return torch.from_numpy(np.asarray(resized, dtype=np.float32) / 255).permute(2, 0, 1)


if __name__ == "__main__":
    model = SmallClassifier()
    result = ImageExplainer(
        model=model,
        target_layer=model.features[0],
        class_names=["red", "green", "blue"],
        preprocessing=preprocess,
    ).explain(Path("examples/images/dog.jpg"), top_k=3)
    result.save_outputs("outputs/custom")
