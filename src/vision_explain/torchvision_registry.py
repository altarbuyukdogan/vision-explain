"""Explicit, tested registry of supported torchvision classifiers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from torch import nn
from torchvision import models

from .exceptions import ModelNotSupportedError, WeightsNotSupportedError
from .layers import resolve_layer


@dataclass(frozen=True, slots=True)
class ModelDefinition:
    """All model-specific behavior required by the analysis pipeline."""

    name: str
    display_name: str
    builder: Callable[..., nn.Module]
    default_weights: Any
    target_layer: str

    def build(self, weights_name: str = "DEFAULT") -> tuple[nn.Module, Any]:
        """Build the classifier with its official default torchvision weights."""
        if weights_name != "DEFAULT":
            raise WeightsNotSupportedError(
                f"Weights '{weights_name}' are unsupported for {self.name}; use DEFAULT."
            )
        try:
            return self.builder(weights=self.default_weights), self.default_weights
        except Exception as exc:
            raise WeightsNotSupportedError(
                f"Could not load official DEFAULT weights for '{self.name}'. "
                "Torchvision may need internet access on the first run; later runs use its cache. "
                f"Details: {exc}"
            ) from exc

    def resolve_target_layer(self, model: nn.Module) -> nn.Module:
        """Resolve the recommended convolutional target layer."""
        return resolve_layer(model, self.target_layer)


_DEFINITIONS = (
    ModelDefinition(
        "densenet121",
        "DenseNet 121",
        models.densenet121,
        models.DenseNet121_Weights.DEFAULT,
        "features.norm5",
    ),
    ModelDefinition(
        "efficientnet_b0",
        "EfficientNet B0",
        models.efficientnet_b0,
        models.EfficientNet_B0_Weights.DEFAULT,
        "features.8.0",
    ),
    ModelDefinition(
        "mobilenet_v3_large",
        "MobileNet V3 Large",
        models.mobilenet_v3_large,
        models.MobileNet_V3_Large_Weights.DEFAULT,
        "features.16.0",
    ),
    ModelDefinition(
        "mobilenet_v3_small",
        "MobileNet V3 Small",
        models.mobilenet_v3_small,
        models.MobileNet_V3_Small_Weights.DEFAULT,
        "features.12.0",
    ),
    ModelDefinition(
        "resnet18", "ResNet 18", models.resnet18, models.ResNet18_Weights.DEFAULT, "layer4.1.conv2"
    ),
    ModelDefinition(
        "resnet50", "ResNet 50", models.resnet50, models.ResNet50_Weights.DEFAULT, "layer4.2.conv3"
    ),
)
MODEL_REGISTRY = {definition.name: definition for definition in _DEFINITIONS}


def supported_models() -> tuple[str, ...]:
    """Return supported model names in deterministic order."""
    return tuple(sorted(MODEL_REGISTRY))


def get_model_definition(name: str) -> ModelDefinition:
    """Return a definition or raise an actionable error."""
    try:
        return MODEL_REGISTRY[name]
    except KeyError as exc:
        choices = ", ".join(supported_models())
        raise ModelNotSupportedError(
            f"Unsupported model '{name}'. Choose one of: {choices}."
        ) from exc
