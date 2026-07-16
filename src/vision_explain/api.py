"""Stable Python interfaces for pretrained and custom classifiers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision
from PIL import Image
from torch import nn

from .device import resolve_device
from .exceptions import InvalidModelOutputError, TargetLayerError
from .gradcam import GradCAM
from .image_io import load_image
from .layers import find_module_path, resolve_layer
from .models import AnalysisResult, ExplanationMetadata, ModelMetadata
from .prediction import rank_predictions, validate_class_index
from .torchvision_registry import get_model_definition

Preprocessing = Callable[[Image.Image], torch.Tensor]


class ImageExplainer:
    """Reusable Grad-CAM analyzer for an already-instantiated custom classifier."""

    def __init__(
        self,
        *,
        model: nn.Module,
        target_layer: nn.Module,
        preprocessing: Preprocessing,
        class_names: Sequence[str] | None = None,
        device: str = "cpu",
        model_name: str = "custom",
        display_name: str = "Custom model",
        weights_name: str = "custom",
        target_layer_name: str | None = None,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be an instantiated torch.nn.Module.")
        if not isinstance(target_layer, nn.Module):
            raise TypeError("target_layer must be a torch.nn.Module.")
        if not callable(preprocessing):
            raise TypeError("preprocessing must be callable.")
        self.model = model
        self.target_layer = target_layer
        self.preprocessing = preprocessing
        self.class_names = tuple(class_names) if class_names is not None else None
        self.device, self.device_warnings = resolve_device(device)
        self.model_name = model_name
        self.display_name = display_name
        self.weights_name = weights_name
        self.target_layer_name = target_layer_name or find_module_path(model, target_layer)

    def explain(
        self,
        image: str | Path,
        *,
        class_index: int | None = None,
        top_k: int = 5,
        max_pixels: int = 50_000_000,
    ) -> AnalysisResult:
        """Analyze one local image and return an unsaved typed result."""
        loaded = load_image(image, max_pixels=max_pixels)
        transformed = self.preprocessing(loaded.image.copy())
        if not isinstance(transformed, torch.Tensor) or transformed.ndim != 3:
            shape = getattr(transformed, "shape", None)
            raise InvalidModelOutputError(
                "preprocessing must return a [C, H, W] torch.Tensor; "
                f"received {type(transformed).__name__} with shape {shape}."
            )
        batch = transformed.unsqueeze(0).to(self.device)
        was_training = self.model.training
        self.model.to(self.device)
        self.model.eval()
        try:
            gradcam = GradCAM(self.model, self.target_layer)
            cam_output = gradcam.explain(batch, class_index)
        finally:
            self.model.train(was_training)
        predictions, probabilities = rank_predictions(cam_output.logits, top_k, self.class_names)
        selected = validate_class_index(
            class_index, cam_output.logits.shape[1], predictions[0].class_index
        )
        class_label = (
            self.class_names[selected] if self.class_names is not None else f"class_{selected}"
        )
        probability = float(probabilities[selected])
        warnings = [*self.device_warnings, *loaded.warnings]
        if predictions[0].probability < 0.25:
            warnings.append(
                "Top prediction confidence is below 25%; inspect alternatives carefully."
            )
        if selected != predictions[0].class_index:
            warnings.append("The selected class differs from the top prediction.")
        heatmap_min = float(np.min(cam_output.heatmap))
        heatmap_max = float(np.max(cam_output.heatmap))
        if heatmap_max - heatmap_min < 1e-6:
            warnings.append("The Grad-CAM heatmap is nearly uniform for this class and layer.")
        return AnalysisResult(
            image=loaded.metadata,
            model=ModelMetadata(
                name=self.model_name,
                display_name=self.display_name,
                weights=self.weights_name,
                device=str(self.device),
                target_layer=self.target_layer_name,
                parameter_count=sum(parameter.numel() for parameter in self.model.parameters()),
                torch_version=torch.__version__,
                torchvision_version=torchvision.__version__,
            ),
            top_predictions=predictions,
            explanation=ExplanationMetadata(
                method="gradcam",
                class_index=selected,
                class_label=class_label,
                probability=probability,
                heatmap_min=heatmap_min,
                heatmap_max=heatmap_max,
            ),
            generated_at=datetime.now(UTC).isoformat(),
            warnings=warnings,
            _original=loaded.image,
            _heatmap=cam_output.heatmap,
        )


def analyze_image(
    image_path: str | Path,
    *,
    model_name: str = "resnet50",
    weights: str = "DEFAULT",
    class_index: int | None = None,
    top_k: int = 5,
    device: str = "auto",
    target_layer: str = "auto",
    max_pixels: int = 50_000_000,
) -> AnalysisResult:
    """Analyze an image with a supported official torchvision classifier.

    Torchvision may download official weights on first use. The image remains local.
    """
    definition = get_model_definition(model_name)
    model, weights_object = definition.build(weights)
    layer_name = definition.target_layer if target_layer == "auto" else target_layer
    if target_layer == "auto":
        layer = definition.resolve_target_layer(model)
    else:
        try:
            layer = resolve_layer(model, target_layer)
        except TargetLayerError:
            raise
    categories: Any = weights_object.meta.get("categories")
    class_names = (
        tuple(str(category) for category in categories) if categories is not None else None
    )
    explainer = ImageExplainer(
        model=model,
        target_layer=layer,
        preprocessing=weights_object.transforms(),
        class_names=class_names,
        device=device,
        model_name=definition.name,
        display_name=definition.display_name,
        weights_name=weights,
        target_layer_name=layer_name,
    )
    return explainer.explain(
        image_path, class_index=class_index, top_k=top_k, max_pixels=max_pixels
    )
