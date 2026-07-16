"""Internal batch-one implementation of Grad-CAM."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.utils.hooks import RemovableHandle

from .exceptions import GradCAMError
from .prediction import validate_logits


@dataclass(frozen=True, slots=True)
class GradCAMOutput:
    """Model logits and normalized spatial attribution."""

    logits: torch.Tensor
    heatmap: NDArray[np.float32]


class GradCAM:
    """Compute Grad-CAM for a convolutional module without persistent hooks."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer

    def explain(self, inputs: torch.Tensor, class_index: int | None = None) -> GradCAMOutput:
        """Run one differentiable forward pass and explain one output class."""
        if inputs.ndim != 4 or inputs.shape[0] != 1:
            raise GradCAMError(
                f"Grad-CAM supports input shape [1, C, H, W]; received {tuple(inputs.shape)}."
            )
        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []
        gradient_handles: list[RemovableHandle] = []

        def capture(_module: nn.Module, _args: tuple[object, ...], output: object) -> None:
            if not isinstance(output, torch.Tensor):
                raise GradCAMError("The target layer must return a tensor.")
            activations.append(output)
            if output.requires_grad:
                gradient_handles.append(
                    output.register_hook(gradients.append)  # type: ignore[no-untyped-call]
                )

        forward_handle = self.target_layer.register_forward_hook(capture)
        try:
            with torch.enable_grad():
                output = self.model(inputs)
                logits = validate_logits(output)
                target = int(logits.argmax(dim=1).item()) if class_index is None else class_index
                if not 0 <= target < logits.shape[1]:
                    raise GradCAMError(
                        "class_index must be between 0 and "
                        f"{logits.shape[1] - 1}; received {target}."
                    )
                if not activations:
                    raise GradCAMError("The selected target layer did not run during inference.")
                activation = activations[-1]
                if activation.ndim != 4 or activation.shape[0] != 1:
                    raise GradCAMError(
                        "Target-layer activations must have shape [1, C, H, W]; "
                        f"received {tuple(activation.shape)}."
                    )
                self.model.zero_grad(set_to_none=True)
                logits[0, target].backward()  # type: ignore[no-untyped-call]
                if not gradients:
                    raise GradCAMError(
                        "No gradients reached the target layer; select a layer connected "
                        "to the logits."
                    )
                gradient = gradients[-1]
                if gradient.shape != activation.shape:
                    raise GradCAMError("Gradient and activation shapes do not match.")
                weights = gradient.mean(dim=(2, 3), keepdim=True)
                cam = torch.relu((weights * activation).sum(dim=1))[0]
                cam = cam.detach().float().cpu()
                minimum = cam.min()
                maximum = cam.max()
                span = maximum - minimum
                if not torch.isfinite(cam).all():
                    raise GradCAMError("Grad-CAM produced non-finite values.")
                if float(span) > torch.finfo(cam.dtype).eps:
                    cam = (cam - minimum) / span
                else:
                    cam = torch.zeros_like(cam)
                return GradCAMOutput(logits.detach(), cam.numpy().astype(np.float32, copy=False))
        except GradCAMError:
            raise
        except Exception as exc:
            raise GradCAMError(f"Grad-CAM failed: {exc}") from exc
        finally:
            forward_handle.remove()
            for handle in gradient_handles:
                handle.remove()
            activations.clear()
            gradients.clear()
