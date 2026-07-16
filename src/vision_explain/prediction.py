"""Validation and deterministic classification ranking."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .exceptions import InvalidModelOutputError
from .models import Prediction


def validate_logits(output: object) -> torch.Tensor:
    """Validate a batch-one classification logits tensor."""
    if not isinstance(output, torch.Tensor):
        raise InvalidModelOutputError(
            "Model output must be a torch.Tensor with shape [1, num_classes]; "
            f"received {type(output).__name__}."
        )
    if output.ndim != 2 or output.shape[0] != 1 or output.shape[1] < 1:
        raise InvalidModelOutputError(
            f"Model output must have shape [1, num_classes]; received {tuple(output.shape)}."
        )
    return output


def rank_predictions(
    logits: torch.Tensor, top_k: int, class_names: Sequence[str] | None = None
) -> tuple[list[Prediction], torch.Tensor]:
    """Softmax logits and rank by probability, breaking ties by class index."""
    valid = validate_logits(logits)
    count = valid.shape[1]
    if not 1 <= top_k <= count:
        raise InvalidModelOutputError(f"top_k must be between 1 and {count}; received {top_k}.")
    if class_names is not None and len(class_names) != count:
        raise InvalidModelOutputError(f"Expected {count} class names, received {len(class_names)}.")
    probabilities = torch.softmax(valid.detach(), dim=1)[0]
    order = sorted(range(count), key=lambda index: (-float(probabilities[index]), index))[:top_k]
    predictions = [
        Prediction(
            rank=rank,
            class_index=index,
            label=class_names[index] if class_names is not None else f"class_{index}",
            probability=float(probabilities[index]),
        )
        for rank, index in enumerate(order, start=1)
    ]
    return predictions, probabilities


def validate_class_index(class_index: int | None, class_count: int, predicted: int) -> int:
    """Select the predicted class or validate a manual class index."""
    selected = predicted if class_index is None else class_index
    if not 0 <= selected < class_count:
        raise InvalidModelOutputError(
            f"class_index must be between 0 and {class_count - 1}; received {selected}."
        )
    return selected
