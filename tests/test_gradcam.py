import numpy as np
import pytest
import torch
from torch import nn

from vision_explain.exceptions import GradCAMError
from vision_explain.gradcam import GradCAM


def test_gradcam_shape_range_and_cleanup(tiny_model: nn.Module) -> None:
    target = tiny_model.features[2]  # type: ignore[attr-defined,index]
    baseline = len(target._forward_hooks)
    output = GradCAM(tiny_model, target).explain(torch.rand(1, 3, 10, 12), 1)
    assert output.heatmap.shape == (10, 12)
    assert np.isfinite(output.heatmap).all()
    assert 0 <= output.heatmap.min() <= output.heatmap.max() <= 1
    assert len(target._forward_hooks) == baseline


def test_repeated_calls_do_not_accumulate(tiny_model: nn.Module) -> None:
    target = tiny_model.features[2]  # type: ignore[attr-defined,index]
    explainer = GradCAM(tiny_model, target)
    explainer.explain(torch.rand(1, 3, 8, 8), 0)
    explainer.explain(torch.rand(1, 3, 8, 8), 2)
    assert not target._forward_hooks


def test_bad_input_and_class(tiny_model: nn.Module) -> None:
    target = tiny_model.features[2]  # type: ignore[attr-defined,index]
    with pytest.raises(GradCAMError, match="supports input"):
        GradCAM(tiny_model, target).explain(torch.rand(2, 3, 8, 8))
    with pytest.raises(GradCAMError, match="class_index"):
        GradCAM(tiny_model, target).explain(torch.rand(1, 3, 8, 8), 99)
    assert not target._forward_hooks


def test_incompatible_layer(tiny_model: nn.Module) -> None:
    with pytest.raises(GradCAMError, match="activations"):
        GradCAM(tiny_model, tiny_model.classifier).explain(  # type: ignore[attr-defined]
            torch.rand(1, 3, 8, 8), 0
        )


class DetachedCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 2, 1)
        self.fc = nn.Linear(2, 2)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        features = self.conv(value)
        return self.fc(features.detach().mean((2, 3)))


def test_missing_gradient_cleanup() -> None:
    model = DetachedCNN()
    with pytest.raises(GradCAMError, match="No gradients"):
        GradCAM(model, model.conv).explain(torch.rand(1, 3, 4, 4), 0)
    assert not model.conv._forward_hooks


def test_constant_heatmap_has_no_nan(tiny_model: nn.Module) -> None:
    with torch.no_grad():
        for parameter in tiny_model.parameters():
            parameter.zero_()
    output = GradCAM(tiny_model, tiny_model.features[2]).explain(torch.ones(1, 3, 5, 5), 0)  # type: ignore[attr-defined,index]
    assert np.array_equal(output.heatmap, np.zeros((5, 5), dtype=np.float32))
