import pytest
from torch import nn

from vision_explain.exceptions import TargetLayerError
from vision_explain.layers import find_module_path, resolve_layer


def test_resolves_nested_numeric(tiny_model: nn.Module) -> None:
    layer = resolve_layer(tiny_model, "features.2")
    assert isinstance(layer, nn.Conv2d)
    assert find_module_path(tiny_model, layer) == "features.2"


@pytest.mark.parametrize(
    "path", ["", ".features", "features.", "features[0]", "__dict__", "features.99"]
)
def test_rejects_invalid(tiny_model: nn.Module, path: str) -> None:
    with pytest.raises(TargetLayerError):
        resolve_layer(tiny_model, path)


def test_unregistered_module_path(tiny_model: nn.Module) -> None:
    assert find_module_path(tiny_model, nn.ReLU()) == "<custom>"
