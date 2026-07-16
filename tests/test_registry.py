import pytest
from torch import nn

from vision_explain.exceptions import ModelNotSupportedError, WeightsNotSupportedError
from vision_explain.torchvision_registry import get_model_definition, supported_models

EXPECTED = (
    "densenet121",
    "efficientnet_b0",
    "mobilenet_v3_large",
    "mobilenet_v3_small",
    "resnet18",
    "resnet50",
)


def test_registry_is_explicit_and_ordered() -> None:
    assert supported_models() == EXPECTED


@pytest.mark.parametrize("name", EXPECTED)
def test_registry_models_construct_offline(name: str) -> None:
    definition = get_model_definition(name)
    model = definition.builder(weights=None)
    assert isinstance(model, nn.Module)
    assert isinstance(definition.resolve_target_layer(model), nn.Module)
    assert definition.default_weights is not None


def test_unsupported_model_and_weights() -> None:
    with pytest.raises(ModelNotSupportedError, match="Unsupported model"):
        get_model_definition("unknownnet")
    with pytest.raises(WeightsNotSupportedError, match="use DEFAULT"):
        get_model_definition("resnet18").build("NONE")
