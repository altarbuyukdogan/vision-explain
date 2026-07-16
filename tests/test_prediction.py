import pytest
import torch

from vision_explain.exceptions import InvalidModelOutputError
from vision_explain.prediction import rank_predictions, validate_class_index, validate_logits


def test_ranking_and_probabilities() -> None:
    predictions, probabilities = rank_predictions(
        torch.tensor([[1.0, 3.0, 2.0]]), 3, ["a", "b", "c"]
    )
    assert [item.class_index for item in predictions] == [1, 2, 0]
    assert float(probabilities.sum()) == pytest.approx(1.0)
    assert predictions[0].rank == 1


def test_ties_use_class_index() -> None:
    predictions, _ = rank_predictions(torch.zeros(1, 3), 3)
    assert [item.class_index for item in predictions] == [0, 1, 2]
    assert predictions[2].label == "class_2"


@pytest.mark.parametrize(
    "output", [(torch.ones(1, 2),), {"logits": torch.ones(1, 2)}, torch.ones(2), torch.ones(2, 3)]
)
def test_invalid_outputs(output: object) -> None:
    with pytest.raises(InvalidModelOutputError):
        validate_logits(output)


def test_invalid_top_k_and_names() -> None:
    with pytest.raises(InvalidModelOutputError, match="top_k"):
        rank_predictions(torch.ones(1, 2), 0)
    with pytest.raises(InvalidModelOutputError, match="class names"):
        rank_predictions(torch.ones(1, 2), 1, ["only"])


def test_class_selection() -> None:
    assert validate_class_index(None, 3, 2) == 2
    assert validate_class_index(1, 3, 2) == 1
    with pytest.raises(InvalidModelOutputError, match="class_index"):
        validate_class_index(3, 3, 0)
