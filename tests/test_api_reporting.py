from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image
from torch import nn

from vision_explain import ImageExplainer
from vision_explain.exceptions import InvalidModelOutputError, OutputWriteError

from .conftest import tensor_transform


def test_custom_api_and_reports(tiny_model: nn.Module, image_path: Path, tmp_path: Path) -> None:
    tiny_model.train()
    explainer = ImageExplainer(
        model=tiny_model,
        target_layer=tiny_model.features[2],  # type: ignore[attr-defined,index]
        class_names=["<cat>", "dog & bird", "other"],
        preprocessing=tensor_transform,
        device="cpu",
    )
    result = explainer.explain(image_path, class_index=1, top_k=3)
    assert tiny_model.training
    assert result.explanation.class_label == "dog & bird"
    assert len(result.top_predictions) == 3
    assert result.to_html(tmp_path / "direct.html").is_file()
    output = tmp_path / "artifacts"
    returned = result.save_outputs(output)
    assert returned is result
    assert set(result.output_files) == {"original", "heatmap", "overlay", "json", "html"}
    assert all(Path(path).is_file() for path in result.output_files.values())
    payload = json.loads((output / "result.json").read_text())
    assert payload["schema_version"] == "1.0"
    assert payload["explanation"]["probability"] == pytest.approx(result.explanation.probability)
    assert "_heatmap" not in payload
    html = (output / "report.html").read_text()
    assert "data:image/png;base64," in html
    assert "not a causal explanation" in html
    assert "dog &amp; bird" in html
    with Image.open(output / "overlay.png") as generated:
        assert generated.size == (32, 24)
        assert generated.mode == "RGB"


def test_fallback_names_and_predicted_class(tiny_model: nn.Module, image_path: Path) -> None:
    result = ImageExplainer(
        model=tiny_model,
        target_layer=tiny_model.features[2],  # type: ignore[attr-defined,index]
        preprocessing=tensor_transform,
    ).explain(image_path, top_k=2)
    assert result.explanation.class_label.startswith("class_")
    assert result.explanation.class_index == result.top_predictions[0].class_index


def test_invalid_preprocessing(tiny_model: nn.Module, image_path: Path) -> None:
    explainer = ImageExplainer(
        model=tiny_model,
        target_layer=tiny_model.features[2],  # type: ignore[attr-defined,index]
        preprocessing=lambda image: image,  # type: ignore[arg-type,return-value]
    )
    with pytest.raises(InvalidModelOutputError, match="preprocessing"):
        explainer.explain(image_path)


def test_constructor_validation(tiny_model: nn.Module) -> None:
    with pytest.raises(TypeError, match="model"):
        ImageExplainer(model="bad", target_layer=nn.ReLU(), preprocessing=tensor_transform)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="target_layer"):
        ImageExplainer(model=tiny_model, target_layer="bad", preprocessing=tensor_transform)  # type: ignore[arg-type]


def test_unsaved_result_rejects_output(tmp_path: Path) -> None:
    from vision_explain.models import (
        AnalysisResult,
        ExplanationMetadata,
        ImageMetadata,
        ModelMetadata,
    )

    result = AnalysisResult(
        image=ImageMetadata("x", 1, 1, "PNG", "RGB"),
        model=ModelMetadata("x", "X", "x", "cpu", "x", 0, "x", "x"),
        top_predictions=[],
        explanation=ExplanationMetadata("gradcam", 0, "x", 0.0, 0.0, 0.0),
        generated_at="2026-01-01T00:00:00+00:00",
    )
    with pytest.raises(OutputWriteError, match="visualization data"):
        result.save_outputs(tmp_path)
