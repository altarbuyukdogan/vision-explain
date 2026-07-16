from pathlib import Path

import pytest
from typer.testing import CliRunner

from vision_explain.api import ImageExplainer
from vision_explain.cli import app
from vision_explain.exceptions import (
    DeviceUnavailableError,
    ImageLoadError,
    InvalidModelOutputError,
    TargetLayerError,
)

from .conftest import tensor_transform

runner = CliRunner()


def test_help_and_version() -> None:
    help_result = runner.invoke(app, ["--help"])
    assert help_result.exit_code == 0
    assert "analyze" in help_result.stdout
    version_result = runner.invoke(app, ["--version"])
    assert version_result.exit_code == 0
    assert "0.1.0" in version_result.stdout


def test_cli_analysis(monkeypatch, tiny_model, image_path: Path, tmp_path: Path) -> None:
    result = ImageExplainer(
        model=tiny_model,
        target_layer=tiny_model.features[2],
        preprocessing=tensor_transform,
        class_names=["one", "two", "three"],
    ).explain(image_path, top_k=2)
    monkeypatch.setattr("vision_explain.cli.analyze_image", lambda *args, **kwargs: result)
    output = tmp_path / "cli"
    invocation = runner.invoke(
        app,
        [
            "analyze",
            "--model",
            "resnet18",
            "--image",
            str(image_path),
            "--output-dir",
            str(output),
            "--no-color",
        ],
    )
    assert invocation.exit_code == 0, invocation.stdout
    assert "Vision Explain" in invocation.stdout
    assert "Top predictions" in invocation.stdout
    assert "\x1b[" not in invocation.stdout
    assert (output / "report.html").is_file()


def test_cli_expected_error() -> None:
    invocation = runner.invoke(
        app,
        ["analyze", "--model", "unknown", "--image", "missing.jpg", "--no-color"],
    )
    assert invocation.exit_code == 1
    assert "Unsupported model" in invocation.output


def test_cli_option_validation(image_path: Path) -> None:
    invocation = runner.invoke(
        app,
        [
            "analyze",
            "--model",
            "resnet18",
            "--image",
            str(image_path),
            "--alpha",
            "2",
        ],
    )
    assert invocation.exit_code == 1
    assert "alpha" in invocation.output


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (ImageLoadError("Image file does not exist: 'missing.jpg'."), "does not exist"),
        (InvalidModelOutputError("class_index must be between 0 and 2."), "class_index"),
        (DeviceUnavailableError("CUDA was requested but is not available."), "CUDA"),
        (TargetLayerError("Target layer 'missing.layer' does not exist."), "Target layer"),
    ],
)
def test_cli_analysis_errors(
    monkeypatch: pytest.MonkeyPatch, error: Exception, message: str
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr("vision_explain.cli.analyze_image", fail)
    invocation = runner.invoke(
        app,
        ["analyze", "--model", "resnet18", "--image", "input.jpg", "--no-color"],
    )
    assert invocation.exit_code == 1
    assert message in invocation.output
    assert "Traceback" not in invocation.output
