"""Typer command-line adapter for Vision Explain."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from . import __version__
from .api import analyze_image
from .exceptions import VisionExplainError
from .reporting.terminal import print_result
from .visualization import validate_visualization_options

app = typer.Typer(
    name="vision-explain",
    help="Inspect torchvision image-classification predictions with Grad-CAM.",
    no_args_is_help=True,
    add_completion=False,
)


def _version(value: bool) -> None:
    if value:
        typer.echo(f"vision-explain {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool | None,
        typer.Option("--version", callback=_version, is_eager=True, help="Show the version."),
    ] = None,
) -> None:
    """Inspect classification predictions locally with Grad-CAM."""


@app.command()
def analyze(
    model: Annotated[str, typer.Option("--model", help="Supported torchvision model name.")],
    image: Annotated[Path, typer.Option("--image", help="Local JPEG, PNG, WebP, BMP, or TIFF.")],
    weights: Annotated[str, typer.Option("--weights")] = "DEFAULT",
    class_index: Annotated[int | None, typer.Option("--class-index")] = None,
    top_k: Annotated[int, typer.Option("--top-k", min=1)] = 5,
    device: Annotated[str, typer.Option("--device", help="auto, cpu, or cuda.")] = "auto",
    target_layer: Annotated[str, typer.Option("--target-layer")] = "auto",
    output_dir: Annotated[Path, typer.Option("--output-dir")] = Path("outputs"),
    output_json: Annotated[Path, typer.Option("--output-json")] = Path("result.json"),
    output_html: Annotated[Path, typer.Option("--output-html")] = Path("report.html"),
    alpha: Annotated[float, typer.Option("--alpha")] = 0.45,
    colormap: Annotated[str, typer.Option("--colormap")] = "jet",
    no_color: Annotated[bool, typer.Option("--no-color")] = False,
    debug: Annotated[bool, typer.Option("--debug", help="Show tracebacks for failures.")] = False,
) -> None:
    """Analyze one image and save PNG, JSON, and standalone HTML outputs."""
    try:
        validate_visualization_options(alpha, colormap)
        result = analyze_image(
            image,
            model_name=model,
            weights=weights,
            class_index=class_index,
            top_k=top_k,
            device=device,
            target_layer=target_layer,
        )
        result.save_outputs(
            output_dir,
            output_json=output_json,
            output_html=output_html,
            alpha=alpha,
            colormap=colormap,
        )
        print_result(result, color=not no_color)
    except (VisionExplainError, ValueError) as exc:
        if debug:
            raise
        Console(stderr=True, no_color=no_color).print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
