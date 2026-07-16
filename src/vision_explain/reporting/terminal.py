"""Concise Rich terminal output."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table

from ..models import AnalysisResult


def print_result(result: AnalysisResult, *, color: bool = True) -> None:
    """Print an analysis result in terminals and CI logs."""
    console = Console(no_color=not color, highlight=False)
    console.print("[bold]Vision Explain[/bold]" if color else "Vision Explain")
    console.print()
    console.print(f"Image: {result.image.source_path} ({result.image.width}x{result.image.height})")
    console.print(f"Model: {result.model.name}")
    console.print(f"Weights: {result.model.weights}")
    console.print(f"Device: {result.model.device}")
    console.print(f"Target layer: {result.model.target_layer}")
    console.print()
    table = Table(title="Top predictions", show_header=True, box=None, pad_edge=False)
    table.add_column("#", justify="right")
    table.add_column("Class")
    table.add_column("Confidence", justify="right")
    for prediction in result.top_predictions:
        table.add_row(str(prediction.rank), prediction.label, f"{prediction.probability:.1%}")
    console.print(table)
    console.print()
    console.print("[bold]Explained class[/bold]" if color else "Explained class")
    console.print(
        f"{result.explanation.class_label} — {result.explanation.probability:.1%} "
        f"(class {result.explanation.class_index})"
    )
    console.print()
    console.print("[bold]Outputs[/bold]" if color else "Outputs")
    for path in result.output_files.values():
        console.print(f"- {path}")
    if result.warnings:
        console.print()
        console.print("[bold]Warnings[/bold]" if color else "Warnings")
        for warning in result.warnings:
            console.print(f"- {warning}")
