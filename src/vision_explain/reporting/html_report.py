"""Standalone, escaped HTML report generation."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

from jinja2 import Environment, PackageLoader, select_autoescape
from PIL.Image import Image

from ..exceptions import OutputWriteError
from ..models import AnalysisResult


def _data_url(path: str) -> str:
    data = Path(path).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _image_data_url(image: Image) -> str:
    stream = BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def _report_images(result: AnalysisResult) -> dict[str, str]:
    if all(key in result.output_files for key in ("original", "heatmap", "overlay")):
        return {
            key: _data_url(result.output_files[key]) for key in ("original", "heatmap", "overlay")
        }
    if result._original is None or result._heatmap is None:
        raise OutputWriteError("This result does not contain visualization data for HTML.")
    from ..visualization import create_visualizations

    heatmap, overlay = create_visualizations(result._original, result._heatmap)
    return {
        "original": _image_data_url(result._original),
        "heatmap": _image_data_url(heatmap),
        "overlay": _image_data_url(overlay),
    }


def write_html_report(result: AnalysisResult, path: str | Path) -> Path:
    """Render a self-contained report with embedded PNG assets."""
    destination = Path(path)
    try:
        images = _report_images(result)
        environment = Environment(
            loader=PackageLoader("vision_explain.reporting", "templates"),
            autoescape=select_autoescape(("html", "xml"), default=True),
        )
        template = environment.get_template("report.html.jinja2")
        rendered = template.render(result=result, images=images)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered, encoding="utf-8")
    except (OSError, ValueError) as exc:
        raise OutputWriteError(f"Could not write HTML report '{destination}': {exc}") from exc
    return destination
