"""Typed, JSON-safe result models."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .exceptions import OutputWriteError

if TYPE_CHECKING:
    from PIL.Image import Image


@dataclass(frozen=True, slots=True)
class Prediction:
    """One ranked classification prediction."""

    rank: int
    class_index: int
    label: str
    probability: float


@dataclass(frozen=True, slots=True)
class ImageMetadata:
    """Metadata for the decoded source image."""

    source_path: str
    width: int
    height: int
    format: str | None
    mode: str


@dataclass(frozen=True, slots=True)
class ModelMetadata:
    """Model and runtime metadata."""

    name: str
    display_name: str
    weights: str
    device: str
    target_layer: str
    parameter_count: int
    torch_version: str
    torchvision_version: str


@dataclass(frozen=True, slots=True)
class ExplanationMetadata:
    """Metadata describing the selected Grad-CAM explanation."""

    method: str
    class_index: int
    class_label: str
    probability: float
    heatmap_min: float
    heatmap_max: float


@dataclass(slots=True)
class AnalysisResult:
    """Stable result returned by all public analysis entry points."""

    image: ImageMetadata
    model: ModelMetadata
    top_predictions: list[Prediction]
    explanation: ExplanationMetadata
    generated_at: str
    output_files: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    schema_version: str = "1.0"
    tool_version: str = "0.1.0"
    _original: Image | None = field(default=None, repr=False, compare=False)
    _heatmap: Any = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic dictionary containing no runtime tensors."""
        return {
            "schema_version": self.schema_version,
            "tool_version": self.tool_version,
            "image": asdict(self.image),
            "model": asdict(self.model),
            "top_predictions": [asdict(prediction) for prediction in self.top_predictions],
            "explanation": asdict(self.explanation),
            "output_files": dict(self.output_files),
            "warnings": list(self.warnings),
            "generated_at": self.generated_at,
        }

    def to_json(self, path: str | Path) -> Path:
        """Write the stable JSON report."""
        destination = Path(path)
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(
                json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        except OSError as exc:
            raise OutputWriteError(f"Could not write JSON report '{destination}': {exc}") from exc
        return destination

    def to_html(self, path: str | Path) -> Path:
        """Write a standalone HTML report."""
        from .reporting.html_report import write_html_report

        return write_html_report(self, path)

    def save_outputs(
        self,
        output_dir: str | Path,
        *,
        output_json: str | Path = "result.json",
        output_html: str | Path = "report.html",
        alpha: float = 0.45,
        colormap: str = "jet",
    ) -> AnalysisResult:
        """Save original, heatmap, overlay, JSON, and standalone HTML artifacts."""
        from .visualization import save_visualizations

        if self._original is None or self._heatmap is None:
            raise OutputWriteError("This result does not contain visualization data.")
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        image_paths = save_visualizations(self._original, self._heatmap, root, alpha, colormap)
        json_path = Path(output_json)
        html_path = Path(output_html)
        if not json_path.is_absolute():
            json_path = root / json_path
        if not html_path.is_absolute():
            html_path = root / html_path
        self.output_files = {
            "original": str(image_paths["original"]),
            "heatmap": str(image_paths["heatmap"]),
            "overlay": str(image_paths["overlay"]),
            "json": str(json_path),
            "html": str(html_path),
        }
        self.to_json(json_path)
        self.to_html(html_path)
        return self
