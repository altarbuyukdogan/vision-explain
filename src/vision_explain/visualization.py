"""Deterministic Grad-CAM heatmap and overlay rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .exceptions import OutputWriteError

_COLORMAPS: dict[str, tuple[tuple[float, tuple[int, int, int]], ...]] = {
    "jet": ((0.0, (0, 0, 128)), (0.35, (0, 200, 255)), (0.65, (255, 235, 0)), (1.0, (128, 0, 0))),
    "inferno": (
        (0.0, (0, 0, 4)),
        (0.33, (87, 15, 109)),
        (0.66, (249, 142, 8)),
        (1.0, (252, 255, 164)),
    ),
    "magma": (
        (0.0, (0, 0, 4)),
        (0.33, (109, 15, 124)),
        (0.66, (237, 104, 77)),
        (1.0, (252, 253, 191)),
    ),
    "viridis": (
        (0.0, (68, 1, 84)),
        (0.33, (49, 104, 142)),
        (0.66, (53, 183, 121)),
        (1.0, (253, 231, 37)),
    ),
}


def validate_visualization_options(alpha: float, colormap: str) -> None:
    """Validate blend and palette settings."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be between 0 and 1; received {alpha}.")
    if colormap not in _COLORMAPS:
        raise ValueError(f"Unknown colormap '{colormap}'. Choose: {', '.join(_COLORMAPS)}.")


def resize_heatmap(
    heatmap: NDArray[np.floating[Any]], size: tuple[int, int]
) -> NDArray[np.float32]:
    """Resize a normalized 2-D heatmap with high-quality bicubic interpolation."""
    array = np.asarray(heatmap, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"heatmap must be two-dimensional; received shape {array.shape}.")
    image = Image.fromarray(np.clip(array, 0.0, 1.0), mode="F")
    return np.asarray(image.resize(size, Image.Resampling.BICUBIC), dtype=np.float32).clip(0, 1)


def colorize_heatmap(heatmap: NDArray[np.floating[Any]], colormap: str = "jet") -> Image.Image:
    """Map a normalized heatmap to an RGB image using explicit color anchors."""
    validate_visualization_options(0.0, colormap)
    values = np.asarray(heatmap, dtype=np.float32).clip(0, 1)
    anchors = _COLORMAPS[colormap]
    positions = np.asarray([item[0] for item in anchors], dtype=np.float32)
    colors = np.asarray([item[1] for item in anchors], dtype=np.float32)
    rgb = np.stack(
        [np.interp(values, positions, colors[:, channel]) for channel in range(3)], axis=-1
    )
    return Image.fromarray(np.rint(rgb).astype(np.uint8), mode="RGB")


def create_visualizations(
    original: Image.Image,
    heatmap: NDArray[np.floating[Any]],
    alpha: float = 0.45,
    colormap: str = "jet",
) -> tuple[Image.Image, Image.Image]:
    """Create a full-resolution color heatmap and RGB overlay."""
    validate_visualization_options(alpha, colormap)
    resized = resize_heatmap(heatmap, original.size)
    colored = colorize_heatmap(resized, colormap)
    overlay = Image.blend(original.convert("RGB"), colored, alpha)
    return colored, overlay


def save_visualizations(
    original: Image.Image,
    heatmap: NDArray[np.floating[Any]],
    output_dir: Path,
    alpha: float = 0.45,
    colormap: str = "jet",
) -> dict[str, Path]:
    """Save the normalized original, heatmap, and overlay as PNG files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    heatmap_image, overlay = create_visualizations(original, heatmap, alpha, colormap)
    paths = {name: output_dir / f"{name}.png" for name in ("original", "heatmap", "overlay")}
    try:
        original.convert("RGB").save(paths["original"], format="PNG")
        heatmap_image.save(paths["heatmap"], format="PNG")
        overlay.save(paths["overlay"], format="PNG")
    except OSError as exc:
        raise OutputWriteError(f"Could not write PNG outputs to '{output_dir}': {exc}") from exc
    return paths
