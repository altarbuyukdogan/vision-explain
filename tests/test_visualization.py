from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vision_explain.visualization import create_visualizations, resize_heatmap, save_visualizations


def test_visualizations_preserve_size_and_inputs(tmp_path: Path) -> None:
    original = Image.new("RGB", (31, 19), (50, 100, 150))
    heatmap = np.linspace(0, 1, 20, dtype=np.float32).reshape(4, 5)
    before = heatmap.copy()
    colored, overlay = create_visualizations(original, heatmap, 0.4, "viridis")
    assert colored.size == overlay.size == original.size
    assert colored.mode == overlay.mode == "RGB"
    assert np.array_equal(heatmap, before)
    paths = save_visualizations(original, heatmap, tmp_path, 0.4, "magma")
    assert all(path.is_file() for path in paths.values())


@pytest.mark.parametrize("alpha", [-0.1, 1.1])
def test_invalid_alpha(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        create_visualizations(Image.new("RGB", (2, 2)), np.ones((1, 1)), alpha)


def test_invalid_colormap_and_heatmap() -> None:
    with pytest.raises(ValueError, match="colormap"):
        create_visualizations(Image.new("RGB", (2, 2)), np.ones((1, 1)), colormap="rainbow")
    with pytest.raises(ValueError, match="two-dimensional"):
        resize_heatmap(np.ones((1, 2, 3)), (2, 2))
