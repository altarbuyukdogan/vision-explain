from pathlib import Path

import pytest
from PIL import Image

from vision_explain.exceptions import ImageLoadError, UnsupportedImageError
from vision_explain.image_io import load_image


@pytest.mark.parametrize("mode", ["RGB", "L", "RGBA"])
def test_load_modes(tmp_path: Path, mode: str) -> None:
    path = tmp_path / f"input-{mode}.png"
    color: int | tuple[int, ...] = (
        80 if mode == "L" else ((20, 30, 40, 128) if mode == "RGBA" else (20, 30, 40))
    )
    Image.new(mode, (13, 9), color).save(path)
    loaded = load_image(path)
    assert loaded.image.mode == "RGB"
    assert loaded.image.size == (13, 9)
    assert loaded.metadata.mode == mode
    assert bool(loaded.warnings) is (mode != "RGB")


def test_missing_and_corrupt(tmp_path: Path) -> None:
    with pytest.raises(ImageLoadError, match="does not exist"):
        load_image(tmp_path / "missing.jpg")
    corrupt = tmp_path / "broken.png"
    corrupt.write_bytes(b"not an image")
    with pytest.raises(ImageLoadError, match="Could not decode"):
        load_image(corrupt)


def test_pixel_limit(image_path: Path) -> None:
    with pytest.raises(UnsupportedImageError, match="limit"):
        load_image(image_path, max_pixels=10)


def test_extension_is_not_trusted(tmp_path: Path) -> None:
    path = tmp_path / "actually-jpeg.png"
    Image.new("RGB", (2, 2)).save(path, format="JPEG")
    assert load_image(path).metadata.format == "JPEG"


def test_exif_orientation_is_applied(tmp_path: Path) -> None:
    path = tmp_path / "oriented.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (8, 4), (20, 40, 60)).save(path, exif=exif)
    loaded = load_image(path)
    assert loaded.image.size == (4, 8)
    assert loaded.metadata.width == 4
    assert loaded.metadata.height == 8


def test_decoded_but_unsupported_format(tmp_path: Path) -> None:
    path = tmp_path / "animation.gif"
    Image.new("RGB", (3, 3)).save(path, format="GIF")
    with pytest.raises(UnsupportedImageError, match="decoded as GIF"):
        load_image(path)
