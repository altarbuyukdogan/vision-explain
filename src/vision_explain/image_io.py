"""Safe Pillow image decoding and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from .exceptions import ImageLoadError, UnsupportedImageError
from .models import ImageMetadata

SUPPORTED_FORMATS = frozenset({"JPEG", "PNG", "WEBP", "BMP", "TIFF"})
DEFAULT_MAX_PIXELS = 50_000_000


@dataclass(frozen=True, slots=True)
class LoadedImage:
    """Decoded RGB image and source metadata."""

    image: Image.Image
    metadata: ImageMetadata
    warnings: tuple[str, ...]


def load_image(path: str | Path, *, max_pixels: int = DEFAULT_MAX_PIXELS) -> LoadedImage:
    """Decode, orient, validate, and convert an image to RGB."""
    source = Path(path)
    if not source.is_file():
        raise ImageLoadError(f"Image file does not exist: '{source}'.")
    try:
        with Image.open(source) as decoded:
            image_format = decoded.format
            original_mode = decoded.mode
            if image_format not in SUPPORTED_FORMATS:
                supported = ", ".join(sorted(SUPPORTED_FORMATS))
                raise UnsupportedImageError(
                    f"Image '{source}' decoded as {image_format or 'unknown'}, "
                    f"supported: {supported}."
                )
            width, height = decoded.size
            if width <= 0 or height <= 0:
                raise UnsupportedImageError(
                    f"Image '{source}' has invalid dimensions {width}x{height}."
                )
            if width * height > max_pixels:
                raise UnsupportedImageError(
                    f"Image '{source}' has {width * height:,} pixels; limit is {max_pixels:,}."
                )
            decoded.load()
            oriented = ImageOps.exif_transpose(decoded)
            rgb = oriented.convert("RGB").copy()
    except UnsupportedImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageLoadError(f"Could not decode image '{source}': {exc}") from exc
    warnings: tuple[str, ...] = ()
    if original_mode != "RGB":
        warnings = (f"Input image was converted from {original_mode} to RGB.",)
    metadata = ImageMetadata(str(source), rgb.width, rgb.height, image_format, original_mode)
    return LoadedImage(rgb, metadata, warnings)
