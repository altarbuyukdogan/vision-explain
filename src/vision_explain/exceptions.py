"""Public exception hierarchy for Vision Explain."""


class VisionExplainError(Exception):
    """Base class for expected Vision Explain failures."""


class ImageLoadError(VisionExplainError):
    """Raised when an image cannot be read or decoded."""


class UnsupportedImageError(ImageLoadError):
    """Raised when an image format or dimensions are unsupported."""


class ModelNotSupportedError(VisionExplainError):
    """Raised when a model is outside the explicit registry."""


class WeightsNotSupportedError(VisionExplainError):
    """Raised when requested weights are unsupported."""


class TargetLayerError(VisionExplainError):
    """Raised when a target layer cannot be resolved safely."""


class InvalidModelOutputError(VisionExplainError):
    """Raised when a model does not return classification logits."""


class GradCAMError(VisionExplainError):
    """Raised when Grad-CAM attribution cannot be computed."""


class DeviceUnavailableError(VisionExplainError):
    """Raised when a requested compute device is unavailable."""


class OutputWriteError(VisionExplainError):
    """Raised when an output artifact cannot be written."""
