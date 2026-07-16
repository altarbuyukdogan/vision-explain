"""Compute-device selection."""

from __future__ import annotations

from typing import Literal

import torch

from .exceptions import DeviceUnavailableError

DeviceChoice = Literal["auto", "cpu", "cuda"]


def resolve_device(requested: str) -> tuple[torch.device, list[str]]:
    """Resolve auto/cpu/cuda without silently overriding explicit choices."""
    if requested not in {"auto", "cpu", "cuda"}:
        raise DeviceUnavailableError(
            f"Unknown device '{requested}'. Choose one of: auto, cpu, cuda."
        )
    if requested == "cpu":
        return torch.device("cpu"), []
    available = torch.cuda.is_available()
    if requested == "cuda":
        if not available:
            raise DeviceUnavailableError("CUDA was requested but is not available on this system.")
        return torch.device("cuda"), []
    if available:
        return torch.device("cuda"), []
    return torch.device("cpu"), ["CUDA is unavailable; auto selected CPU."]
