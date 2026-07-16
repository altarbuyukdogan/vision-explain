"""Safe dotted-path module resolution."""

from __future__ import annotations

import re

from torch import nn

from .exceptions import TargetLayerError

_SEGMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$|^[0-9]+$")


def resolve_layer(model: nn.Module, path: str) -> nn.Module:
    """Resolve a dotted child-module path without evaluating Python expressions."""
    if not path or path.startswith(".") or path.endswith("."):
        raise TargetLayerError(f"Malformed target-layer path: '{path}'.")
    current: object = model
    for segment in path.split("."):
        if not _SEGMENT.fullmatch(segment) or segment.startswith("__"):
            raise TargetLayerError(f"Unsafe or malformed layer segment '{segment}' in '{path}'.")
        if not isinstance(current, nn.Module):
            raise TargetLayerError(f"Path '{path}' traverses an object that is not a module.")
        children = dict(current.named_children())
        if segment not in children:
            raise TargetLayerError(
                f"Target layer '{path}' does not exist (failed at segment '{segment}')."
            )
        current = children[segment]
    if not isinstance(current, nn.Module):
        raise TargetLayerError(f"Target layer '{path}' is not a torch.nn.Module.")
    return current


def find_module_path(model: nn.Module, target: nn.Module) -> str:
    """Return the registered name of a module instance."""
    for name, module in model.named_modules():
        if module is target:
            return name or "<root>"
    return "<custom>"
