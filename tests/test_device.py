import pytest
import torch

from vision_explain.device import resolve_device
from vision_explain.exceptions import DeviceUnavailableError


def test_cpu() -> None:
    device, warnings = resolve_device("cpu")
    assert str(device) == "cpu"
    assert not warnings


def test_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    device, warnings = resolve_device("auto")
    assert str(device) == "cpu"
    assert warnings


def test_cuda_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(DeviceUnavailableError, match="not available"):
        resolve_device("cuda")


def test_invalid_device() -> None:
    with pytest.raises(DeviceUnavailableError, match="Unknown device"):
        resolve_device("mps")
