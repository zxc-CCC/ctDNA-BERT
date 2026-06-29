from __future__ import annotations

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
except ModuleNotFoundError:  # pragma: no cover - import safety for minimal environments.
    torch = None
    nn = None
    F = None


class MissingTorchDependencyError(RuntimeError):
    """Raised when native tensor execution is requested without PyTorch."""


def torch_available() -> bool:
    return torch is not None


def require_torch() -> None:
    if torch is None:
        raise MissingTorchDependencyError("Install torch>=2.0 to instantiate the native ctDNA-BERT model")


def expand_attention_mask(attention_mask, dtype):
    require_torch()
    if attention_mask.dim() == 2:
        attention_mask = attention_mask[:, None, None, :]
    elif attention_mask.dim() == 3:
        attention_mask = attention_mask[:, None, :, :]
    return (1.0 - attention_mask.to(dtype=dtype)) * torch.finfo(dtype).min

