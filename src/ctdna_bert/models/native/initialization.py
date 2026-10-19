from __future__ import annotations

from .configuration import CtdnaBertBackboneConfig
from .torch_utils import nn, torch


def initialize_module_weights(module, config: CtdnaBertBackboneConfig) -> None:
    if torch is None:
        return
    if isinstance(module, nn.Linear):
        module.weight.data.normal_(mean=0.0, std=config.initializer_range)
        if module.bias is not None:
            module.bias.data.zero_()
    elif isinstance(module, nn.Embedding):
        module.weight.data.normal_(mean=0.0, std=config.initializer_range)
        if module.padding_idx is not None:
            module.weight.data[module.padding_idx].zero_()
    elif isinstance(module, nn.LayerNorm):
        module.bias.data.zero_()
        module.weight.data.fill_(1.0)

