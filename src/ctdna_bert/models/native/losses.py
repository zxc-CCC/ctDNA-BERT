from __future__ import annotations

from .configuration import CtdnaBertBackboneConfig
from .torch_utils import F, require_torch


def masked_lm_loss(mlm_logits, mlm_labels, config: CtdnaBertBackboneConfig):
    require_torch()
    return F.cross_entropy(mlm_logits.view(-1, config.vocab_size), mlm_labels.view(-1), ignore_index=-100)


def read_classification_loss(read_logits, read_labels):
    require_torch()
    return F.cross_entropy(read_logits.view(-1, read_logits.size(-1)), read_labels.view(-1))


def compose_pretraining_loss(mlm_logits, read_logits, mlm_labels, read_labels, config: CtdnaBertBackboneConfig):
    loss = None
    if mlm_labels is not None:
        loss = masked_lm_loss(mlm_logits, mlm_labels, config)
    if read_labels is not None:
        read_loss = read_classification_loss(read_logits, read_labels)
        loss = read_loss if loss is None else loss + read_loss
    return loss

