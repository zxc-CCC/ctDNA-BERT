from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class MaskingResult:
    input_ids: np.ndarray
    labels: np.ndarray
    loss_mask: np.ndarray


@dataclass(frozen=True)
class MethylationMaskingCollator:
    mask_token_id: int
    pad_token_id: int
    special_token_ids: Iterable[int]
    mlm_probability: float = 0.15
    seed: int | None = None
    random_token_probability: float = 0.0

    def mask(self, input_ids: np.ndarray) -> MaskingResult:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be a two-dimensional [batch, sequence] array")
        if not 0.0 <= self.mlm_probability <= 1.0:
            raise ValueError("mlm_probability must be between 0 and 1")
        if not 0.0 <= self.random_token_probability <= 1.0:
            raise ValueError("random_token_probability must be between 0 and 1")

        tokens = np.array(input_ids, copy=True)
        labels = np.full(tokens.shape, -100, dtype=np.int64)
        eligible = self._eligible_mask(tokens)
        rng = np.random.default_rng(self.seed)
        selected = eligible & (rng.random(tokens.shape) < self.mlm_probability)
        labels[selected] = tokens[selected]

        randomize = selected & (rng.random(tokens.shape) < self.random_token_probability)
        tokens[selected & ~randomize] = self.mask_token_id
        if np.any(randomize):
            high = int(tokens.max(initial=self.mask_token_id)) + 1
            tokens[randomize] = rng.integers(0, high=max(high, self.mask_token_id + 1), size=int(randomize.sum()))
        return MaskingResult(input_ids=tokens, labels=labels, loss_mask=selected)

    def _eligible_mask(self, tokens: np.ndarray) -> np.ndarray:
        special = np.isin(tokens, list(set(self.special_token_ids) | {self.pad_token_id, self.mask_token_id}))
        return ~special

