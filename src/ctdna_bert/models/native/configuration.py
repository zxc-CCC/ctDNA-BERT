from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Integral, Real


@dataclass(frozen=True)
class CtdnaBertBackboneConfig:
    vocab_size: int = 4098
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    max_position_embeddings: int = 64
    type_vocab_size: int = 2
    num_methylation_states: int = 4
    num_fragment_bins: int = 32
    num_channel_types: int = 4
    pad_token_id: int = 3
    mask_token_id: int = 4
    cls_token_id: int = 1
    sep_token_id: int = 2
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    layer_norm_eps: float = 1e-12
    initializer_range: float = 0.02
    use_relative_position_bias: bool = False
    use_methylation_state_embeddings: bool = False
    use_fragment_bin_embeddings: bool = False
    use_channel_type_embeddings: bool = False
    tie_mlm_decoder_to_input_embeddings: bool = True
    classifier_dropout: float | None = None
    special_token_roles: dict[str, int] = field(
        default_factory=lambda: {
            "cls": 1,
            "sep": 2,
            "pad": 3,
            "mask": 4,
        }
    )

    def __post_init__(self) -> None:
        for name in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size",
                     "max_position_embeddings", "type_vocab_size", "num_methylation_states", "num_fragment_bins",
                     "num_channel_types"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        for name in ("hidden_dropout_prob", "attention_probs_dropout_prob", "classifier_dropout"):
            value = getattr(self, name)
            if name == "classifier_dropout" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be a finite probability in [0, 1]")
        for name in ("layer_norm_eps", "initializer_range"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        token_ids = [self.pad_token_id, self.mask_token_id, self.cls_token_id, self.sep_token_id,
                     *self.special_token_roles.values()]
        if any(isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < self.vocab_size
               for value in token_ids):
            raise ValueError("Special token IDs must be integers within vocab_size")

    @property
    def head_size(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def all_special_token_ids(self) -> set[int]:
        return set(self.special_token_roles.values()) | {self.pad_token_id, self.mask_token_id}


@dataclass(frozen=True)
class NativeBertTopology:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    head_size: int
    embedding_shape: tuple[int, int]
    max_position_embeddings: int
    estimated_trainable_parameters: int

    @classmethod
    def from_config(cls, config: CtdnaBertBackboneConfig) -> "NativeBertTopology":
        return cls(
            hidden_size=config.hidden_size,
            num_hidden_layers=config.num_hidden_layers,
            num_attention_heads=config.num_attention_heads,
            head_size=config.head_size,
            embedding_shape=(config.vocab_size, config.hidden_size),
            max_position_embeddings=config.max_position_embeddings,
            estimated_trainable_parameters=estimate_parameter_count(config),
        )


def estimate_parameter_count(config: CtdnaBertBackboneConfig) -> int:
    hidden = config.hidden_size
    embedding_parameters = config.vocab_size * hidden
    embedding_parameters += config.max_position_embeddings * hidden
    embedding_parameters += config.type_vocab_size * hidden
    if config.use_methylation_state_embeddings:
        embedding_parameters += config.num_methylation_states * hidden
    if config.use_fragment_bin_embeddings:
        embedding_parameters += config.num_fragment_bins * hidden
    if config.use_channel_type_embeddings:
        embedding_parameters += config.num_channel_types * hidden
    embedding_parameters += hidden * 2

    attention_parameters = 4 * (hidden * hidden + hidden)
    feed_forward_parameters = hidden * config.intermediate_size + config.intermediate_size
    feed_forward_parameters += config.intermediate_size * hidden + hidden
    layer_norm_parameters = 4 * hidden
    relative_bias_parameters = (
        config.num_attention_heads * (2 * config.max_position_embeddings - 1)
        if config.use_relative_position_bias
        else 0
    )
    encoder_parameters = config.num_hidden_layers * (
        attention_parameters + feed_forward_parameters + layer_norm_parameters + relative_bias_parameters
    )

    mlm_head_parameters = hidden * hidden + hidden * 3
    if not config.tie_mlm_decoder_to_input_embeddings:
        mlm_head_parameters += hidden * config.vocab_size + config.vocab_size
    classifier_parameters = hidden * 2 + 2
    return embedding_parameters + encoder_parameters + mlm_head_parameters + classifier_parameters

