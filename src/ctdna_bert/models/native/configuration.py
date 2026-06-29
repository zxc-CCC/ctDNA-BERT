from __future__ import annotations

from dataclasses import dataclass, field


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
    use_relative_position_bias: bool = True
    use_methylation_state_embeddings: bool = True
    use_fragment_bin_embeddings: bool = True
    use_channel_type_embeddings: bool = True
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
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.max_position_embeddings <= 0:
            raise ValueError("max_position_embeddings must be positive")
        if self.num_hidden_layers <= 0:
            raise ValueError("num_hidden_layers must be positive")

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

