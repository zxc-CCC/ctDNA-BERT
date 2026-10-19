from __future__ import annotations

from .configuration import CtdnaBertBackboneConfig
from .torch_utils import F, MissingTorchDependencyError, expand_attention_mask, nn, torch

if torch is None:

    class RelativePositionBias:  # type: ignore[no-redef]
        def __init__(self, *_args, **_kwargs) -> None:
            raise MissingTorchDependencyError("Install torch>=1.13.0 to instantiate RelativePositionBias")

    class CtdnaBertSelfAttention:  # type: ignore[no-redef]
        def __init__(self, *_args, **_kwargs) -> None:
            raise MissingTorchDependencyError("Install torch>=1.13.0 to instantiate CtdnaBertSelfAttention")

else:

    class RelativePositionBias(nn.Module):  # type: ignore[no-redef]
        def __init__(self, config: CtdnaBertBackboneConfig) -> None:
            super().__init__()
            self.max_position_embeddings = config.max_position_embeddings
            self.relative_attention_bias = nn.Embedding(
                2 * config.max_position_embeddings - 1,
                config.num_attention_heads,
            )

        def forward(self, sequence_length: int, device: torch.device) -> torch.Tensor:
            positions = torch.arange(sequence_length, device=device)
            relative_positions = positions[:, None] - positions[None, :]
            relative_positions = relative_positions + self.max_position_embeddings - 1
            relative_positions = relative_positions.clamp(0, 2 * self.max_position_embeddings - 2)
            bias = self.relative_attention_bias(relative_positions)
            return bias.permute(2, 0, 1).unsqueeze(0)


    class CtdnaBertSelfAttention(nn.Module):  # type: ignore[no-redef]
        def __init__(self, config: CtdnaBertBackboneConfig) -> None:
            super().__init__()
            self.num_heads = config.num_attention_heads
            self.head_size = config.head_size
            self.all_head_size = self.num_heads * self.head_size
            self.query = nn.Linear(config.hidden_size, self.all_head_size)
            self.key = nn.Linear(config.hidden_size, self.all_head_size)
            self.value = nn.Linear(config.hidden_size, self.all_head_size)
            self.output = nn.Linear(config.hidden_size, config.hidden_size)
            self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
            self.relative_position_bias = RelativePositionBias(config) if config.use_relative_position_bias else None

        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            output_attentions: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            query = self._transpose_for_scores(self.query(hidden_states))
            key = self._transpose_for_scores(self.key(hidden_states))
            value = self._transpose_for_scores(self.value(hidden_states))

            attention_scores = torch.matmul(query, key.transpose(-1, -2)) / (self.head_size**0.5)
            if self.relative_position_bias is not None:
                attention_scores = attention_scores + self.relative_position_bias(
                    hidden_states.size(1),
                    hidden_states.device,
                )
            if attention_mask is not None:
                attention_scores = attention_scores + expand_attention_mask(attention_mask, attention_scores.dtype)
            attention_probs = self.dropout(F.softmax(attention_scores, dim=-1))
            context = torch.matmul(attention_probs, value)
            context = context.transpose(1, 2).contiguous().view(hidden_states.size(0), hidden_states.size(1), -1)
            output = self.output(context)
            return output, attention_probs if output_attentions else None

        def _transpose_for_scores(self, tensor: torch.Tensor) -> torch.Tensor:
            new_shape = tensor.size()[:-1] + (self.num_heads, self.head_size)
            tensor = tensor.view(new_shape)
            return tensor.permute(0, 2, 1, 3)

