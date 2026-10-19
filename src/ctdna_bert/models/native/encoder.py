from __future__ import annotations

from .attention import CtdnaBertSelfAttention
from .configuration import CtdnaBertBackboneConfig
from .torch_utils import F, MissingTorchDependencyError, nn, torch

if torch is None:

    class CtdnaBertLayer:  # type: ignore[no-redef]
        def __init__(self, *_args, **_kwargs) -> None:
            raise MissingTorchDependencyError("Install torch>=1.13.0 to instantiate CtdnaBertLayer")

    class CtdnaBertEncoder:  # type: ignore[no-redef]
        def __init__(self, *_args, **_kwargs) -> None:
            raise MissingTorchDependencyError("Install torch>=1.13.0 to instantiate CtdnaBertEncoder")

else:

    class CtdnaBertLayer(nn.Module):  # type: ignore[no-redef]
        def __init__(self, config: CtdnaBertBackboneConfig) -> None:
            super().__init__()
            self.attention = CtdnaBertSelfAttention(config)
            self.attention_dropout = nn.Dropout(config.hidden_dropout_prob)
            self.attention_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
            self.intermediate = nn.Linear(config.hidden_size, config.intermediate_size)
            self.output = nn.Linear(config.intermediate_size, config.hidden_size)
            self.output_dropout = nn.Dropout(config.hidden_dropout_prob)
            self.output_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            output_attentions: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            attention_output, attention_probs = self.attention(hidden_states, attention_mask, output_attentions)
            hidden_states = self.attention_norm(hidden_states + self.attention_dropout(attention_output))
            intermediate = F.gelu(self.intermediate(hidden_states))
            layer_output = self.output(intermediate)
            hidden_states = self.output_norm(hidden_states + self.output_dropout(layer_output))
            return hidden_states, attention_probs


    class CtdnaBertEncoder(nn.Module):  # type: ignore[no-redef]
        def __init__(self, config: CtdnaBertBackboneConfig) -> None:
            super().__init__()
            self.layers = nn.ModuleList([CtdnaBertLayer(config) for _ in range(config.num_hidden_layers)])

        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            output_attentions: bool = False,
        ) -> dict[str, torch.Tensor | tuple[torch.Tensor, ...]]:
            all_attentions: list[torch.Tensor] = []
            for layer in self.layers:
                hidden_states, attention_probs = layer(hidden_states, attention_mask, output_attentions)
                if attention_probs is not None:
                    all_attentions.append(attention_probs)
            return {
                "last_hidden_state": hidden_states,
                "attentions": tuple(all_attentions),
            }

