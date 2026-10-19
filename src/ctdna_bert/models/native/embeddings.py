from __future__ import annotations

from .configuration import CtdnaBertBackboneConfig
from .torch_utils import MissingTorchDependencyError, nn, torch

if torch is None:

    class MethylationAwareEmbeddings:  # type: ignore[no-redef]
        def __init__(self, *_args, **_kwargs) -> None:
            raise MissingTorchDependencyError("Install torch>=1.13.0 to instantiate MethylationAwareEmbeddings")

else:

    class MethylationAwareEmbeddings(nn.Module):  # type: ignore[no-redef]
        def __init__(self, config: CtdnaBertBackboneConfig) -> None:
            super().__init__()
            self.config = config
            self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
            self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
            self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)
            self.methylation_state_embeddings = nn.Embedding(config.num_methylation_states, config.hidden_size)
            self.fragment_bin_embeddings = nn.Embedding(config.num_fragment_bins, config.hidden_size)
            self.channel_type_embeddings = nn.Embedding(config.num_channel_types, config.hidden_size)
            self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
            self.dropout = nn.Dropout(config.hidden_dropout_prob)

        def forward(
            self,
            input_ids: torch.Tensor,
            token_type_ids: torch.Tensor | None = None,
            methylation_state_ids: torch.Tensor | None = None,
            fragment_bin_ids: torch.Tensor | None = None,
            channel_type_ids: torch.Tensor | None = None,
        ) -> torch.Tensor:
            batch_size, sequence_length = input_ids.shape
            device = input_ids.device
            position_ids = torch.arange(sequence_length, device=device).unsqueeze(0).expand(batch_size, -1)
            token_type_ids = torch.zeros_like(input_ids) if token_type_ids is None else token_type_ids
            methylation_state_ids = torch.zeros_like(input_ids) if methylation_state_ids is None else methylation_state_ids
            fragment_bin_ids = torch.zeros_like(input_ids) if fragment_bin_ids is None else fragment_bin_ids
            channel_type_ids = torch.zeros_like(input_ids) if channel_type_ids is None else channel_type_ids

            embeddings = self.word_embeddings(input_ids)
            embeddings = embeddings + self.position_embeddings(position_ids)
            embeddings = embeddings + self.token_type_embeddings(token_type_ids)
            if self.config.use_methylation_state_embeddings:
                embeddings = embeddings + self.methylation_state_embeddings(methylation_state_ids)
            if self.config.use_fragment_bin_embeddings:
                embeddings = embeddings + self.fragment_bin_embeddings(fragment_bin_ids)
            if self.config.use_channel_type_embeddings:
                embeddings = embeddings + self.channel_type_embeddings(channel_type_ids)
            return self.dropout(self.layer_norm(embeddings))

