from __future__ import annotations

from .configuration import CtdnaBertBackboneConfig
from .embeddings import MethylationAwareEmbeddings
from .encoder import CtdnaBertEncoder
from .heads import CtdnaBertPooler, CtdnaMlmHead, ReadClassificationHead
from .initialization import initialize_module_weights
from .losses import compose_pretraining_loss
from .torch_utils import MissingTorchDependencyError, nn, torch

if torch is None:

    class CtdnaBertModel:  # type: ignore[no-redef]
        def __init__(self, *_args, **_kwargs) -> None:
            raise MissingTorchDependencyError("Install torch>=1.13.0 to instantiate CtdnaBertModel")

    class CtdnaBertForPreTraining:  # type: ignore[no-redef]
        def __init__(self, *_args, **_kwargs) -> None:
            raise MissingTorchDependencyError("Install torch>=1.13.0 to instantiate CtdnaBertForPreTraining")

else:

    class CtdnaBertModel(nn.Module):  # type: ignore[no-redef]
        def __init__(self, config: CtdnaBertBackboneConfig) -> None:
            super().__init__()
            self.config = config
            self.embeddings = MethylationAwareEmbeddings(config)
            self.encoder = CtdnaBertEncoder(config)
            self.pooler = CtdnaBertPooler(config)
            self.apply(lambda module: initialize_module_weights(module, config))

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            token_type_ids: torch.Tensor | None = None,
            methylation_state_ids: torch.Tensor | None = None,
            fragment_bin_ids: torch.Tensor | None = None,
            channel_type_ids: torch.Tensor | None = None,
            output_attentions: bool = False,
        ) -> dict[str, torch.Tensor | tuple[torch.Tensor, ...]]:
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
            hidden_states = self.embeddings(
                input_ids,
                token_type_ids=token_type_ids,
                methylation_state_ids=methylation_state_ids,
                fragment_bin_ids=fragment_bin_ids,
                channel_type_ids=channel_type_ids,
            )
            encoder_output = self.encoder(hidden_states, attention_mask, output_attentions)
            last_hidden_state = encoder_output["last_hidden_state"]
            return {
                "last_hidden_state": last_hidden_state,
                "pooler_output": self.pooler(last_hidden_state),
                "attentions": encoder_output["attentions"],
            }


    class CtdnaBertForPreTraining(nn.Module):  # type: ignore[no-redef]
        def __init__(self, config: CtdnaBertBackboneConfig, num_read_labels: int = 2) -> None:
            super().__init__()
            self.config = config
            self.bert = CtdnaBertModel(config)
            self.mlm = CtdnaMlmHead(config, self.bert.embeddings.word_embeddings.weight)
            self.read_classifier = ReadClassificationHead(config, num_labels=num_read_labels)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            token_type_ids: torch.Tensor | None = None,
            methylation_state_ids: torch.Tensor | None = None,
            fragment_bin_ids: torch.Tensor | None = None,
            channel_type_ids: torch.Tensor | None = None,
            mlm_labels: torch.Tensor | None = None,
            read_labels: torch.Tensor | None = None,
            output_attentions: bool = False,
        ) -> dict[str, torch.Tensor | tuple[torch.Tensor, ...] | None]:
            backbone = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                methylation_state_ids=methylation_state_ids,
                fragment_bin_ids=fragment_bin_ids,
                channel_type_ids=channel_type_ids,
                output_attentions=output_attentions,
            )
            sequence_output = backbone["last_hidden_state"]
            pooled_output = backbone["pooler_output"]
            mlm_logits = self.mlm(sequence_output)
            read_logits = self.read_classifier(pooled_output)
            return {
                "loss": compose_pretraining_loss(mlm_logits, read_logits, mlm_labels, read_labels, self.config),
                "mlm_logits": mlm_logits,
                "read_logits": read_logits,
                "last_hidden_state": sequence_output,
                "pooler_output": pooled_output,
                "attentions": backbone["attentions"],
            }

