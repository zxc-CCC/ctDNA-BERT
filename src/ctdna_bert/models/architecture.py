from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ModelStage(str, Enum):
    MLM = "masked_language_modeling"
    TISSUE = "tissue_aware_finetuning"
    XENOGRAFT = "xenograft_tumour_background_finetuning"
    PDX_CDX = XENOGRAFT  # Compatibility alias; serialized stage values are unchanged.

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class MultimodalReadBertConfig:
    vocab_size: int = 4098
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    max_position_embeddings: int = 64
    type_vocab_size: int = 2
    pad_token_id: int = 3
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    use_terminal_context: bool = True
    use_methylation_tokens: bool = True
    special_token_roles: dict[str, str] = field(
        default_factory=lambda: {
            "methylated_cpg": "MG",
            "read_terminal_separator": "[SEP]",
            "padding": "[PAD]",
            "unknown": "[UNK]",
        }
    )

    def to_native_config(self):
        from ctdna_bert.models.native import CtdnaBertBackboneConfig

        return CtdnaBertBackboneConfig(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            intermediate_size=self.intermediate_size,
            max_position_embeddings=self.max_position_embeddings,
            type_vocab_size=self.type_vocab_size,
            pad_token_id=self.pad_token_id,
            hidden_dropout_prob=self.hidden_dropout_prob,
            attention_probs_dropout_prob=self.attention_probs_dropout_prob,
        )

    def to_hf_bert_config(self, num_labels: int = 2) -> Any:
        from transformers import BertConfig

        return BertConfig(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            intermediate_size=self.intermediate_size,
            hidden_dropout_prob=self.hidden_dropout_prob,
            attention_probs_dropout_prob=self.attention_probs_dropout_prob,
            max_position_embeddings=self.max_position_embeddings,
            type_vocab_size=self.type_vocab_size,
            pad_token_id=self.pad_token_id,
            num_labels=num_labels,
        )


@dataclass(frozen=True)
class TrainingStageSpec:
    stage: ModelStage
    environment: str
    entrypoint: str
    objective: str
    primary_metric: str
    initializes_from_previous: bool


def build_stage_plan() -> list[TrainingStageSpec]:
    return [
        TrainingStageSpec(
            stage=ModelStage.MLM,
            environment="ctdna_training",
            entrypoint="pipelines/01_pretrain_mlm.py",
            objective="masked methylation-aware read language modeling",
            primary_metric="mlm_loss",
            initializes_from_previous=False,
        ),
        TrainingStageSpec(
            stage=ModelStage.TISSUE,
            environment="ctdna_training",
            entrypoint="pipelines/02_finetune_tissue.py",
            objective="tissue-versus-haematopoietic read discrimination",
            primary_metric="balanced_accuracy",
            initializes_from_previous=True,
        ),
        TrainingStageSpec(
            stage=ModelStage.XENOGRAFT,
            environment="ctdna_training",
            entrypoint="pipelines/03_finetune_xenograft.py",
            objective="human xenograft tumour versus blood-background fine-tuning",
            primary_metric="eval_loss",
            initializes_from_previous=True,
        ),
    ]
