from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from ctdna_bert.methylation.tokens import ReadTokenizationConfig, tokenize_methylated_read
from ctdna_bert.readprep.schema import MethylatedReadRecord


DEFAULT_VOCABULARY: dict[str, int] = {
    "[UNK]": 0,
    "[CLS]": 1,
    "[SEP]": 2,
    "[PAD]": 3,
    "[MASK]": 4,
    "A": 5,
    "C": 6,
    "G": 7,
    "T": 8,
    "N": 9,
    "MG": 10,
}


@dataclass(frozen=True)
class ReadFeatureConfig:
    max_length: int = 64
    label_to_id: Mapping[str, int] = field(default_factory=dict)
    vocabulary: Mapping[str, int] = field(default_factory=lambda: dict(DEFAULT_VOCABULARY))
    pad_to_max_length: bool = True
    include_terminal_context: bool = True

    @property
    def pad_token_id(self) -> int:
        return int(self.vocabulary["[PAD]"])

    @property
    def unknown_token_id(self) -> int:
        return int(self.vocabulary["[UNK]"])


@dataclass(frozen=True)
class ReadFeatureEncoder:
    config: ReadFeatureConfig = field(default_factory=ReadFeatureConfig)

    @property
    def vocabulary(self) -> Mapping[str, int]:
        return self.config.vocabulary

    def encode(self, record: MethylatedReadRecord) -> dict[str, object]:
        tokenized = tokenize_methylated_read(
            record.sequence,
            record.methylation,
            end_sequence=record.terminal_context,
            strand=record.strand,
            config=ReadTokenizationConfig(
                max_length=self.config.max_length,
                include_terminal_context=self.config.include_terminal_context,
            ),
        )
        tokens = tokenized.tokens
        input_ids = [int(self.vocabulary.get(token, self.config.unknown_token_id)) for token in tokens]
        attention_mask = [1] * len(input_ids)
        token_type_ids = _token_type_ids(tokens)
        methylation_state_ids = _methylation_state_ids(tokens)
        if self.config.pad_to_max_length:
            input_ids = _pad(input_ids, self.config.max_length, self.config.pad_token_id)
            attention_mask = _pad(attention_mask, self.config.max_length, 0)
            token_type_ids = _pad(token_type_ids, self.config.max_length, 0)
            methylation_state_ids = _pad(methylation_state_ids, self.config.max_length, 0)

        label = _label_for_record(record, self.config.label_to_id)
        return {
            "sample_id": record.sample_id,
            "read_id": record.read_id,
            "seqnames": record.chrom,
            "strand": record.strand_id,
            "start": record.start,
            "end": record.end,
            "end_positions": record.terminal_position,
            "modified_seq": record.modified_sequence(),
            "end_f": record.terminal_context,
            "alpha_values": float(record.alpha_value),
            "group": record.group or "",
            "labels": label,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "methylation_state_ids": methylation_state_ids,
            "tokens": tokens,
            "truncated": bool(tokenized.truncated),
            "mapping_quality": record.mapping_quality if record.mapping_quality is not None else -1,
        }


def _label_for_record(record: MethylatedReadRecord, label_to_id: Mapping[str, int]) -> int:
    if record.group is None:
        return -1
    if record.group in label_to_id:
        return int(label_to_id[record.group])
    return -1


def _token_type_ids(tokens: list[str]) -> list[int]:
    ids: list[int] = []
    current = 0
    for token in tokens:
        ids.append(current)
        if token == "[SEP]":
            current = 1
    return ids


def _methylation_state_ids(tokens: list[str]) -> list[int]:
    return [1 if token == "MG" else 0 for token in tokens]


def _pad(values: list[int], max_length: int, pad_value: int) -> list[int]:
    if len(values) >= max_length:
        return values[:max_length]
    return values + [pad_value] * (max_length - len(values))
