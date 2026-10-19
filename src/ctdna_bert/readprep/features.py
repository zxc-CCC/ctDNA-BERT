from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from ctdna_bert.methylation.subword import load_read_tokenizer
from ctdna_bert.methylation.tokens import ReadTokenizationConfig, tokenize_methylated_read
from ctdna_bert.readprep.schema import MethylatedReadRecord
from ctdna_bert.readprep.validation import validate_integer, validate_label_map


@dataclass(frozen=True)
class ReadFeatureConfig:
    max_length: int = 64
    label_to_id: Mapping[str, int] = field(default_factory=dict)
    pad_to_max_length: bool = True
    include_terminal_context: bool = True
    tokenizer_path: str | None = None
    max_bases: int = 200

    def __post_init__(self) -> None:
        validate_integer(self.max_length, name="max_length", minimum=3)
        validate_integer(self.max_bases, name="max_bases", minimum=1)
        validate_label_map(self.label_to_id)

    @property
    def pad_token_id(self) -> int:
        return load_read_tokenizer(self.tokenizer_path).control_ids["pad"]

    @property
    def unknown_token_id(self) -> int:
        return load_read_tokenizer(self.tokenizer_path).control_ids["unk"]


@dataclass(frozen=True)
class ReadFeatureEncoder:
    config: ReadFeatureConfig = field(default_factory=ReadFeatureConfig)

    @property
    def vocabulary(self) -> Mapping[str, int]:
        return load_read_tokenizer(self.config.tokenizer_path).vocabulary

    def encode(self, record: MethylatedReadRecord) -> dict[str, object]:
        terminal = record.terminal_context
        if not terminal:
            modified = record.modified_sequence()
            terminal = modified[-6:] if record.strand == "+" else modified[:6]
        tokenized = tokenize_methylated_read(
            record.sequence, record.methylation, end_sequence=terminal, strand=record.strand,
            config=ReadTokenizationConfig(max_length=self.config.max_length, max_bases=self.config.max_bases,
                                          include_terminal_context=self.config.include_terminal_context,
                                          tokenizer_path=self.config.tokenizer_path),
        )
        input_ids, attention_mask = list(tokenized.input_ids), list(tokenized.attention_mask)
        token_type_ids = list(tokenized.token_type_ids)
        tokens = list(tokenized.tokens)
        methylation_state_ids = [int("M" in token and token not in {"[MASK]"}) for token in tokens]
        if self.config.pad_to_max_length:
            count = self.config.max_length - len(input_ids)
            input_ids.extend([self.config.pad_token_id] * count)
            attention_mask.extend([0] * count)
            token_type_ids.extend([0] * count)
            methylation_state_ids.extend([0] * count)
            tokens.extend(["[PAD]"] * count)
        return {
            "sample_id": record.sample_id, "read_id": record.read_id, "seqnames": record.chrom,
            "strand": record.strand_id, "start": record.start, "end": record.end,
            "end_positions": record.terminal_position, "modified_seq": tokenized.oriented_body,
            "end_f": tokenized.oriented_terminal, "alpha_values": float(record.alpha_value),
            "group": record.group or "", "labels": _label_for_record(record, self.config.label_to_id),
            "input_ids": input_ids, "attention_mask": attention_mask, "token_type_ids": token_type_ids,
            "methylation_state_ids": methylation_state_ids, "tokens": tokens,
            "truncated": tokenized.truncated, "body_token_count": tokenized.body_token_count,
            "terminal_token_count": tokenized.terminal_token_count,
            "tokenizer_sha256": tokenized.tokenizer_sha256,
            "mapping_quality": record.mapping_quality if record.mapping_quality is not None else -1,
        }


def _label_for_record(record: MethylatedReadRecord, label_to_id: Mapping[str, int]) -> int:
    if record.group is None:
        return -1
    if record.group in label_to_id:
        return int(label_to_id[record.group])
    return -1
