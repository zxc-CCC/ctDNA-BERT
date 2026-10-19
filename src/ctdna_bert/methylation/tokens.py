from __future__ import annotations

from dataclasses import dataclass, field

from ctdna_bert.methylation.subword import load_read_tokenizer


@dataclass(frozen=True)
class ReadTokenizationConfig:
    max_length: int = 64
    max_bases: int = 200
    methylated_cpg_token: str = "M"
    separator_token: str = "[SEP]"
    include_terminal_context: bool = True
    tokenizer_path: str | None = None

    def __post_init__(self):
        if isinstance(self.max_length, bool) or not isinstance(self.max_length, int) or self.max_length < 3:
            raise ValueError("max_length must be an integer >=3")
        if isinstance(self.max_bases, bool) or not isinstance(self.max_bases, int) or self.max_bases < 1:
            raise ValueError("max_bases must be a positive integer")


@dataclass(frozen=True)
class TokenizedRead:
    tokens: list[str]
    truncated: bool
    input_ids: list[int] = field(default_factory=list)
    attention_mask: list[int] = field(default_factory=list)
    token_type_ids: list[int] = field(default_factory=list)
    body_token_count: int = 0
    terminal_token_count: int = 0
    tokenizer_sha256: str = ""
    oriented_body: str = ""
    oriented_terminal: str = ""


def methylation_string(sequence: str, methylation: str) -> str:
    if len(sequence) != len(methylation):
        raise ValueError("sequence and methylation strings must have equal length")
    # Calls are attached before reversing so a methylated CG becomes GM on
    # the reverse-oriented input instead of losing its methylation annotation.
    return "".join("M" if state in {"1", "M", "m", "Z"} else base
                   for base, state in zip(sequence.upper(), methylation))


def tokenize_methylated_read(
    sequence: str,
    methylation: str,
    end_sequence: str = "",
    strand: str = "+",
    config: ReadTokenizationConfig | None = None,
) -> TokenizedRead:
    cfg = config or ReadTokenizationConfig()
    body = methylation_string(sequence, str(methylation))
    terminal = end_sequence.upper() if cfg.include_terminal_context else ""
    if strand == "-":
        body, terminal = body[::-1], terminal[::-1]
    elif strand != "+":
        raise ValueError(f"Unsupported strand: {strand}")
    bases_truncated = len(body) > cfg.max_bases
    body = body[:cfg.max_bases]
    encoded = load_read_tokenizer(cfg.tokenizer_path).encode_pair(body, terminal, max_length=cfg.max_length)
    return TokenizedRead(**{**encoded, "truncated": bool(encoded["truncated"] or bases_truncated)},
                         oriented_body=body, oriented_terminal=terminal)
