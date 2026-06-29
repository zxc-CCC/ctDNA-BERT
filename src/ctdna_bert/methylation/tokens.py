from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReadTokenizationConfig:
    max_length: int = 64
    methylated_cpg_token: str = "MG"
    separator_token: str = "[SEP]"
    include_terminal_context: bool = True


@dataclass(frozen=True)
class TokenizedRead:
    tokens: list[str]
    truncated: bool


def tokenize_methylated_read(
    sequence: str,
    methylation: str,
    end_sequence: str = "",
    strand: str = "+",
    config: ReadTokenizationConfig | None = None,
) -> TokenizedRead:
    cfg = config or ReadTokenizationConfig()
    seq = sequence.upper()
    meth = str(methylation)
    end = end_sequence.upper()
    if len(seq) != len(meth):
        raise ValueError("sequence and methylation strings must have equal length")
    if strand == "-":
        seq = seq[::-1]
        meth = meth[::-1]
        end = end[::-1]
    elif strand != "+":
        raise ValueError(f"Unsupported strand: {strand}")

    tokens: list[str] = []
    for idx, base in enumerate(seq):
        is_cpg_c = base == "C" and idx + 1 < len(seq) and seq[idx + 1] == "G"
        if is_cpg_c and meth[idx] in {"1", "M", "m"}:
            tokens.append(cfg.methylated_cpg_token)
        else:
            tokens.append(base)

    if cfg.include_terminal_context and end:
        tokens.append(cfg.separator_token)
        tokens.extend(end)

    truncated = len(tokens) > cfg.max_length
    if truncated:
        tokens = tokens[: cfg.max_length]
    return TokenizedRead(tokens=tokens, truncated=truncated)
