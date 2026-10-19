"""Local BPE loading and paired body/terminal encoding with stable token IDs."""

from __future__ import annotations

import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Mapping


def tokenizer_fingerprint(backend_json: str, control_ids: Mapping[str, int]) -> str:
    backend = json.loads(backend_json)
    backend.pop("padding", None)
    backend.pop("truncation", None)
    payload = {"backend": backend, "control_ids": dict(control_ids)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def default_tokenizer_path() -> Path:
    checkout = Path(__file__).resolve().parents[3] / "resources" / "tokenizer"
    installed = Path(sys.prefix) / "share" / "ctdna-bert" / "tokenizer"
    for candidate in (checkout, installed):
        if (candidate / "tokenizer.json").is_file():
            return candidate
    raise FileNotFoundError("The packaged tokenizer was not found; provide --tokenizer with a local tokenizer directory")


class SubwordReadTokenizer:
    def __init__(self, path: str | Path | None = None):
        from tokenizers import Tokenizer

        self.path = Path(path).expanduser().resolve() if path is not None else default_tokenizer_path()
        tokenizer_file = self.path if self.path.is_file() else self.path / "tokenizer.json"
        self.engine = Tokenizer.from_file(str(tokenizer_file))
        self.engine.no_padding()
        self.engine.no_truncation()
        self.file_sha256 = hashlib.sha256(tokenizer_file.read_bytes()).hexdigest()
        self.vocabulary = self.engine.get_vocab(with_added_tokens=True)
        self.control_ids = {}
        for role, token in {"unk": "[UNK]", "cls": "[CLS]", "sep": "[SEP]", "pad": "[PAD]", "mask": "[MASK]"}.items():
            token_id = self.engine.token_to_id(token)
            if token_id is None:
                raise ValueError(f"Tokenizer is missing required control token {token}")
            self.control_ids[role] = token_id
        if len(set(self.control_ids.values())) != 5:
            raise ValueError("Control token IDs must be distinct")
        self.sha256 = tokenizer_fingerprint(self.engine.to_str(), self.control_ids)

    def encode_pair(self, body: str, terminal: str, *, max_length: int, pad: bool = False) -> dict[str, object]:
        body_encoding = self.engine.encode(body, add_special_tokens=False)
        terminal_encoding = self.engine.encode(terminal, add_special_tokens=False) if terminal else None
        terminal_ids = terminal_encoding.ids if terminal_encoding is not None else []
        controls = 3 if terminal else 2
        body_budget = max_length - controls - len(terminal_ids)
        if body_budget < 1:
            raise ValueError("max_length is too small to retain the terminal segment and at least one body token")
        body_ids = body_encoding.ids[:body_budget]
        ids = [self.control_ids["cls"], *body_ids, self.control_ids["sep"]]
        types = [0] * len(ids)
        if terminal:
            ids.extend([*terminal_ids, self.control_ids["sep"]])
            types.extend([1] * (len(terminal_ids) + 1))
        mask = [1] * len(ids)
        if pad:
            count = max_length - len(ids)
            ids.extend([self.control_ids["pad"]] * count)
            types.extend([0] * count)
            mask.extend([0] * count)
        return {
            "input_ids": ids, "attention_mask": mask, "token_type_ids": types,
            "tokens": [self.engine.id_to_token(token_id) for token_id in ids],
            "truncated": len(body_ids) < len(body_encoding.ids),
            "body_token_count": len(body_ids), "terminal_token_count": len(terminal_ids),
            "tokenizer_sha256": self.sha256,
        }


@lru_cache(maxsize=8)
def load_read_tokenizer(path: str | None = None) -> SubwordReadTokenizer:
    return SubwordReadTokenizer(path)
