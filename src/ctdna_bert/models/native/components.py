from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NativeModelComponent:
    key: str
    module_path: str
    responsibility: str


NATIVE_MODEL_COMPONENTS: tuple[NativeModelComponent, ...] = (
    NativeModelComponent(
        key="embeddings",
        module_path="ctdna_bert.models.native.embeddings",
        responsibility="Token, position, methylation-state, fragment-bin and channel embeddings.",
    ),
    NativeModelComponent(
        key="attention",
        module_path="ctdna_bert.models.native.attention",
        responsibility="Relative-position multi-head self-attention and attention-mask expansion.",
    ),
    NativeModelComponent(
        key="encoder",
        module_path="ctdna_bert.models.native.encoder",
        responsibility="Residual Transformer encoder layers with GELU feed-forward blocks.",
    ),
    NativeModelComponent(
        key="heads",
        module_path="ctdna_bert.models.native.heads",
        responsibility="MLM transform/decoder and read-level classification heads.",
    ),
    NativeModelComponent(
        key="losses",
        module_path="ctdna_bert.models.native.losses",
        responsibility="Masked-token and read-label loss composition.",
    ),
    NativeModelComponent(
        key="modeling",
        module_path="ctdna_bert.models.native.modeling",
        responsibility="Backbone and pretraining wrapper orchestration.",
    ),
)

