"""Native ctDNA-BERT implementation.

The package keeps a local BERT-style model implementation visible in source
control instead of making the publication package depend on an opaque external
model wrapper.
"""

from .attention import CtdnaBertSelfAttention, RelativePositionBias
from .components import NATIVE_MODEL_COMPONENTS, NativeModelComponent
from .configuration import CtdnaBertBackboneConfig, NativeBertTopology
from .embeddings import MethylationAwareEmbeddings
from .encoder import CtdnaBertEncoder, CtdnaBertLayer
from .heads import CtdnaBertPooler, CtdnaMlmHead, ReadClassificationHead
from .masking import MaskingResult, MethylationMaskingCollator
from .modeling import (
    CtdnaBertForPreTraining,
    CtdnaBertModel,
)
from .torch_utils import (
    MissingTorchDependencyError,
    torch_available,
)

__all__ = [
    "CtdnaBertBackboneConfig",
    "CtdnaBertEncoder",
    "CtdnaBertForPreTraining",
    "CtdnaBertLayer",
    "CtdnaBertModel",
    "CtdnaBertPooler",
    "CtdnaBertSelfAttention",
    "CtdnaMlmHead",
    "MaskingResult",
    "MethylationMaskingCollator",
    "MethylationAwareEmbeddings",
    "MissingTorchDependencyError",
    "NATIVE_MODEL_COMPONENTS",
    "NativeModelComponent",
    "NativeBertTopology",
    "ReadClassificationHead",
    "RelativePositionBias",
    "torch_available",
]
