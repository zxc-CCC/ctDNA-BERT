from __future__ import annotations

from .configuration import CtdnaBertBackboneConfig
from .torch_utils import F, MissingTorchDependencyError, nn, torch

if torch is None:

    class CtdnaBertPooler:  # type: ignore[no-redef]
        def __init__(self, *_args, **_kwargs) -> None:
            raise MissingTorchDependencyError("Install torch>=1.13.0 to instantiate CtdnaBertPooler")

    class CtdnaBertPredictionHeadTransform:  # type: ignore[no-redef]
        def __init__(self, *_args, **_kwargs) -> None:
            raise MissingTorchDependencyError("Install torch>=1.13.0 to instantiate CtdnaBertPredictionHeadTransform")

    class CtdnaMlmHead:  # type: ignore[no-redef]
        def __init__(self, *_args, **_kwargs) -> None:
            raise MissingTorchDependencyError("Install torch>=1.13.0 to instantiate CtdnaMlmHead")

    class ReadClassificationHead:  # type: ignore[no-redef]
        def __init__(self, *_args, **_kwargs) -> None:
            raise MissingTorchDependencyError("Install torch>=1.13.0 to instantiate ReadClassificationHead")

else:

    class CtdnaBertPooler(nn.Module):  # type: ignore[no-redef]
        def __init__(self, config: CtdnaBertBackboneConfig) -> None:
            super().__init__()
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.activation = nn.Tanh()

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.activation(self.dense(hidden_states[:, 0]))


    class CtdnaBertPredictionHeadTransform(nn.Module):  # type: ignore[no-redef]
        def __init__(self, config: CtdnaBertBackboneConfig) -> None:
            super().__init__()
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.layer_norm(F.gelu(self.dense(hidden_states)))


    class CtdnaMlmHead(nn.Module):  # type: ignore[no-redef]
        def __init__(self, config: CtdnaBertBackboneConfig, embedding_weight: torch.nn.Parameter) -> None:
            super().__init__()
            self.transform = CtdnaBertPredictionHeadTransform(config)
            self.decoder = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            if config.tie_mlm_decoder_to_input_embeddings:
                self.decoder.weight = embedding_weight
            self.bias = nn.Parameter(torch.zeros(config.vocab_size))

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.decoder(self.transform(hidden_states)) + self.bias


    class ReadClassificationHead(nn.Module):  # type: ignore[no-redef]
        def __init__(self, config: CtdnaBertBackboneConfig, num_labels: int) -> None:
            super().__init__()
            dropout = config.classifier_dropout
            self.dropout = nn.Dropout(config.hidden_dropout_prob if dropout is None else dropout)
            self.classifier = nn.Linear(config.hidden_size, num_labels)

        def forward(self, pooled_output: torch.Tensor) -> torch.Tensor:
            return self.classifier(self.dropout(pooled_output))

