# ctDNA-BERT Model Card Draft

## Intended Use

ctDNA-BERT is organized as a read-level methylation-aware language model for bisulfite-sequencing cfDNA/RRBS/WGBS reads. The model assigns tumour-like probabilities to individual eligible reads before sample-level aggregation.

## Architecture

The refactored package includes an in-repository BERT-style encoder rather than relying only on an external wrapper. The native implementation lives in `src/ctdna_bert/models/native/` and contains:

- Token, position, token-type, methylation-state, fragment-bin and channel-type embeddings.
- Multi-head self-attention with optional relative-position bias for short read windows.
- Residual encoder blocks with GELU feed-forward layers and layer normalization.
- A masked methylation language-modelling head with optional tied decoder weights.
- A read-level classifier head for tumour/background and tissue-origin tasks.

The model code is intentionally split across component modules:

- `configuration.py`: topology, validation and parameter-count estimation.
- `components.py`: public component blueprint for documentation and inspection.
- `embeddings.py`: multimodal read embedding stack.
- `attention.py`: relative-position attention.
- `encoder.py`: Transformer layer and encoder stack.
- `heads.py`: pooling, MLM and read-classification heads.
- `losses.py`: MLM/read-label loss composition.
- `initialization.py`: BERT-style weight initialization.
- `modeling.py`: backbone and pretraining wrapper.
- `torch_utils.py`: optional PyTorch dependency boundary.
- `torch_native.py`: backward-compatible import facade.

The default publication-scale topology is a 12-layer encoder with 64-token read windows, methylated-CpG `MG` tokens, terminal-context token pairs and three training stages:

1. Masked language modelling.
2. Tissue-aware fine-tuning.
3. PDX/CDX tumour-background calibration.

## Inputs

- Methylation-aware read sequence.
- CpG methylation state.
- Fragment-size bin and assay/channel metadata when available.
- Optional terminal sequence context.
- Strand and genomic interval metadata for downstream aggregation.

## Outputs

- Read-level logits or probabilities.
- Sample-level tumour fraction estimates after aggregation.
- Stage I binary/cancer-origin features for downstream classifiers.
- Attention/annotation summaries for interpretation.

## Known Constraints

The local package intentionally excludes large checkpoints and read-level datasets. Model weights must be restored from the recorded server paths or a future public release artifact.

The source package is import-safe without PyTorch so lightweight metadata tests can run in minimal environments. Actual tensor execution requires `torch>=2.0`, declared in `pyproject.toml`, and is intended for the `ctdna_training` training environment.
