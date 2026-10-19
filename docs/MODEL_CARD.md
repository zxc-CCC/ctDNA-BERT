# ctDNA-BERT model

## Configuration

The bundled `configs/models/bert_base.json` is an architecture template with vocabulary size 4098, 12 layers, hidden size 768, 12 attention heads, feed-forward size 3072, absolute positions, maximum length 64 and two token-type embeddings. The padding ID is 3. Hidden and attention dropout are 0.1. The template contains no trained checkpoint identity or output-class mapping.

Users select a local trained model directory, or a complete weight file with its saved model configuration, through the [model input interface](MODEL_INPUT.md). The saved configuration defines the architecture and binary class mapping. The scoring command uses `--score-class` to select an exact saved class name. Registration and inference preserve saved class names.

## Inputs

The supplied BPE tokenizer encodes the methylation-aware body and terminal strings as `[CLS] body [SEP] terminal [SEP]`. The body and terminal segments use type IDs 0 and 1, respectively. Padding positions are masked. Methylation is marked before direction conversion, retaining M-bearing tokens on both strands. The body is limited to 200 bases before tokenization, and terminal tokens are preserved within the 64-token budget.

The executable training and inference paths pass only `input_ids`, `attention_mask` and `token_type_ids` to standard BERT, plus labels for the selected training objective. Genomic coordinates and dataset identifiers remain metadata. They are not added as numerical model inputs.

## Training and scoring interfaces

`01_pretrain_mlm.py` trains `BertForMaskedLM` with masked-language loss, 15% masking and 80/10/10 corruption. `02_finetune_tissue.py` and `03_finetune_xenograft.py` train `BertForSequenceClassification` with the supplied binary class mapping. `03_calibrate_pdx_cdx.py` is an alias for xenograft fine-tuning.

Train/evaluation manifests enforce sample, patient and source-library separation. Each run saves optimizer settings, step schedule, seed, precision and checkpoint-selection policy.

Frozen inference uses `eval()`, disables gradients, rejects missing classifier weights, validates the tokenizer fingerprint and exports the chosen class probability. Checkpoint registration preserves existing weight bytes and class maps. Attention export uses eager attention to expose the actual attention tensors.

The `frozen` result flag records inference with parameter updates disabled.

The `models/native/` API is retained for compatibility and component tests. Numbered training/inference workflows use the standard Transformers implementation. Optional auxiliary native features are disabled by default and are not supplied by these workflows.

## Access and output values

Trained weights are under restricted access. Access instructions will be announced with the release. The architecture template and synthetic example are available in the repository.

A read-level score is the softmax probability of the selected class. Sample aggregation reports probability means, threshold-positive fractions and rank-based summaries. The mixture benchmark accepts explicit fraction estimates and compares them with realized fractions.
