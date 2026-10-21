# Select a local model

The model path is an explicit user input. There is no default checkpoint, required directory name or fixed training-step identifier. Model weights are restricted and are not included; access instructions will be announced with the release.

## Model directory

Select a local Transformers `save_pretrained` directory containing `config.json` and a complete BERT classification weight set:

```bash
python ctdna-bert register-checkpoint \
  --checkpoint /path/to/my_model \
  --tokenizer /path/to/my_tokenizer \
  --output-dir outputs/my_registered_model
```

Use the complete directory for sharded checkpoints, including its shard index and every referenced weight shard. A model directory uses its own `config.json`.

## Single weight file

A complete unsharded `.safetensors` file can have any basename. PyTorch `.bin` state dictionaries are accepted only when torch >=2.6 is installed:

```bash
python ctdna-bert register-checkpoint \
  --checkpoint /path/to/my_weights.safetensors \
  --config /path/to/my_saved_config.json \
  --tokenizer /path/to/my_tokenizer \
  --output-dir outputs/my_registered_model
```

If `--config` is omitted, registration looks for `config.json` beside the selected file. The configuration must belong to those trained weights, identify standard `BertForSequenceClassification`, and retain consistent binary `label2id` and `id2label` mappings. The architecture template included in this repository is not a replacement for that saved configuration. The pinned torch 1.13.0 environment rejects single bin files and bin-only directories before creating registration output. Safetensors is the supported format in that environment. A directory with both formats uses the standard safetensors checkpoint.

Registration copies the chosen file to the standard Transformers filename without changing its bytes, adds the tokenizer identity to the copied configuration, and records the original file/configuration hashes and filename mapping in `registration_manifest.json`. The source remains unchanged. If `--tokenizer` is omitted, the bundled tokenizer is selected and checked against the model vocabulary, padding ID and any saved tokenizer fingerprint. Use the tokenizer that produced the model's training inputs.

If the saved configuration contains `_name_or_path`, the registered copy stores `ctdna_bert_initialization_reference` instead. It contains a reference hash and any explicit `checkpoint-N` step, with `training_stage: null`. The registration manifest contains the same record. Re-registration preserves it, and input configuration files remain unchanged.

An optional `--reference-config PATH` performs an exact structure/class-map comparison against a configuration selected by the user. It has no default. `--dry-run` prints the requested paths without loading or validating files.

## Read scoring and attention

Use the registered directory for inference:

```bash
python ctdna-bert score \
  --checkpoint outputs/my_registered_model \
  --dataset /path/to/reads.arrow \
  --score-class CLASS_NAME \
  --output-csv outputs/read_scores.csv
```

Replace `CLASS_NAME` with an exact saved class name. Registration reports the saved `label2id` mapping. Labels are not renamed and no class is assumed positive automatically. The tokenizer defaults to the registered model directory. `python ctdna-bert attention` accepts that same directory through `--checkpoint`. A directory already containing a matching tokenizer fingerprint may be supplied directly to either workflow.

Both Python and CLI interfaces accept an explicit model path. For single-file registration in Python:

```python
from ctdna_bert.inference.registration import register_checkpoint

register_checkpoint(
    "/path/to/my_weights.safetensors",
    "outputs/my_registered_model",
    config="/path/to/my_saved_config.json",
    tokenizer="/path/to/my_tokenizer",
)
```

## Bundled configuration

`configs/models/bert_base.json` only defines an architecture for MLM initialization. It does not identify a trained model, prescribe output classes or select weights. `python ctdna-bert resources` reports `checkpoint: null` and `model_config_role: architecture_template`; resource export includes the template and tokenizer, without weights.
