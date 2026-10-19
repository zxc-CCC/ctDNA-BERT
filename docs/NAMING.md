# Command names and aliases

The names below identify CLI commands, pipeline keys and Python APIs. Aliases call the same implementation and accept the same options.

| Purpose | Primary name | Alias |
| --- | --- | --- |
| Xenograft read-classifier fine-tuning | `ctdna-bert finetune-xenograft`, `pipelines/03_finetune_xenograft.py`, pipeline key `03_finetune_xenograft` | `pipelines/03_calibrate_pdx_cdx.py`, pipeline key `03_calibrate_pdx_cdx` |
| Training environment entrypoint | `finetune_xenograft` | `calibrate_pdx_cdx` |
| Python training-stage member | `ModelStage.XENOGRAFT` | `ModelStage.PDX_CDX` |
| Exact saved output class to score | CLI `--score-class`, Python `score_class` | CLI `--tumor-label`, Python `tumor_label` |

Xenograft fine-tuning optimizes a supervised read classifier. The sample-classification output `calibration_bins` contains predicted probabilities and observed class frequencies.

The registry resolves pipeline aliases to a canonical `key`. The planner also reports the caller's `requested_key`. Configurations may use either spelling; listing both as separate stages is rejected.

The `stage-i` command and `06_run_stage_i.py` perform five-fold stratified sample classification with fixed LR (`C=0.3`) by default. They accept explicit features and labels and keep related patient samples together.

The project display name is **ctDNA-BERT**, the pip/Conda distribution and installed command are `ctdna-bert`, and the Python import is `ctdna_bert`. Wheel filenames use the normalized `ctdna_bert` spelling. The `ctdna-bert-full` Conda package adds workflow dependencies. The testing environment is `ctDNA-BERT`; `ctdna_training` and `ctdna_analysis` are configuration identifiers whose `conda_env` field selects that environment.

The bundled tokenizer is BPE. `bert_base.json` is an architecture template. Registration preserves class names from the supplied model configuration. The `frozen` inference flag means parameter updates are disabled.
