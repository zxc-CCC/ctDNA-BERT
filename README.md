# ctDNA-BERT

<!-- terminal-logo:start -->
```text
 ████ █████ ████  █   █  ███        ████  █████ ████  █████
█       █   █   █ ██  █ █   █       █   █ █     █   █   █
█       █   █   █ █ █ █ █████ █████ ████  ████  ████    █
█       █   █   █ █  ██ █   █       █   █ █     █  █    █
 ████   █   ████  █   █ █   █       ████  █████ █   █   █
```
<!-- terminal-logo:end -->

**Read-level cfDNA modelling with CpG methylation, nucleotide context and fragment-end features.**

ctDNA-BERT encodes a methylation-aware body sequence and a terminal sequence as paired inputs to a BERT model. The package supports read preparation, masked-language pretraining, supervised fine-tuning, read scoring and sample-level analysis.

[![ctDNA-BERT overview showing cfDNA sources, methylation-aware read representation, and pretraining followed by tissue and xenograft fine-tuning.](docs/assets/ctdna-bert-overview.png)](docs/assets/ctdna-bert-overview.png)

*ctDNA-BERT overview. **a**, Sources of cfDNA. **b**, Integration of nucleotide context, CpG methylation and fragment-end information. **c**, Masked-language pretraining followed by tissue and xenograft fine-tuning. Click the figure to view it at full resolution.*

[Features](#features) · [Installation](#installation) · [Terminal interface](#terminal-interface) · [Quick start](#quick-start) · [Read scoring](#read-scoring) · [Training](#training) · [Workflows](#workflows) · [Documentation](#documentation) · [Citation](#citation)

The repository includes a trained 4,098-token BPE tokenizer, a BERT architecture template and synthetic examples. Supported inputs include Bismark XM-tagged BAMs, existing MHAPX files and prepared read tables. Outputs include encoded datasets, read-level probabilities, sample summaries and analysis manifests.

**Model access.** Trained model weights are under restricted access and are not bundled with the source code. Users select a compatible local checkpoint and matching tokenizer. See [model input options](docs/MODEL_INPUT.md) and [data and weight access](docs/DATA_AND_WEIGHTS.md).

## Features

- **Prepare read-level datasets.** Read aligned Bismark BAMs with `XM` methylation tags, existing MHAPX files or prepared CSV/TSV tables. BAM input supports alignment-flag filtering, MAPQ and CpG thresholds, blacklist intervals, non-CpG methylation filtering and mate selection. MHAPX input reconstructs reference windows and expands supplied counts. Both paths write model-ready Arrow or HuggingFace datasets with sample/read metadata.
- **Encode methylation and terminal context together.** The 4,098-token BPE tokenizer represents a methylation-aware body and a paired terminal segment. For BAM and MHAPX inputs, nucleotide context comes from the supplied reference and methylation comes from the input calls. Segment IDs distinguish body and terminal tokens; truncation preserves the terminal segment within the configured token budget.
- **Pretrain and fine-tune BERT.** Run masked-language pretraining, binary tissue fine-tuning or binary xenograft fine-tuning. Supply training/evaluation datasets, a sample-partition manifest and explicit class labels. Configure learning rate, precision, batch size, step schedule and checkpoint selection; output checkpoints include configuration, tokenizer identity and run metadata.
- **Score reads with a selected model.** Register a local model directory or compatible weight file with its saved configuration and tokenizer. Scoring exports the probability of an exact saved class for each read, together with model/tokenizer fingerprints and the selected class index.
- **Summarize reads within samples.** Compute eligible-read counts, mean probabilities, threshold-positive counts/fractions and top-k or top-fraction score summaries. The output table retains sample identifiers for downstream analyses.
- **Classify samples with grouped validation.** Supply a numeric feature table containing sample and patient IDs. The default is fixed class-balanced logistic regression (`C=0.3`) with five stratified patient folds. Imputation, ANOVA feature selection and scaling are fitted within training folds. Outputs include out-of-fold probabilities, metrics, fold assignments and preprocessing statistics.
- **Construct and evaluate BAM mixtures.** Subsample multiple BAM sources with explicit proportions, count budgets and seeds, then merge, sort and index the results. Manifests record realized source counts and fractions. Benchmark supplied fraction estimates against realized targets using R², MSE and MAE.
- **Prepare xenograft alignments and inspect attention.** Compare human/mouse BAM evidence by query name and mate, with optional bisulfite-aware scoring, and export separated indexed BAMs. Attention analysis of a local checkpoint writes token-level, read-category and layer-summary CSV tables for methylation-bearing and sequence-only token categories.

## Installation

The reference runtime uses **Python 3.9, PyTorch 1.13.0 and Transformers 4.41.1**. The package supports Python 3.9 or later; see [runtime requirements](docs/ENVIRONMENT.md) for dependency versions and platform details.

From the repository root, install the package and Python workflow dependencies:

```bash
python -m pip install -e '.[all]'
```

Alternatively, create the recorded Conda environment:

```bash
conda env create -f environment.yml
conda activate ctDNA-BERT
```

BAM mixing requires the external `samtools` executable. The Conda environment includes samtools 1.24; install it separately when using pip. Source installation works without `dist/`. Instructions for lightweight installation, wheels and a local Conda channel are in [Installation and packaging](docs/INSTALLATION.md).

The same installed `ctdna-bert` command is used after pip, Conda or mamba installation. [Conda and mamba instructions](docs/INSTALLATION.md#conda-and-mamba) cover installation from the local package channel.

## Terminal interface

After activating the installed environment, run:

```bash
ctdna-bert              # Logo, version, feature overview and workflow help
ctdna-bert --help       # The same help page
ctdna-bert --logo       # Logo and version only
ctdna-bert --ascii      # Help with an ASCII logo
ctdna-bert --no-logo    # Help without the logo
```

The logo is part of the installed command and is displayed when the command is launched. Terminals with an encoding that cannot display block characters receive an ASCII fallback. `--version` remains a single-line version query, and workflow commands retain their JSON/result output format. See [terminal options](docs/CLI.md).

## Quick start

Check the installed interface and run the offline example:

```bash
ctdna-bert --version
ctdna-bert --help
ctdna-bert demo --output-dir outputs/synthetic_smoke
```

The example generates synthetic reads and runs two CPU updates per training stage with a randomly initialized tiny BERT. It then scores held-out reads and writes sample summaries and attention exports. No external models or datasets are downloaded. See [example outputs](examples/README.md).

Export the bundled tokenizer and architecture template when needed:

```bash
ctdna-bert resources --output-dir local_resources
```

The export contains `tokenizer/` and `models/bert_base.json`. It contains no trained model weights. `python -m ctdna_bert` provides the same command-line interface.

## Read scoring

Use the same tokenizer for dataset construction and the supplied checkpoint. The examples below use explicit local paths; choose the input format appropriate for your data.

### 1. Prepare reads

For a Bismark XM-tagged BAM and its matching indexed reference FASTA:

```bash
ctdna-bert build-dataset \
  --bam sample_A.bam --reference-fasta reference.fa \
  --sample-id sample_A --tokenizer /path/to/matching_tokenizer \
  --output-dir outputs/read_datasets/sample_A
```

The [BAM input guide](docs/BAM_INPUT.md) describes input requirements, alignment filters, CpG extraction, paired-read handling and the path from BAM to sample summaries.

For MHAPX input, select the coordinate convention of the first and last CpG cytosines:

```bash
ctdna-bert build-dataset \
  --mhapx sample_A.mhapx.gz --reference-fasta reference.fa \
  --mhapx-coordinates one-based-inclusive \
  --sample-id sample_A --tokenizer /path/to/matching_tokenizer \
  --output-dir outputs/read_datasets/sample_A
```

The MHAPX reader reconstructs inclusive bounds `start - column 7` and `end + column 8`, attaches CpG methylation and expands record counts into encoded observations. Columns 9–11 are retained as metadata. See [MHAPX input format](docs/MHAPX_INPUT.md) for accepted columns, alternative windows and coordinate handling.

Prepared CSV/TSV tables are accepted through `build-dataset --records-csv`. They can contain `sequence`/`methylation` or `modified_seq`, with `end_f` for the paired terminal string. Input schemas, filtering options and output formats are described in [workflow interfaces](docs/CODE_ORGANIZATION.md) and [execution details](docs/REPRODUCIBILITY.md).

### 2. Register a checkpoint

Select a model directory and its matching tokenizer:

```bash
ctdna-bert register-checkpoint \
  --checkpoint /path/to/model_directory \
  --tokenizer /path/to/matching_tokenizer \
  --output-dir outputs/registered_model
```

Registration validates compatibility and writes a new directory with the original weight bytes, saved class mapping and input fingerprints. A complete weight file with a separate configuration is also supported. Use safetensors weights with the reference PyTorch 1.13.0 runtime; `.bin` inputs require torch >=2.6. See [checkpoint formats and registration](docs/MODEL_INPUT.md).

### 3. Score reads and summarize samples

Select an exact class name from the checkpoint's saved configuration:

```bash
ctdna-bert score \
  --dataset outputs/read_datasets/sample_A/train.arrow \
  --checkpoint outputs/registered_model \
  --score-class CLASS_NAME \
  --output-csv outputs/sample_A_scores.csv

ctdna-bert aggregate \
  --predictions outputs/sample_A_scores.csv --top-fraction 0.05 \
  --output-dir outputs/sample_summaries
```

Scoring writes read-level probabilities and a manifest recording the selected class, checkpoint and tokenizer. Aggregation writes per-sample means, threshold-positive fractions and rank-based summaries. Existing outputs are protected.

## Training

The training interfaces provide masked-language pretraining and two supervised fine-tuning stages:

| Command | Task |
| --- | --- |
| `ctdna-bert pretrain` | Masked-language pretraining |
| `ctdna-bert finetune-tissue` | Binary tissue fine-tuning |
| `ctdna-bert finetune-xenograft` | Binary xenograft fine-tuning |

For example, initialize pretraining from the bundled architecture template:

```bash
ctdna-bert pretrain \
  --train-dataset train.arrow --eval-dataset validation.arrow \
  --sample-manifest samples.csv --tokenizer resources/tokenizer \
  --model-config configs/models/bert_base.json \
  --output-dir outputs/pretraining --device cuda --precision fp32
```

Fine-tuning uses the same dataset and partition arguments, plus a local `--init-checkpoint` and a binary `--label-map`. The sample manifest requires `sample_id,patient_id,source_library_id,split`. Patient, sample and source-library identities must stay within one partition, including background libraries and derived mixtures.

Optimizer settings, precision, step schedules and checkpoint selection are configurable. `--checkpoint-selection lowest-eval-loss` uses an independent evaluation set; `last` selects the final weights. See [training interfaces](docs/CODE_ORGANIZATION.md#training-and-inference) and [partition and checkpoint rules](docs/REPRODUCIBILITY.md).

## Workflows

Run `ctdna-bert COMMAND --help` for arguments. Workflow commands also support `--dry-run` to inspect their configuration.

| Command | Input | Main outputs |
| --- | --- | --- |
| `build-dataset` | [BAM](docs/BAM_INPUT.md) + FASTA, [MHAPX](docs/MHAPX_INPUT.md) + FASTA, or read table | Encoded Arrow/HF dataset and count/schema manifest |
| `separate-species` | Human/mouse BAMs of the same reads; optional indexed references | Human/mouse BAMs, indexes, optional decisions table and retained-count manifest |
| `filter-blacklist` | BAM and BED blacklist | Filtered BAM and retained-alignment counts |
| `mix-bams` | Named BAM sources, proportions, count budget and seeds | Sorted/indexed replicate BAMs and realized mixture manifests |
| `register-checkpoint` | Local weights/configuration and matching tokenizer | Separate registered model directory and file fingerprints |
| `score` | Encoded reads, registered checkpoint and saved class name | Per-read probability CSV and inference manifest |
| `aggregate` | Read probability CSV and threshold/ranking options | `sample_summary.csv` and manifest |
| `stage-i` | Numeric sample features, patient IDs and labels | `oof_predictions.csv`, `metrics.json`, `folds.json` and manifest |
| `benchmark` | Estimated fractions and realized mixture targets | `mixture_comparison.csv`, R²/MSE/MAE metrics and manifest |
| `attention` | Encoded reads and a local checkpoint | `token_attention.csv`, `read_attention.csv`, `layer_summary.csv` and manifest |

[Workflow interfaces](docs/CODE_ORGANIZATION.md) describe the input schemas and parameters. [Species separation](docs/SPECIES_SEPARATION.md), [BAM mixing](docs/BAM_MIXING.md) and [checkpoint registration](docs/MODEL_INPUT.md) provide detailed examples.

Sample classification defaults to class-balanced logistic regression with fixed `C=0.3` and five shuffled stratified folds (`seed=42`). Distinct patients are stratified by label, and all samples from a patient stay in the same fold. Imputation, feature selection and scaling are fitted within training folds.

For xenograft BAM preparation, `separate-species --bisulfite` supports comparison using both indexed reference FASTAs. BAM mixtures use an expected mapped-alignment budget and record realized counts; the default budget is 30 million alignment records. Full options and count units are documented in the linked workflow pages.

## Documentation

| Topic | Guide |
| --- | --- |
| Installation and package building | [INSTALLATION.md](docs/INSTALLATION.md) |
| Terminal logo, help and script output | [CLI.md](docs/CLI.md) |
| Runtime and dependency versions | [ENVIRONMENT.md](docs/ENVIRONMENT.md) |
| BAM input requirements and processing | [BAM_INPUT.md](docs/BAM_INPUT.md) |
| BAM, MHAPX, training and analysis interfaces | [CODE_ORGANIZATION.md](docs/CODE_ORGANIZATION.md) |
| MHAPX columns, coordinates and synthetic examples | [MHAPX_INPUT.md](docs/MHAPX_INPUT.md) |
| Model dimensions and paired input encoding | [MODEL_CARD.md](docs/MODEL_CARD.md) |
| Checkpoint selection and registration | [MODEL_INPUT.md](docs/MODEL_INPUT.md) |
| Restricted weights and required local inputs | [DATA_AND_WEIGHTS.md](docs/DATA_AND_WEIGHTS.md) |
| Data partitions, manifests and validation | [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) |
| Command names and accepted aliases | [NAMING.md](docs/NAMING.md) |

The `src/ctdna_bert/` directory contains the package. Numbered scripts in `pipelines/` expose the same workflows from a source checkout. `configs/`, `resources/` and `examples/` contain configuration templates, bundled resources and synthetic inputs. Configurable Slurm examples are available under `slurm/`.

## Development checks

```bash
python -m pip install -e '.[all,dev]'
python -m unittest discover -s tests -v
ruff check .
```

The test suite covers read preparation, BAM operations, MHAPX formats, paired tokenization, checkpoint registration, training, scoring and sample analysis. See [execution and validation](docs/REPRODUCIBILITY.md) for details.

## License

Project code is licensed under the [MIT License](LICENSE). Dependencies retain their own licenses. Trained model weights are not bundled and remain under restricted access.

## Citation

Please cite the software version used in your analysis. [CITATION.cff](CITATION.cff) contains machine-readable citation metadata for ctDNA-BERT.
