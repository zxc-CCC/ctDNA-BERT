<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ctdna-bert-logo-dark.svg">
  <img src="docs/assets/ctdna-bert-logo-light.svg" alt="ctDNA-BERT — read-level cfDNA modelling with CpG methylation, nucleotide context and fragment-end features" width="720">
</picture>

<p>
  <img src="https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/PyTorch-1.13-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 1.13">
  <img src="https://img.shields.io/badge/Transformers-4.41-FFD21E?logo=huggingface&logoColor=black" alt="Transformers 4.41">
  <img src="https://img.shields.io/badge/license-MIT-2EA043" alt="MIT license">
  <img src="https://img.shields.io/badge/weights-restricted%20access-6E7781" alt="Model weights: restricted access">
</p>

<p>
  <a href="#features">Features</a> ·
  <a href="#running-from-source">Run from source</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#read-scoring">Read scoring</a> ·
  <a href="#training">Training</a> ·
  <a href="#workflows">Workflows</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="#citation">Citation</a>
</p>

</div>

ctDNA-BERT encodes a methylation-aware body sequence and a terminal sequence as paired inputs to a BERT model. The software supports read preparation, masked-language pretraining, supervised fine-tuning, read scoring and sample-level analysis.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ctdna-bert-workflow-dark.svg">
    <img src="docs/assets/ctdna-bert-workflow-light.svg" alt="Workflow: inputs (BAM, MHAPX or read table) → encode reads (build-dataset) → train BERT (pretrain, finetune) → score reads (register-checkpoint, score) → sample analysis (aggregate, stage-i)" width="100%">
  </picture>
</p>

The repository includes a trained 4,098-token BPE tokenizer, a BERT architecture template and synthetic examples. Supported inputs include Bismark XM-tagged BAMs, existing MHAPX files and prepared read tables. Outputs include encoded datasets, read-level probabilities, sample summaries and analysis manifests.

> [!NOTE]
> **Model access.** Trained model weights are under restricted access and are not bundled with the source code. Users select a compatible local checkpoint and matching tokenizer. See [model input options](docs/MODEL_INPUT.md) and [data and weight access](docs/DATA_AND_WEIGHTS.md).

<p align="center">
  <a href="docs/assets/ctdna-bert-overview-20261201.png">
    <img src="docs/assets/ctdna-bert-overview-20261201.png" alt="ctDNA-BERT overview showing cfDNA sources, methylation-aware read representation, and pretraining followed by tissue and xenograft fine-tuning." width="100%">
  </a>
  <br>
  <sub><b>ctDNA-BERT overview.</b> <b>a</b>, Sources of cfDNA. <b>b</b>, Integration of nucleotide context, CpG methylation and fragment-end information. <b>c</b>, Masked-language pretraining followed by tissue and xenograft fine-tuning. Click the figure to view it at full resolution.</sub>
</p>

## Features

### Data preparation

- **Prepare read-level datasets.** Read aligned Bismark BAMs with `XM` methylation tags, existing MHAPX files or prepared CSV/TSV tables. BAM input supports alignment-flag filtering, MAPQ and CpG thresholds, blacklist intervals, non-CpG methylation filtering and mate selection. MHAPX input reconstructs reference windows and expands supplied counts. Both paths write model-ready Arrow or HuggingFace datasets with sample/read metadata.
- **Encode methylation and terminal context together.** The 4,098-token BPE tokenizer represents a methylation-aware body and a paired terminal segment. For BAM and MHAPX inputs, nucleotide context comes from the supplied reference and methylation comes from the input calls. Segment IDs distinguish body and terminal tokens; truncation preserves the terminal segment within the configured token budget.
- **Prepare xenograft alignments.** Compare human/mouse BAM evidence by query name and mate, with optional bisulfite-aware scoring, and export separated indexed BAMs.

### Modelling

- **Pretrain and fine-tune BERT.** Run masked-language pretraining, binary tissue fine-tuning or binary xenograft fine-tuning. Supply training/evaluation datasets, a sample-partition manifest and explicit class labels. Configure learning rate, precision, batch size, step schedule and checkpoint selection; output checkpoints include configuration, tokenizer identity and run metadata.
- **Score reads with a selected model.** Register a local model directory or compatible weight file with its saved configuration and tokenizer. Scoring exports the probability of an exact saved class for each read, together with model/tokenizer fingerprints and the selected class index.
- **Inspect attention.** Attention analysis of a local checkpoint writes token-level, read-category and layer-summary CSV tables for methylation-bearing and sequence-only token categories.

### Sample-level analysis

- **Summarize reads within samples.** Compute eligible-read counts, mean probabilities, threshold-positive counts/fractions and top-k or top-fraction score summaries. The output table retains sample identifiers for downstream analyses.
- **Classify samples with grouped validation.** Supply a numeric feature table containing sample and patient IDs. The default is fixed class-balanced logistic regression (`C=0.3`) with five stratified patient folds. Imputation, ANOVA feature selection and scaling are fitted within training folds. Outputs include out-of-fold probabilities, metrics, fold assignments and preprocessing statistics.
- **Construct and evaluate BAM mixtures.** Subsample multiple BAM sources with explicit proportions, count budgets and seeds, then merge, sort and index the results. Manifests record realized source counts and fractions. Benchmark supplied fraction estimates against realized targets using R², MSE and MAE.

## Running from source

Download the repository from GitHub using **Code > Download ZIP**, or clone it, then open a terminal in the repository root. The checkout includes the command launcher, tokenizer, architecture template and example files.

Use Python 3.9 or later with the workflow dependencies listed in [requirements.txt](requirements.txt). The reference runtime is **Python 3.9, PyTorch 1.13.0 and Transformers 4.41.1**; [runtime requirements](docs/ENVIRONMENT.md) records the tested versions. BAM mixing also requires the external `samtools` executable.

```bash
python ctdna-bert --help
python ctdna-bert resources
```

The launcher reads code and resources directly from this checkout. See [running from source](docs/SOURCE_USAGE.md) for the directory layout, dependency groups and workflow commands.

## Terminal interface

From the repository root, run:

```bash
python ctdna-bert              # Logo, version, feature overview and workflow help
python ctdna-bert --help       # The same help page
python ctdna-bert --logo       # Logo and version only
python ctdna-bert --ascii      # Help with an ASCII logo
python ctdna-bert --no-logo    # Help without the logo
```

Launching the command prints the terminal logo:

<!-- terminal-logo:start -->
```text
 ████ █████ ████  █   █  ███        ████  █████ ████  █████
█       █   █   █ ██  █ █   █       █   █ █     █   █   █
█       █   █   █ █ █ █ █████ █████ ████  ████  ████    █
█       █   █   █ █  ██ █   █       █   █ █     █  █    █
 ████   █   ████  █   █ █   █       ████  █████ █   █   █
```
<!-- terminal-logo:end -->

Terminals with an encoding that cannot display block characters receive an ASCII fallback. `--version` remains a single-line version query, and workflow commands retain their JSON/result output format. See [terminal options](docs/CLI.md).

## Quick start

Check the source interface and run the offline example:

```bash
python ctdna-bert --version
python ctdna-bert --help
python ctdna-bert demo --output-dir outputs/synthetic_smoke
```

The example generates synthetic reads and runs two CPU updates per training stage with a randomly initialized tiny BERT. It then scores held-out reads and writes sample summaries and attention exports. No external models or datasets are downloaded. See [example outputs](examples/README.md).

Export the bundled tokenizer and architecture template when needed:

```bash
python ctdna-bert resources --output-dir local_resources
```

The export contains `tokenizer/` and `models/bert_base.json`. It contains no trained model weights.

## Read scoring

Use the same tokenizer for dataset construction and the supplied checkpoint. The examples below use explicit local paths; choose the input format appropriate for your data.

### Step 1 · Prepare reads

For a Bismark XM-tagged BAM and its matching indexed reference FASTA:

```bash
python ctdna-bert build-dataset \
  --bam sample_A.bam --reference-fasta reference.fa \
  --sample-id sample_A --tokenizer /path/to/matching_tokenizer \
  --output-dir outputs/read_datasets/sample_A
```

The [BAM input guide](docs/BAM_INPUT.md) describes input requirements, alignment filters, CpG extraction, paired-read handling and the path from BAM to sample summaries.

<details>
<summary><b>MHAPX input</b></summary>

<br>

Select the coordinate convention of the first and last CpG cytosines:

```bash
python ctdna-bert build-dataset \
  --mhapx sample_A.mhapx.gz --reference-fasta reference.fa \
  --mhapx-coordinates one-based-inclusive \
  --sample-id sample_A --tokenizer /path/to/matching_tokenizer \
  --output-dir outputs/read_datasets/sample_A
```

The MHAPX reader reconstructs inclusive bounds `start - column 7` and `end + column 8`, attaches CpG methylation and expands record counts into encoded observations. Columns 9–11 are retained as metadata. See [MHAPX input format](docs/MHAPX_INPUT.md) for accepted columns, alternative windows and coordinate handling.

</details>

<details>
<summary><b>Prepared CSV/TSV read tables</b></summary>

<br>

Prepared CSV/TSV tables are accepted through `build-dataset --records-csv`. They can contain `sequence`/`methylation` or `modified_seq`, with `end_f` for the paired terminal string. Input schemas, filtering options and output formats are described in [workflow interfaces](docs/CODE_ORGANIZATION.md) and [execution details](docs/REPRODUCIBILITY.md).

</details>

### Step 2 · Register a checkpoint

Select a model directory and its matching tokenizer:

```bash
python ctdna-bert register-checkpoint \
  --checkpoint /path/to/model_directory \
  --tokenizer /path/to/matching_tokenizer \
  --output-dir outputs/registered_model
```

Registration validates compatibility and writes a new directory with the original weight bytes, saved class mapping and input fingerprints. A complete weight file with a separate configuration is also supported. See [checkpoint formats and registration](docs/MODEL_INPUT.md).

> [!TIP]
> Use safetensors weights with the reference PyTorch 1.13.0 runtime; `.bin` inputs require torch >=2.6.

### Step 3 · Score reads and summarize samples

Select an exact class name from the checkpoint's saved configuration:

```bash
python ctdna-bert score \
  --dataset outputs/read_datasets/sample_A/train.arrow \
  --checkpoint outputs/registered_model \
  --score-class CLASS_NAME \
  --output-csv outputs/sample_A_scores.csv

python ctdna-bert aggregate \
  --predictions outputs/sample_A_scores.csv --top-fraction 0.05 \
  --output-dir outputs/sample_summaries
```

Scoring writes read-level probabilities and a manifest recording the selected class, checkpoint and tokenizer. Aggregation writes per-sample means, threshold-positive fractions and rank-based summaries. Existing outputs are protected.

## Training

The training interfaces provide masked-language pretraining and two supervised fine-tuning stages:

| Command | Task |
| --- | --- |
| `python ctdna-bert pretrain` | Masked-language pretraining |
| `python ctdna-bert finetune-tissue` | Binary tissue fine-tuning |
| `python ctdna-bert finetune-xenograft` | Binary xenograft fine-tuning |

For example, initialize pretraining from the bundled architecture template:

```bash
python ctdna-bert pretrain \
  --train-dataset train.arrow --eval-dataset validation.arrow \
  --sample-manifest samples.csv --tokenizer resources/tokenizer \
  --model-config configs/models/bert_base.json \
  --output-dir outputs/pretraining --device cuda --precision fp32
```

Fine-tuning uses the same dataset and partition arguments, plus a local `--init-checkpoint` and a binary `--label-map`.

> [!IMPORTANT]
> The sample manifest requires `sample_id,patient_id,source_library_id,split`. Patient, sample and source-library identities must stay within one partition, including background libraries and derived mixtures.

Optimizer settings, precision, step schedules and checkpoint selection are configurable. `--checkpoint-selection lowest-eval-loss` uses an independent evaluation set; `last` selects the final weights. See [training interfaces](docs/CODE_ORGANIZATION.md#training-and-inference) and [partition and checkpoint rules](docs/REPRODUCIBILITY.md).

## Workflows

Run `python ctdna-bert COMMAND --help` for arguments. Workflow commands also support `--dry-run` to inspect their configuration.

| Stage | Command | Input | Main outputs |
| --- | --- | --- | --- |
| Prepare | `build-dataset` | [BAM](docs/BAM_INPUT.md) + FASTA, [MHAPX](docs/MHAPX_INPUT.md) + FASTA, or read table | Encoded Arrow/HF dataset and count/schema manifest |
| | `separate-species` | Human/mouse BAMs of the same reads; optional indexed references | Human/mouse BAMs, indexes, optional decisions table and retained-count manifest |
| | `filter-blacklist` | BAM and BED blacklist | Filtered BAM and retained-alignment counts |
| | `mix-bams` | Named BAM sources, proportions, count budget and seeds | Sorted/indexed replicate BAMs and realized mixture manifests |
| Model | `register-checkpoint` | Local weights/configuration and matching tokenizer | Separate registered model directory and file fingerprints |
| | `score` | Encoded reads, registered checkpoint and saved class name | Per-read probability CSV and inference manifest |
| | `attention` | Encoded reads and a local checkpoint | `token_attention.csv`, `read_attention.csv`, `layer_summary.csv` and manifest |
| Analyse | `aggregate` | Read probability CSV and threshold/ranking options | `sample_summary.csv` and manifest |
| | `stage-i` | Numeric sample features, patient IDs and labels | `oof_predictions.csv`, `metrics.json`, `folds.json` and manifest |
| | `benchmark` | Estimated fractions and realized mixture targets | `mixture_comparison.csv`, R²/MSE/MAE metrics and manifest |

[Workflow interfaces](docs/CODE_ORGANIZATION.md) describe the input schemas and parameters. [Species separation](docs/SPECIES_SEPARATION.md), [BAM mixing](docs/BAM_MIXING.md) and [checkpoint registration](docs/MODEL_INPUT.md) provide detailed examples.

Sample classification defaults to class-balanced logistic regression with fixed `C=0.3` and five shuffled stratified folds (`seed=42`). Distinct patients are stratified by label, and all samples from a patient stay in the same fold. Imputation, feature selection and scaling are fitted within training folds.

For xenograft BAM preparation, `separate-species --bisulfite` supports comparison using both indexed reference FASTAs. BAM mixtures use an expected mapped-alignment budget and record realized counts; the default budget is 30 million alignment records. Full options and count units are documented in the linked workflow pages.

## Documentation

| Area | Topic | Guide |
| --- | --- | --- |
| Setup | Running from the GitHub checkout | [SOURCE_USAGE.md](docs/SOURCE_USAGE.md) |
| | Terminal logo, help and script output | [CLI.md](docs/CLI.md) |
| | Runtime and dependency versions | [ENVIRONMENT.md](docs/ENVIRONMENT.md) |
| Inputs | BAM input requirements and processing | [BAM_INPUT.md](docs/BAM_INPUT.md) |
| | MHAPX columns, coordinates and synthetic examples | [MHAPX_INPUT.md](docs/MHAPX_INPUT.md) |
| | BAM, MHAPX, training and analysis interfaces | [CODE_ORGANIZATION.md](docs/CODE_ORGANIZATION.md) |
| Models | Model dimensions and paired input encoding | [MODEL_CARD.md](docs/MODEL_CARD.md) |
| | Checkpoint selection and registration | [MODEL_INPUT.md](docs/MODEL_INPUT.md) |
| | Restricted weights and required local inputs | [DATA_AND_WEIGHTS.md](docs/DATA_AND_WEIGHTS.md) |
| Reference | Data partitions, manifests and validation | [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) |
| | Command names and accepted aliases | [NAMING.md](docs/NAMING.md) |

<details>
<summary><b>Repository layout</b></summary>

<br>

| Path | Contents |
| --- | --- |
| `ctdna-bert` | Source launcher for all workflows |
| `src/ctdna_bert/` | Python implementation |
| `pipelines/` | Numbered scripts exposing the same workflows from a source checkout |
| `configs/` | Configuration templates |
| `resources/` | Bundled tokenizer and resources |
| `examples/` | Synthetic inputs |
| `slurm/` | Configurable Slurm examples |

</details>

## Development checks

Use a Python environment with the dependencies and test tools listed in [requirements-testing.txt](requirements-testing.txt).

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python -m ruff check .
```

The test suite covers read preparation, BAM operations, MHAPX formats, paired tokenization, checkpoint registration, training, scoring and sample analysis. See [execution and validation](docs/REPRODUCIBILITY.md) for details.

## License

Project code is licensed under the [MIT License](LICENSE). Dependencies retain their own licenses. Trained model weights are not bundled and remain under restricted access.

## Citation

Please cite the software version used in your analysis. [CITATION.cff](CITATION.cff) contains machine-readable citation metadata for ctDNA-BERT.
