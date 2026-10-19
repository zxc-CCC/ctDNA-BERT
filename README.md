# ctDNA-BERT

Code for paired methylation and fragment-end encoding, BERT training, read scoring and sample-level analysis.

The package includes a trained 4098-token BPE tokenizer and a BERT architecture template. Users supply a local checkpoint path. Trained **model weights are under restricted access**. Access instructions will be announced with the release. Weights and participant-level datasets are not bundled in this repository.

## Installation

The reference runtime uses Python 3.9, PyTorch 1.13.0 and Transformers 4.41.1. Python package interfaces support Python 3.9 or later. See the [recorded runtime and platform differences](docs/ENVIRONMENT.md).

From the repository root, install the source package and Python workflow dependencies:

```bash
python -m pip install -e '.[all]'
```

Or create the recorded Conda environment from the source checkout:

```bash
conda env create -f environment.yml
conda activate ctDNA-BERT
```

Both installations provide `ctdna-bert`. The pip `all` extra installs Python workflow dependencies; install samtools separately for BAM mixing. The Conda environment includes samtools 1.24. `requirements-testing.txt` records the tested Python dependency versions; operating-system-specific builds may differ. Add the `dev` extra to run tests and build packages.

Wheel files and the local Conda channel are generated build outputs under `dist/` and are not included in source control. Source installation does not require them. See [installation and package building](docs/INSTALLATION.md) for optional wheel and Conda builds.

## Installed command

```bash
ctdna-bert --version
ctdna-bert --help
ctdna-bert score --help
ctdna-bert resources --output-dir local_resources
```

The `resources` command exports the bundled tokenizer and model configuration, without trained weights. Training, scoring and analysis are available as subcommands, so installed-package use does not require the numbered scripts. `python -m ctdna_bert` provides the same interface. The numbered source-checkout scripts remain available.

## Small offline example

```bash
ctdna-bert demo --output-dir outputs/synthetic_smoke
```

This creates synthetic read tables, builds Arrow datasets, runs two CPU updates per training stage with a randomly initialized tiny BERT, scores held-out reads and exports sample summaries and attention. It downloads no model or data. The source shortcut `python examples/run_smoke.py` runs the same example. See [expected outputs](examples/README.md).

## Select a model and score reads

Select a local model directory of any name and its matching tokenizer. Registration creates a **new** directory, preserves the original weights and class mapping, validates compatibility, and records the inputs used. No checkpoint name or training stage is assumed.

```bash
ctdna-bert register-checkpoint \
  --checkpoint /path/to/your_model_directory \
  --tokenizer /path/to/matching_tokenizer \
  --output-dir outputs/registered_model
```

Alternatively, select a single complete weight file and its saved configuration:

```bash
ctdna-bert register-checkpoint \
  --checkpoint /path/to/your_weights.safetensors \
  --config /path/to/your_saved_config.json \
  --tokenizer /path/to/matching_tokenizer \
  --output-dir outputs/registered_model
```

Single-file inputs support `.safetensors`; PyTorch `.bin` state dictionaries require torch >=2.6. The pinned torch 1.13.0 environment uses safetensors and rejects bin-only inputs during registration. If `--config` is omitted, an adjacent `config.json` is required. For sharded weights, select the complete directory. Choose one registration command above, then select an exact class name from the supplied configuration with `--score-class`:

```bash
ctdna-bert score \
  --dataset outputs/read_datasets/sample_A/train.arrow \
  --checkpoint outputs/registered_model \
  --score-class CLASS_NAME --output-csv outputs/sample_A_scores.csv
```

The inference manifest records model/tokenizer hashes, `score_class`, the selected class index and inference mode. `--tumor-label` is an alias for `--score-class`. The bundled `configs/models/bert_base.json` defines model dimensions for initialization. See [model input options](docs/MODEL_INPUT.md), [data and weight access](docs/DATA_AND_WEIGHTS.md) and [model configuration](docs/MODEL_CARD.md).

Registration records an initialization-reference hash and any saved checkpoint step. Weight bytes and class mappings are preserved.

## Read preparation

For Bismark XM-tagged BAMs, supply the matching reference FASTA. Blacklist and assay-quality thresholds are explicit inputs.

For xenograft libraries, align the same reads separately to the human and mouse references, then use the built-in species-separation command. It compares primary alignment evidence by query name and mate, preserves the selected BAM records and methylation tags, and writes indexed human/mouse BAMs with a run manifest. The implementation uses pysam and runs locally.

```bash
ctdna-bert separate-species \
  --human-bam sample_human.bam --mouse-bam sample_mouse.bam \
  --human-reference human.fa --mouse-reference mouse.fa --bisulfite \
  --output-dir outputs/sample_A_species --write-decisions
```

The resulting `outputs/sample_A_species/human.bam` can be supplied to the read-dataset builder below. Reference-based NM recalculation and bisulfite-aware comparison are optional and require both indexed FASTAs. [Species-separation rules](docs/SPECIES_SEPARATION.md) define the scores, cutoff, count units and outputs. Already separated human-origin BAMs can also be used directly.

```bash
python pipelines/00_build_read_dataset.py \
  --bam sample.bam --reference-fasta hg19.fa \
  --sample-id sample_A --group class_A --label-map labels.json \
  --blacklist-bed hg19-blacklist.v2.bed.gz --min-mapq 20 \
  --tokenizer resources/tokenizer --output-dir outputs/read_datasets/sample_A
```

Prepared CSV/TSV or gzip-compressed tables can instead contain `sequence`/`methylation` or `modified_seq`, plus `end_f` for the paired terminal string. A binary label map such as the illustrative `{"class_A": 0, "class_B": 1}` must agree with the task and checkpoint. These illustrative names do not relabel an existing checkpoint. Unknown labels remain `-1` and are rejected by supervised training.

MHAPX input is also supported through `ctdna-bert build-mhapx --mhapx sample.mhapx.gz --reference-fasta reference.fa --mhapx-coordinates one-based-inclusive --sample-id sample_A --output-dir outputs/sample_A_mhapx`. This reconstructs the reference interval with inclusive bounds `start - column 7` and `end + column 8`, attaches CpG methylation and expands counts as observations. mHapX v1/v2 annotation columns are kept as row metadata and do not enter the model input. Alternative CpG-span and explicit fragment-boundary modes are available. See the [MHAPX workflow and synthetic example](docs/MHAPX_INPUT.md).

The encoder marks methylation before strand-dependent reversal, then builds `[CLS] body [SEP] terminal [SEP]`. BPE token IDs are fixed by the supplied files. Body strings are capped at 200 bases and the token budget defaults to 64; terminal tokens are retained while the body is truncated. Token-type IDs distinguish the segments. Coordinates are metadata and are not passed as BERT input channels.

Arrow output streams in batches of 1024 rows. The optional `--writer hf-dataset` compatibility mode uses HuggingFace `save_to_disk` and currently materializes rows. Relative paths resolve under `--workdir`. Existing outputs are protected. See [reproducibility](docs/REPRODUCIBILITY.md).

## Genome blacklist filtering

An executable blacklist filter is available:

```bash
python pipelines/00_filter_genome_blacklist.py \
  --bam sample.bam --blacklist-bed hg19-blacklist.v2.bed.gz \
  --output-bam outputs/sample_filtered.bam
```

## Training

All three numbered training commands execute standard HuggingFace BERT models. MLM uses only the masked-language loss. The two supervised stages use cross entropy with a two-class classifier. No DMR selection, assay identity or fragment-length embedding is supplied to these training interfaces.

```bash
python pipelines/01_pretrain_mlm.py \
  --train-dataset train.arrow --eval-dataset validation.arrow \
  --sample-manifest samples.csv --tokenizer resources/tokenizer \
  --model-config configs/models/bert_base.json \
  --output-dir outputs/pretraining --device cuda --precision bf16
```

For `02_finetune_tissue.py` and `03_finetune_xenograft.py`, provide the same partition arguments, a local `--init-checkpoint` and a binary `--label-map`. `03_calibrate_pdx_cdx.py` is an alias for xenograft fine-tuning. See [command names and aliases](docs/NAMING.md).

The sample manifest requires `sample_id,patient_id,source_library_id,split`; `train`, `eval`/`validation` and `test` are supported. Patient, sample and source-library membership cannot cross partitions. WBC backgrounds require the same separation as tumour sources. The builder does not assign these partitions automatically.

Configure the optimizer, precision, step schedule and checkpoint-selection policy through CLI options. `--checkpoint-selection lowest-eval-loss` selects using an independent evaluation set; `last` selects the final weights. The MLM default `--masking-policy tokenizer` respects the supplied tokenizer's special-token definitions. Checkpoints save these settings, class names and tokenizer identities. Existing training directories are never overwritten.

## Analysis

The following commands execute on supplied local inputs:

| Entrypoint | Operation |
| --- | --- |
| `05_aggregate_samples.py` | Per-sample probability mean, threshold-positive fraction, top-k or top-fraction summaries |
| `06_run_stage_i.py` | Five-fold stratified sample classification with fixed LR and training-fold preprocessing |
| `07_benchmark_mixtures.py` | R², MSE and MAE using realized mixture fractions |
| `08_interpret_attention.py` | Local checkpoint attention export and per-read/layer category summaries |

For example:

```bash
python pipelines/05_aggregate_samples.py \
  --predictions outputs/sample_A_scores.csv --top-fraction 0.05 \
  --output-dir outputs/sample_summaries
python pipelines/06_run_stage_i.py \
  --features-csv sample_features.csv --feature-columns feature_A feature_B \
  --positive-label Cancer --n-splits 5 --classifier logistic --regularization-c 0.3 \
  --output-dir outputs/sample_oof
```

The sample-classification interface (`stage-i`) defaults to class-balanced logistic regression with fixed `C=0.3` and five shuffled stratified folds (`seed=42`). `StratifiedKFold` splits distinct patients, and all samples from a patient stay in the same fold. Median imputation, ANOVA selection and scaling are fitted within training folds. Classifier parameters are fixed across folds. Attention export writes model attention tensors and per-read/layer summaries. [Workflow details](docs/CODE_ORGANIZATION.md) describe each input and output.

Tumour-fraction estimates are explicit inputs to the mixture benchmark. Sample aggregation exports read-score summaries.

## Controlled BAM mixtures

The shell interface accepts positional source/ratio arguments:

```bash
bash scripts/downSampleBamMix_target_total_3KMreads.sh \
  mixture 5 outputs/mixtures 0.1 tumor.bam 0.9 background.bam --threads 8
```

The default budget is an expected 30 million mapped alignment records, and the manifest records realized source counts/proportions. Use `--exclude-flags 0x904` for primary mapped alignments. Paired reads and unique molecules are different counting units. See [BAM mixing](docs/BAM_MIXING.md). Bundled composition tables are explicit numerical inputs; they are not regenerated from an assumed distribution.

## Checks

```bash
conda run -n ctDNA-BERT python -m unittest discover -s tests -v
conda run -n ctDNA-BERT ruff check .
conda run -n ctDNA-BERT python -m build
```

Every numbered command supports `--help` and `--dry-run`. A dry run inspects parameters without executing a scientific workflow. The test suite includes actual small BAM operations, standard BERT training/scoring, dataset writing and grouped sample analysis. Slurm files are configurable examples; choose the partition and resources for the site.

## License and citation

The project code is licensed under the [MIT License](LICENSE). Dependencies retain their own licenses. Trained model weights are not bundled and remain under restricted access.

[CITATION.cff](CITATION.cff) contains machine-readable software citation metadata for version 0.2.8.
