# Execution and validation

## Environment

Run from the GitHub checkout using a Python environment with the dependencies in `requirements.txt`. `requirements-testing.txt` records the Python 3.9 reference versions and test tools. BAM mixing additionally requires samtools; the reference version is 1.24. See [runtime requirements](ENVIRONMENT.md) and [source execution](SOURCE_USAGE.md).

```bash
python examples/run_smoke.py --output-dir outputs/synthetic_smoke
PYTHONPATH=src python -m unittest discover -s tests -v
python -m ruff check .
```

The offline example generates read tables and initializes tiny BERT models randomly. It writes datasets, checkpoints, read scores, sample summaries and attention exports. Expected output names and counts are listed under [examples](../examples/README.md).

## Checkpoint and tokenizer

Trained model weights are under restricted access. Access instructions will be announced with the release. Supply a checkpoint directory, or one complete weight file with its saved configuration. `python ctdna-bert register-checkpoint` creates a new model directory, copies weight bytes, records file hashes and pairs the model with its matching tokenizer. See [model input options](MODEL_INPUT.md).

Inference selects an exact saved class name with `--score-class`; `--tumor-label` is an alias. Schema version 2 manifests record the class name and index, checkpoint/tokenizer fingerprints and inference mode. `configs/models/bert_base.json` supplies model dimensions for initialization. Registration records an initialization-reference hash and any saved checkpoint step.

The paired BPE tokenizer has 4098 entries. Methylation marking precedes strand-dependent reversal. Each paired input contains `[CLS] body [SEP] terminal [SEP]`, with separate segment type IDs. Within the 64-token limit, body truncation preserves the terminal tokens. Rebuild encoded datasets after changing token IDs, special-token definitions or feature encoding.

## Sample partitions

Supply `sample_id,patient_id,source_library_id,split` for every training/evaluation sample. The training interface rejects patient, sample or source-library identities assigned to multiple partitions. Partition assignments are explicit inputs. Apply the same identifiers to source libraries, WBC backgrounds and derived mixtures.

Run manifests record dataset hashes, input identities, parameters and software versions. Relative CLI paths resolve under the documented working directory. Existing result directories are protected.

## Read preparation

BAM input requires a matching reference FASTA and Bismark XM methylation tags; see the [BAM input guide](BAM_INPUT.md) for filters and output fields. Prepared tables accept sequence/methylation columns or a methylation-marked sequence. Existing MHAPX files are read through `build-dataset --mhapx`, using CpG calls and column offsets to reconstruct reference windows; see [MHAPX input format](MHAPX_INPUT.md).

MAPQ, blacklist intervals, paired-read retention and non-CpG-call thresholds are explicit parameters. The `all` paired policy emits both primary mates with distinct `/1` and `/2` identifiers. Genomic coordinates and input identifiers remain metadata.

Arrow IPC uses batches of 1024 rows by default. `--writer hf-dataset` materializes rows before saving a HuggingFace Dataset. Writers stage output and publish it without replacement. Ordinary failures clean staged files; interrupted runs may require inspection of remaining locks and temporary files.

## BAM mixtures

Mixture construction takes an alignment-count budget, source proportions, seed and exclusion mask. Every completed replicate records requested and realized source counts and fractions. The benchmark uses realized fractions as targets. Composition-table rows are explicit numerical inputs. See [BAM mixing](BAM_MIXING.md) for seed allocation, counting units and sampling behavior.

## Training and checkpoint selection

Training parameters include the initialization checkpoint, tokenizer, model dimensions, data partitions, optimizer, seed, precision and step schedule. The default MLM `tokenizer` masking policy uses special-token metadata from the supplied tokenizer.

`--checkpoint-selection lowest-eval-loss` selects the saved weights with the minimum evaluation loss. `--checkpoint-selection last` selects the final weights. Run manifests record the selected policy, selected checkpoint loss and minimum observed loss separately.

## Analysis outputs

Aggregation writes per-sample means, threshold-positive fractions and rank-based summaries from read scores. Sample classification defaults to fixed class-balanced LR with `C=0.3` and five stratified folds. Stratification uses distinct patients; preprocessing is fitted within each training fold. Mixture benchmarking compares supplied estimates with realized fractions. Attention export writes token-level, read-category and layer-summary CSV tables. See [workflow interfaces](CODE_ORGANIZATION.md) for the input schemas and output files.

## Automated checks

The test suite covers BAM operations, both strands, MHAPX layouts and offsets, dataset writing, paired BPE truncation, checkpoint registration, training, frozen scoring and sample analysis. The offline example checks output counts, class mapping, probability ranges and completion status using generated inputs.
