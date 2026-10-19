# Executable workflow interfaces

All numbered commands accept `--help` and `--dry-run`; normal execution requires their stated local inputs. `pipelines/_bootstrap.py` enables source-checkout use before installation. The registry lists the runnable commands without site-specific paths.

Installed packages expose the same workflows through `ctdna-bert` and `python -m ctdna_bert`. The CLI defers workflow imports, exports bundled resources through `resources`, and includes the offline example through `demo`. See [installation](INSTALLATION.md) for the command mapping and pip/Conda build instructions.

## Preparation

- `00_build_mhapx_dataset.py` validates MHAPX CpG calls against the reference, reconstructs the interval from column 2 minus column 7 through column 3 plus column 8, and preserves multiplicities. It also supports body-only CpG spans and explicit fragment bounds. mHapX v1/v2 annotation columns (record status, boundary provenance, RRBS end status) are kept as row metadata. See [MHAPX input](MHAPX_INPUT.md).
- `00_separate_species.py` compares human/mouse alignments of the same reads, groups evidence by query name and mate, and exports coordinate-sorted indexed BAMs, counts and an execution manifest. Optional NM recalculation supports Bismark CT/GA contexts. See [species separation](SPECIES_SEPARATION.md).
- `00_filter_genome_blacklist.py` excludes mapped alignments overlapping a supplied BED. Both BAM and BED coordinates use zero-based half-open intervals.
- `00_build_read_dataset.py` converts Bismark XM-tagged BAMs with a reference FASTA, or prepared methylation tables, to Arrow IPC or HuggingFace datasets. BPE preserves the body/terminal pair, strand-aware M markers and fixed tokenizer IDs. Body length, MAPQ, blacklist, paired-read policy and optional non-CpG-call filtering are configurable. Both primary mates can be retained with distinct `/1` and `/2` read IDs; `--paired-policy read1` is an explicit alternative.
- `00_mix_bams.py` and the compatibility shell script construct BAM mixtures and record actual source counts. See [BAM_MIXING.md](BAM_MIXING.md).
- `00_register_checkpoint.py` accepts a user-selected model directory or one complete weight file with its saved configuration, and pairs it with the matching tokenizer in a new directory. Weight bytes and class names are preserved. See [model input options](MODEL_INPUT.md).

The BAM reader uses reference-aligned sequences and XM methylation calls. Prepared `modified_seq` and terminal strings can be supplied directly. Genomic coordinates remain row metadata.

## Training and inference

`training/data.py` loads Arrow IPC or a single saved HuggingFace Dataset and validates sample, patient and source-library split assignments. `training/engine.py` implements local standard BERT training with AdamW, linear scheduling, reproducible seeds, configurable gradient clipping and saved checkpoint selection. `training/provenance.py` fingerprints datasets, tokenizers and checkpoint files.

- `01_pretrain_mlm.py`: `BertForMaskedLM`, 15% masking and 80/10/10 corruption. The default tokenizer policy respects the supplied special-token definitions.
- `02_finetune_tissue.py`: two-class tissue/haematopoietic fine-tuning, initialized from an explicit local checkpoint.
- `03_finetune_xenograft.py`: two-class xenograft/WBC fine-tuning. `03_calibrate_pdx_cdx.py` is a compatibility alias for the same training interface.
- `04_infer_reads.py`: `BertForSequenceClassification` in inference mode, explicit `--score-class`, tokenizer identity validation, score CSV and provenance manifest. `--tumor-label` remains a compatibility alias.

Training requires train/evaluation inputs and a sample manifest. A supervision task requires its explicit two-class mapping. The run manifest records all CLI settings, selection policy, checkpoints and input hashes. No external checkpoint is downloaded automatically.

## Sample analysis

`analysis/aggregation.py` uses all input eligible reads as the denominator for the mean and threshold-positive fraction. Ranking is within sample, with stable input-order tie breaking. Top-fraction selection uses `ceil(n*f)` with a minimum of one; top-k requires at least k reads. Duplicate sample/read keys are rejected. Output: `sample_summary.csv` and manifest.

`analysis/stage_i.py` accepts explicit numeric sample features and patient IDs. The default classifier is logistic regression with fixed `C=0.3`, `class_weight=balanced` and `max_iter=2000`. `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` splits distinct patients by label, then assigns every sample of each patient to that fold. Median imputation, ANOVA selection of up to 2000 features, scaling and classifier fitting use only the training partition. The classifier and C are fixed across folds. `--classifier svm-rbf` selects the optional fixed RBF-SVM (`C=20`, `gamma=1/d`). Outputs include OOF probabilities and decision scores, metrics, patient/sample fold assignments and fitted preprocessing statistics. The manifest records the splitter, split unit and fixed-model configuration.

`analysis/mixtures.py` computes R², MSE and MAE from `mixture_id,realized_fraction,estimated_fraction`. Completed BAM manifests can supply the realized tumour fraction using explicit tumour-source names. Source tables are retained, and a constant-target R² is reported as undefined rather than invented.

`analysis/attention.py` loads a local frozen checkpoint with eager attention and exports token-level, read-category and layer summaries. It excludes control/padding positions while retaining MG/GM. Each read contributes its head/pair average before the across-read summary. Categories are methylation-bearing pairs, mixed pairs and sequence-only pairs. Attention is descriptive; these exports do not infer binding, mechanisms or significance by themselves.

## Resources and package layout

`resources/tokenizer/` contains the supplied BPE files. `configs/models/bert_base.json` is an architecture template without class names or a trained-model identity. No checkpoint is selected by default. `environment.yml` and `requirements-testing.txt` describe local testing. `examples/run_smoke.py` generates a complete small synthetic exercise and validates its structural outputs.

Numbered model workflows use Transformers. The existing native-model API remains available for component tests and compatibility; optional auxiliary features are disabled by default. Weights, participant data, generated datasets, runtime manifests and results are kept outside source distributions.
