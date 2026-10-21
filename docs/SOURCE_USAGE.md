# Running from GitHub source

Download the repository using **Code > Download ZIP** on GitHub, or clone it. Extract the archive if needed and open a terminal in the repository root, which contains `ctdna-bert`, `src/`, `resources/` and `configs/`.

## Runtime dependencies

Use Python 3.9 or later. `requirements.txt` lists workflow dependencies; `requirements-testing.txt` records the Python 3.9 reference versions and test tools. [Runtime requirements](ENVIRONMENT.md) gives the tested versions and platform details.

| Workflow | Required components |
| --- | --- |
| Logo, help, version and parameter-only plans | Python standard library |
| Read tokenization and encoded datasets | NumPy, tokenizers, PyArrow; pysam for BAM/MHAPX and datasets for HuggingFace output |
| BERT training and read scoring | PyTorch, Transformers, safetensors and the dataset dependencies |
| Sample classification and mixture evaluation | pandas, NumPy, SciPy and scikit-learn |
| Attention export | Model dependencies and pandas |
| BAM mixtures | Python and the external samtools executable |
| Species separation | pysam; matching reference FASTAs for bisulfite-aware NM recalculation |

Dependencies must be available in the selected Python environment. Run `python --version` and `samtools --version` to check the selected executables. Samtools is needed for BAM mixing, while help and read-scoring commands do not require it.

## Source launcher

```bash
python ctdna-bert
python ctdna-bert --logo
python ctdna-bert --version
python ctdna-bert resources
python ctdna-bert demo --output-dir outputs/synthetic_smoke
```

The launcher adds the adjacent `src/` directory automatically. It also works when called by absolute path from another directory. Relative input and output arguments are resolved by each workflow using its normal working-directory rules. Keep the source, configuration and resource directories together when moving the checkout.

Logo, version and top-level help require only Python. Workflows load their dependencies when selected. Use [terminal options](CLI.md) for the Unicode/ASCII logo and script-output behavior.

## Workflow commands

| Launcher command | Numbered script |
| --- | --- |
| `python ctdna-bert build-dataset` | `python pipelines/00_build_read_dataset.py` |
| `python ctdna-bert mix-bams` | `python pipelines/00_mix_bams.py` |
| `python ctdna-bert separate-species` | `python pipelines/00_separate_species.py` |
| `python ctdna-bert filter-blacklist` | `python pipelines/00_filter_genome_blacklist.py` |
| `python ctdna-bert register-checkpoint` | `python pipelines/00_register_checkpoint.py` |
| `python ctdna-bert pretrain` | `python pipelines/01_pretrain_mlm.py` |
| `python ctdna-bert finetune-tissue` | `python pipelines/02_finetune_tissue.py` |
| `python ctdna-bert finetune-xenograft` | `python pipelines/03_finetune_xenograft.py` |
| `python ctdna-bert score` | `python pipelines/04_infer_reads.py` |
| `python ctdna-bert aggregate` | `python pipelines/05_aggregate_samples.py` |
| `python ctdna-bert stage-i` | `python pipelines/06_run_stage_i.py` |
| `python ctdna-bert benchmark` | `python pipelines/07_benchmark_mixtures.py` |
| `python ctdna-bert attention` | `python pipelines/08_interpret_attention.py` |

Append `--help` for workflow arguments or `--dry-run` for a parameter plan. [Workflow interfaces](CODE_ORGANIZATION.md) describes accepted inputs and outputs. `build-dataset --mhapx` reads existing MHAPX input and writes encoded datasets.

## Models and resources

`resources` reports the repository tokenizer and BERT architecture template. `--output-dir PATH` exports copies to a new directory. The template contains no trained weights or output class mapping.

Trained model weights remain under restricted access. Select a compatible local checkpoint and matching tokenizer through `register-checkpoint`, then supply the resulting directory to scoring or attention. Safetensors is supported by the reference PyTorch 1.13.0 runtime; `.bin` weights require PyTorch >=2.6. See [model input options](MODEL_INPUT.md) and [data and weights](DATA_AND_WEIGHTS.md).

## Development checks

Use the dependency versions and test tools in `requirements-testing.txt`, then run from the repository root:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python -m ruff check .
```

The `pyproject.toml` file configures test discovery and linting. The numbered scripts and `examples/run_smoke.py` also add the source path themselves.
