# Installation and local packaging

The distribution name is `ctdna-bert`, the Python import is `ctdna_bert` and the installed command is `ctdna-bert`. This document covers pip installation and the local Conda/mamba package channel.

## pip

From this source checkout, install workflow dependencies and the package with:

```bash
python -m pip install -e '.[all]'
```

Use `python -m pip install '.[all]'` for a non-editable source installation, or `python -m pip install .` for the lightweight core. Core installation includes NumPy, the BPE runtime, tokenizer files, model configuration and command dispatch. Data preparation requires `data`/`bio` dependencies, model workflows require `training`, and sample workflows require `analysis`. The `all` extra includes those Python dependencies. The external samtools executable must be installed separately for BAM mixing. For test and build tools, install `python -m pip install -e '.[all,dev]'`.

The source checkout does not include `dist/`. To install a local wheel, first build the wheel and source distribution:

```bash
python -m pip install build
python -m build --outdir dist/pip
```

Then install the generated wheel:

```bash
python -m pip install './dist/pip/ctdna_bert-0.2.10-py3-none-any.whl[all]'
```

The same command accepts a downloaded wheel by replacing the path with its local filename. See [distribution files](../packaging/DISTRIBUTIONS.md) for the package layout.

## Conda and mamba

The source checkout includes an environment specification that does not require a local package channel:

```bash
conda env create -f environment.yml
conda activate ctDNA-BERT
```

### Build a local channel

The recipe builds two packages:

| Package | Contents |
| --- | --- |
| `ctdna-bert` | Core Python code, bundled tokenizer/configuration and NumPy/tokenizers dependencies |
| `ctdna-bert-full` | The same core package plus read preparation, model, analysis and samtools dependencies |

With conda-build, conda-index and conda-package-handling installed in a build environment, run from the repository root:

```bash
conda build packaging/conda --python 3.9 --no-anaconda-upload --no-include-recipe \
  -c pytorch -c conda-forge -c bioconda --output-folder build/conda-raw
python packaging/conda/sanitize_artifacts.py \
  build/conda-raw/noarch/*.conda --output-dir dist/conda/noarch
conda index dist/conda
```

Run the sanitization step in the build environment. It removes local-install URLs, recipe paths and the builder's environment inventory, then updates installed-file lists and hashes. The distribution channel contains the sanitized archives. Runtime code is preserved. Both Conda packages declare the MIT license and include `LICENSE`.

After building and indexing the channel above, install the full workflow into a new environment:

```bash
conda create -n ctDNA-BERT-package --override-channels \
  -c "file://$PWD/dist/conda" -c pytorch -c conda-forge -c bioconda \
  python=3.9 ctdna-bert-full
conda activate ctDNA-BERT-package
```

Replace `ctdna-bert-full` with `ctdna-bert` for the core. The local-channel method lets Conda resolve dependencies. A direct local archive installation is intended for an environment whose dependencies are already present. Python code is packaged as noarch; external dependencies still require builds for the chosen platform. Local installation checks use macOS arm64; other platforms require their own validation.

### Install with mamba

After building or obtaining the indexed local channel described above, mamba can install the same Conda packages:

```bash
mamba create -n ctDNA-BERT-package --override-channels \
  -c "file://$PWD/dist/conda" -c pytorch -c conda-forge -c bioconda \
  python=3.9 ctdna-bert-full
mamba run -n ctDNA-BERT-package ctdna-bert
```

`mamba run` launches the command inside the selected environment. A configured shell can also activate the environment before running `ctdna-bert`. See the [Mamba user guide](https://mamba.readthedocs.io/en/latest/user_guide/mamba.html).

## Running the installed workflows

```bash
ctdna-bert
ctdna-bert --logo
ctdna-bert --version
ctdna-bert resources --output-dir local_resources
ctdna-bert demo --output-dir outputs/synthetic_smoke
```

Resource export creates a new directory containing `tokenizer/` and the architecture template `models/bert_base.json`. It does not select a trained checkpoint or define output classes. Existing output directories are protected. Model weights remain separate and restricted; access instructions will be announced with the release.

Launching `ctdna-bert` or `ctdna-bert --help` displays the logo, installed version, feature overview and workflow list. `--logo` prints only the logo and version. `--ascii` requests an ASCII logo, and `--no-logo` hides it. These display options apply to the top-level interface; workflow commands keep their usual JSON/result output. See [terminal options](CLI.md).

| Command | Source-checkout equivalent |
| --- | --- |
| `ctdna-bert build-dataset` | `00_build_read_dataset.py` |
| `ctdna-bert mix-bams` | `00_mix_bams.py` |
| `ctdna-bert separate-species` | `00_separate_species.py` |
| `ctdna-bert filter-blacklist` | `00_filter_genome_blacklist.py` |
| `ctdna-bert register-checkpoint` | `00_register_checkpoint.py` |
| `ctdna-bert pretrain` | `01_pretrain_mlm.py` |
| `ctdna-bert finetune-tissue` | `02_finetune_tissue.py` |
| `ctdna-bert finetune-xenograft` | `03_finetune_xenograft.py` |
| `ctdna-bert score` | `04_infer_reads.py` |
| `ctdna-bert aggregate` | `05_aggregate_samples.py` |
| `ctdna-bert stage-i` | `06_run_stage_i.py` |
| `ctdna-bert benchmark` | `07_benchmark_mixtures.py` |
| `ctdna-bert attention` | `08_interpret_attention.py` |

Use the subcommand's `--help` for workflow arguments and `--dry-run` to inspect its configuration. Both `ctdna-bert` and `python -m ctdna_bert` call the same interface. Workflows use explicit local inputs. `demo` generates its own synthetic inputs.

`03_calibrate_pdx_cdx.py` and its pipeline key are aliases for xenograft fine-tuning. [Command names and aliases](NAMING.md) lists accepted names.

Read scoring selects a saved class with `--score-class CLASS_NAME`; `--tumor-label` is an alias. Schema version 2 inference manifests use the `score_class` field and record the selected class index.

Select the trained model explicitly through `ctdna-bert register-checkpoint --checkpoint PATH`. `PATH` can be a model directory or a single complete weight file; bin files require torch >=2.6 and are rejected by the pinned torch 1.13.0 environment. Use `--config PATH` for a separate saved configuration. Then pass the registered directory to scoring or attention. Neither a checkpoint path nor a reference configuration is preselected. See [model input options](MODEL_INPUT.md).

Packaging references: [Python packaging names](https://packaging.python.org/en/latest/specifications/name-normalization/), [Conda recipe metadata](https://docs.conda.io/projects/conda-build/en/stable/resources/define-metadata.html).
