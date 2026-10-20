# Terminal interface

The `ctdna-bert` command displays a five-line block-letter logo, the installed software version, a feature overview and the available workflows. `python -m ctdna_bert` provides the same interface. The display is included in the Python package and works after installation with pip, Conda or mamba.

## Display options

| Invocation | Output |
| --- | --- |
| `ctdna-bert` | Logo, version, feature overview, workflow list and examples |
| `ctdna-bert --help` | The same help page |
| `ctdna-bert --logo` | Logo, version and one-line description |
| `ctdna-bert --ascii` | Help with `#` characters in the logo |
| `ctdna-bert --ascii --logo` | Standalone ASCII logo and version |
| `ctdna-bert --no-logo` | Help page without the logo |
| `ctdna-bert --version` | One line containing the package name and version |

The default logo uses Unicode full-block characters. If the output encoding cannot represent those characters, the command selects the ASCII form automatically. `--ascii` is also available for terminals whose fonts do not display block characters well.

The logo is displayed when launching the command or requesting top-level help. The same entrypoint is installed by each package manager. Install and activate the environment, then run `ctdna-bert`; no shell startup configuration is needed.

## Workflow help

```bash
ctdna-bert build-dataset --help
ctdna-bert pretrain --help
ctdna-bert score --help
ctdna-bert aggregate --help
```

Each workflow documents its own input paths, filtering or model options, and outputs. BAM, existing MHAPX files and read tables are accepted by `build-dataset`; its output is an encoded model dataset. [Read preparation](CODE_ORGANIZATION.md#preparation) links the format-specific guides.

## Script output

Display options are global options placed before a workflow name. The workflows print their normal plans or result reports, without a logo prefix:

```bash
ctdna-bert pretrain --dry-run > pretraining_plan.json
ctdna-bert score --dry-run > scoring_plan.json
ctdna-bert --version > installed_version.txt
```

The standalone `--logo` option exits after display and is used separately from workflow execution. `--logo` and `--no-logo` are mutually exclusive. Display commands do not load checkpoints, read datasets, create output directories or import optional model dependencies.
