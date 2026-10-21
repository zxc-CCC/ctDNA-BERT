# Terminal interface

From the repository root, `python ctdna-bert` displays a five-line block-letter logo, the source version, a feature overview and the available workflows. The launcher reads the adjacent source directory automatically. See [running from source](SOURCE_USAGE.md) for the checkout layout and dependencies.

## Display options

| Invocation | Output |
| --- | --- |
| `python ctdna-bert` | Logo, version, feature overview, workflow list and examples |
| `python ctdna-bert --help` | The same help page |
| `python ctdna-bert --logo` | Logo, version and one-line description |
| `python ctdna-bert --ascii` | Help with `#` characters in the logo |
| `python ctdna-bert --ascii --logo` | Standalone ASCII logo and version |
| `python ctdna-bert --no-logo` | Help page without the logo |
| `python ctdna-bert --version` | One line containing the software name and version |

The default logo uses Unicode full-block characters. If the output encoding cannot represent those characters, the command selects the ASCII form automatically. `--ascii` is also available for terminals whose fonts do not display block characters well.

The logo is displayed when launching the command or requesting top-level help. Display commands require only Python and do not change shell startup configuration.

## Workflow help

```bash
python ctdna-bert build-dataset --help
python ctdna-bert pretrain --help
python ctdna-bert score --help
python ctdna-bert aggregate --help
```

Each workflow documents its own input paths, filtering or model options, and outputs. BAM, existing MHAPX files and read tables are accepted by `build-dataset`; its output is an encoded model dataset. [Read preparation](CODE_ORGANIZATION.md#preparation) links the format-specific guides.

## Script output

Display options are global options placed before a workflow name. The workflows print their normal plans or result reports, without a logo prefix:

```bash
python ctdna-bert pretrain --dry-run > pretraining_plan.json
python ctdna-bert score --dry-run > scoring_plan.json
python ctdna-bert --version > source_version.txt
```

The standalone `--logo` option exits after display and is used separately from workflow execution. `--logo` and `--no-logo` are mutually exclusive. Display commands do not load checkpoints, read datasets, create output directories or import optional model dependencies.
