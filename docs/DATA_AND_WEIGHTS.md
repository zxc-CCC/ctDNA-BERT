# Data and model access

## Restricted weights

Trained ctDNA-BERT model weights are under restricted access and are not included in this repository. Access instructions will be announced with the release.

Model input consists of a checkpoint, saved model configuration and matching tokenizer. Users choose a model directory or a complete weight file with its configuration. Select an exact saved class name with `--score-class`.

`python ctdna-bert register-checkpoint` or `pipelines/00_register_checkpoint.py` creates a separate local registered directory from the selected inputs. It verifies architecture/vocabulary and an optional user-selected reference configuration, copies the original weight bytes unchanged, adds the tokenizer fingerprint, and writes a registration manifest. It does not train, rename classes, overwrite the source or download weights. Allow disk space for the copy. See [model input options](MODEL_INPUT.md).

Registration records an initialization-reference hash and any explicitly saved checkpoint step in the configuration and registration manifest.

## Included resources

- The trained BPE tokenizer and its control-token configuration under `resources/tokenizer/`.
- A BERT architecture template under `configs/models/`, without a trained checkpoint or class mapping.
- Small numerical mixture-design tables under `resources/mixtures/`.
- An offline synthetic workflow and expected structural outputs under `examples/`.
- Dependency requirements and tested versions.

## Runtime inputs

Sequencing data, sample manifests, encoded read datasets and sample feature matrices are supplied through explicit input paths. Sample partitions are specified in the training manifest.

For a training run, supply a manifest with sample, patient, source-library and split identifiers. Background libraries and derived mixtures must be partitioned by their underlying source identities. Model weights, BAM/BAI/CSI, reference FASTA and generated Arrow/results directories remain outside source control.

Reference resources such as the assembly FASTA and matching genome blacklist must be supplied locally through explicit paths. The code does not automatically download or redistribute these data.

`python ctdna-bert separate-species` compares human/mouse alignments of the same reads and writes human-origin and mouse-origin BAMs. Its manifest records software versions, reference identifiers, parameters and retained counts. Human-origin BAMs can be passed directly to read preparation. See [species separation](SPECIES_SEPARATION.md).
