# BAM input and processing

`python ctdna-bert build-dataset --bam PATH` reads an aligned Bismark BAM with per-read `XM` methylation tags and a matching reference FASTA. It extracts reference-aligned sequence and CpG states, constructs paired body/terminal inputs and writes encoded model datasets.

## Input requirements

- An aligned Bismark BAM with `XM` tags and valid CIGAR strings. Missing `XM` records are skipped.
- A matching reference FASTA with the same assembly and chromosome names. Prepare its `.fai` index before running the workflow.
- A tokenizer matching the checkpoint used for scoring, or the bundled tokenizer for a new training run.
- A sample identifier and, for supervised training, an explicit class label and label map.

Raw-read quality control, adapter trimming, bisulfite alignment and duplicate marking take place before this input interface. The reader excludes alignments already marked as duplicates. BAM records are scanned sequentially, so the dataset builder does not require a BAM index.

## Processing steps

1. Optionally separate human/mouse alignments of the same library with `separate-species`.
2. Filter alignment flags, MAPQ and any supplied blacklist intervals.
3. Fetch the reference interval and project the query-length `XM` string through the CIGAR.
4. Assign CpG methylation, retain the selected primary mates and extract terminal context.
5. Encode the body and terminal strings with the matching BPE tokenizer, then pad or truncate to the configured token budget.
6. Write an Arrow dataset and manifest, or a saved HuggingFace dataset.
7. Score encoded reads using a selected local checkpoint and summarize probabilities within samples.

The builder skips unmapped (`0x4`), secondary (`0x100`), QC-fail (`0x200`), duplicate (`0x400`) and supplementary (`0x800`) alignments. Reference intervals containing `N`, records with no `XM` tag and records below the CpG threshold are also skipped.

CIGAR projection accounts for insertions, deletions, skips and clipping when aligning the methylation string to the reference span. CpG methylation is assigned before strand-dependent reversal. The default terminal segment is six positions from the oriented end. See [paired input encoding](MODEL_CARD.md).

Each retained paired-end alignment produces a separate row with `/1` or `/2` appended to its query name. Coordinates use zero-based half-open intervals. Sample/read identifiers and coordinates remain row metadata.

## Build a dataset

```bash
python ctdna-bert build-dataset \
  --bam sample_A.bam --reference-fasta reference.fa \
  --sample-id sample_A --min-mapq 20 --min-cpgs 1 \
  --paired-policy all --tokenizer /path/to/matching_tokenizer \
  --output-dir outputs/read_datasets/sample_A
```

The default outputs are:

| Output | Contents |
| --- | --- |
| `train.arrow` | Encoded rows, input IDs, masks, segment IDs and read metadata |
| `train.manifest.json` | Row/sample counts, output columns and input metadata |

Use `--split NAME` to change the output basename. Existing dataset files are protected. A supplied BAM or reference sequence is not rewritten by the builder.

| Option | Default | Behavior |
| --- | --- | --- |
| `--min-mapq` | `0` | Minimum BAM mapping quality |
| `--min-cpgs` | `1` | Minimum CpGs in the reference-aligned sequence |
| `--paired-policy` | `all` | Retain both primary mates as separate rows; `read1` selects the first mate |
| `--blacklist-bed` | Unset | Exclude alignments overlapping a zero-based half-open BED interval |
| `--max-non-cpg-methylation` | Unset | Maximum methylated fraction among called CHG/CHH positions |
| `--limit` | Unset | Maximum emitted alignments |
| `--max-length` | `64` | Model token budget, including control and terminal tokens |
| `--max-bases` | `200` | Body sequence limit before tokenization |
| `--batch-size` | `1024` | Arrow writer batch size |
| `--writer` | `arrow` | `hf-dataset` selects a saved HuggingFace dataset |

The command-line options take precedence over pipeline configuration defaults. Inspect output counts and use explicit sample/patient/library partitions for training; the input builder does not assign partitions.

## Human/mouse inputs

For separately aligned human and mouse BAMs of the same library:

```bash
python ctdna-bert separate-species \
  --human-bam sample_human.bam --mouse-bam sample_mouse.bam \
  --human-reference human.fa --mouse-reference mouse.fa --bisulfite \
  --output-dir outputs/sample_A_species
```

Pass `outputs/sample_A_species/human.bam` and the matching human FASTA to `build-dataset --bam`. The separation command writes coordinate-sorted indexed human/mouse BAMs and a run manifest. [Species-separation documentation](SPECIES_SEPARATION.md) defines its input tags, scores and count units.

Blacklist filtering is available directly through `build-dataset --blacklist-bed`, or as `filter-blacklist` when a filtered BAM is needed. Controlled BAM subsampling and mixing use `mix-bams`; see [BAM mixing](BAM_MIXING.md).

## Scoring and sample summaries

After registering a compatible local checkpoint:

```bash
python ctdna-bert score \
  --dataset outputs/read_datasets/sample_A/train.arrow \
  --checkpoint outputs/registered_model --score-class CLASS_NAME \
  --output-csv outputs/sample_A_scores.csv

python ctdna-bert aggregate \
  --predictions outputs/sample_A_scores.csv --top-fraction 0.05 \
  --output-dir outputs/sample_summaries
```

Select an exact saved class name. Scoring exports probabilities and a manifest; aggregation exports sample-level read-score summaries. See [checkpoint registration](MODEL_INPUT.md) and [sample analysis](CODE_ORGANIZATION.md#sample-analysis).
