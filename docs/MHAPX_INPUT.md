# MHAPX input format

`python ctdna-bert build-dataset --mhapx PATH` reads an existing tab-separated `.mhapx` or gzip/BGZF-compressed `.mhapx.gz` file. It combines the input CpG calls with a matching indexed reference FASTA and writes an encoded Arrow IPC or HuggingFace dataset.

This input path requires pysam, PyArrow, NumPy and tokenizers. See [runtime requirements](ENVIRONMENT.md) for versions.

## Required columns

| Column | Field | Input requirement |
| --- | --- | --- |
| 1 | Chromosome | Must match the reference FASTA |
| 2 | First CpG cytosine | Inclusive genomic coordinate |
| 3 | Last CpG cytosine | Inclusive genomic coordinate |
| 4 | Methylation haplotype | Called states in genomic order, using `0` and `1` |
| 5 | Count | Positive integer; expanded into this many observations |
| 6 | Strand | `+` or `-` |
| 7 | Left offset | Nonnegative distance extending the window to the left |
| 8 | Right offset | Nonnegative distance extending the window to the right |

Select `--mhapx-coordinates one-based-inclusive` or `zero-based-inclusive`. Columns 2 and 3 describe CpG cytosines rather than BED fragment bounds. The reader validates the anchor positions and number of CpGs against the reference.

The default interval uses:

```text
fragment_start = column 2 - column 7      (inclusive)
fragment_end   = column 3 + column 8      (inclusive)
```

This rule applies on both strands. For example, `chr1 10497 10579 1111111 1 - 1 9 PE_SINGLETON E/E` selects the one-based inclusive interval **10496–10588** and retains all seven calls. Encoded row coordinates are zero-based half-open: `start=10495, end=10588`.

Six-column input is supported with `--mhapx-window cpg-span` or an explicit fragment-bounds sidecar. The default offset window requires columns 7 and 8.

## Optional annotation columns

The reader accepts 6, 8, 9, 10 or 11 columns. Columns 9–11 are retained as row metadata and do not enter model tensors.

| Columns | Column 9 | Column 10 | Column 11 |
| --- | --- | --- | --- |
| 6 or 8 | Absent | Absent | Absent |
| 9 | `record_status` | Absent | Absent |
| 10, end-annotation layout | `record_status` | `end_status` | Absent |
| 10, boundary-annotation layout | `record_status` | `boundary_provenance` | Absent |
| 11 | `record_status` | `boundary_provenance` | `end_status` |

`record_status` accepts `SE`, `PE_SINGLETON`, `PE_MERGED_OVERLAP`, `PE_MERGED_NOGAP` or `PE_SPLIT_GAP`. Column 10 distinguishes ten-column layouts: left/right pairs from `P`/`I`/`U` are boundary annotations, while pairs from `E`/`N`/`NA` are end annotations. Eleven-column records require a boundary pair in column 10 and an end pair in column 11. Layout detection is per record.

The corresponding output fields are `mhapx_layout`, `mhapx_record_status`, `mhapx_boundary_provenance` and `mhapx_end_status`. Missing annotations are stored as empty strings. Values are preserved after format validation.

## Build a model-input dataset

```bash
python ctdna-bert build-dataset \
  --mhapx sample_A.mhapx.gz --reference-fasta reference.fa \
  --mhapx-coordinates one-based-inclusive --sample-id sample_A \
  --tokenizer /path/to/matching_tokenizer \
  --output-dir outputs/sample_A_dataset
```

By default, this writes `train.arrow` and `train.manifest.json`. `--writer hf-dataset` selects a saved HuggingFace dataset instead. The encoded dataset can be supplied to the existing training and scoring commands.

Each count is expanded through a streaming iterator. IDs such as `sample_A:mhapx:42:3` identify the third observation from physical input line 42. Original counts, coordinates, offsets and annotation columns are recorded with the encoded rows. These IDs identify expanded observations, rather than recovered BAM query names.

Methylation is assigned in genomic order before strand-dependent reversal. The terminal segment uses the genomic right end on `+` and the genomic left end on `-`. The tokenizer and encoding must match the supplied checkpoint.

`--min-cpgs` and `alpha_values` use called CpG cytosines within the selected interval. Offset regions may contain additional reference CpGs without a supplied call. The default `--mhapx-uncalled-cpgs unmarked` retains their reference `C` without a methylation mark; `reject` fails on such input. Rows and manifests record the number of uncalled CpGs.

To encode the complete CpG span without a terminal segment, use `--mhapx-window cpg-span`. This runs from the first CpG C through the last CpG G and records `terminal_context_available: false`.

## Explicit fragment bounds

Alternatively, supply `--mhapx-bounds fragment_bounds.tsv`. The tab-separated sidecar requires `source_line,chrom,start,end`, with zero-based half-open fragment coordinates. `source_line` is the physical line number in the decompressed input, including skipped comment lines. The sidecar must match every data row in increasing order, and each interval must enclose all called CpGs. This option replaces `--mhapx-window`.

By default, sidecar intervals containing extra uncalled CpGs are rejected. `--mhapx-uncalled-cpgs unmarked` explicitly allows them.

## Synthetic input example

```bash
python ctdna-bert build-dataset \
  --mhapx examples/mhapx/records.mhapx --reference-fasta examples/mhapx/reference.fa \
  --mhapx-coordinates one-based-inclusive \
  --sample-id example --output-dir outputs/mhapx_example
```

The two synthetic source rows expand to five encoded observations. `records_v2.mhapx` exercises ten- and eleven-column boundary-annotation layouts using the same reference. `examples/mhapx/bounds.tsv` provides matching optional fragment bounds. Plain and compressed files follow the same parsing rules.

`--limit` caps expanded observations. `--blacklist-bed`, token budgets and writer options remain available. MAPQ, mate filters and non-CpG-call filters require their original BAM information and are not inferred from annotation columns. Input files are read without replacement, and existing dataset outputs are protected.
