# MHAPX input workflow

`ctdna-bert build-mhapx` reads tab-separated `.mhapx` and gzip/BGZF-compressed `.mhapx.gz` files. The same input is available through `ctdna-bert build-dataset --mhapx ...`. A matching indexed FASTA and an explicit CpG coordinate convention are required.

Install the current source from the repository root with `python -m pip install '.[bio,data]'` to use the input support described here.

## Columns and counts

The first six columns are chromosome, first CpG cytosine position, last CpG cytosine position, binary methylation haplotype, count and strand. Both first and last CpG positions are inclusive. Select `--mhapx-coordinates one-based-inclusive` or `zero-based-inclusive`; these are CpG-site coordinates, not BED fragment bounds. Every anchor and the number of CpGs are checked against the supplied reference. A mismatch fails with an assembly/coordinate diagnostic.

Columns 7 and 8 are `left_offset` and `right_offset`: the distances from the record boundaries to the first and last called CpG. They extend the reference window outward:

```text
fragment_start = column 2 - column 7      (inclusive)
fragment_end   = column 3 + column 8      (inclusive)
```

The same rule applies on both strands, and every CpG call lies inside the resulting interval. For example, `chr1 10497 10579 1111111 1 - 1 9 PE_SINGLETON E/E` selects the one-based inclusive reference interval **10496–10588** and retains all seven calls. Arrow coordinates are zero-based half-open, so the output has `start=10495, end=10588`. Six-column input is accepted with `--mhapx-window cpg-span` or an explicit bounds sidecar.

## Format versions and annotation columns

| Columns | Layout | Column 9 | Column 10 | Column 11 |
| --- | --- | --- | --- | --- |
| 6 | mHap | — | — | — |
| 8 | offsets only | — | — | — |
| 9 | mHapX v1.x, non-RRBS | `record_status` | — | — |
| 10 | mHapX v1.x, RRBS | `record_status` | `end_status` | — |
| 10 | mHapX v2, non-RRBS | `record_status` | `boundary_provenance` | — |
| 11 | mHapX v2, RRBS | `record_status` | `boundary_provenance` | `end_status` |

A ten-column record is read as v2 when column 10 contains a pair from the `P`/`I`/`U` alphabet (for example `P/I`), or as v1.x when it contains an `E`/`N`/`NA` pair (for example `E/N`). An eleven-column record requires v2 provenance in column 10 and stores the RRBS end status from column 11. Detection is per record, so a file may contain both ten-column and eleven-column v2 records. `record_status` must be one of `PE_MERGED_OVERLAP`, `PE_MERGED_NOGAP`, `PE_SPLIT_GAP`, `PE_SINGLETON` or `SE`. Unknown annotation values fail rather than being guessed.

These columns are written to each row as `mhapx_layout`, `mhapx_record_status`, `mhapx_boundary_provenance` and `mhapx_end_status`, with an empty string when the input does not provide them. They remain metadata and do not enter the model input.

- `boundary_provenance` stores a left/right pair: `P` for an alignment-inferred outer boundary, `I` for a read-limited boundary and `U` for an uncertain boundary. The pair is retained as supplied.
- `end_status` stores a left/right enzyme-site annotation: `E` for detected, `N` for not detected and `NA` when unspecified.

The terminal segment uses the 3′ end of the oriented window: the genomic right end for `+` records and the genomic left end for `-` records.

Each row's count is expanded into that many observations using a streaming iterator. Tokenization is performed once per source row. IDs such as `sample_A:mhapx:42:3` identify the third expanded observation from physical input line 42; they are synthetic identifiers, not recovered read names. Original counts, source lines, offsets and emission/filter counts remain recorded. These units are MHAPX observations, including any split/merged record conventions used by the converter; they are not asserted to be distinct original molecules or BAM mates.

Only called `0` and `1` methylation states are accepted. Unknown calls are not silently changed to unmethylated calls. MAPQ, read1 selection and non-CpG filters cannot be recovered from unspecified extension columns; apply those at the original conversion stage. Sample labels and partition identities are explicit inputs and are not inferred from directory names such as `CLS` or `MLM`.

## Reference reconstruction with column offsets

```bash
ctdna-bert build-mhapx \
  --mhapx sample_A.mhapx.gz --reference-fasta reference.fa \
  --mhapx-coordinates one-based-inclusive --sample-id sample_A \
  --output-dir outputs/sample_A_mhapx
```

This default mode validates the entire haplotype against the reference, assigns its methylation calls in genomic order, and reconstructs the offset interval. The interval encloses the called CpG span, so all calls are retained. `alpha_values` and `--min-cpgs` use the called CpG cytosines, including a called CpG cytosine at the right edge whose G is outside the interval (`column 8 = 0`).

The offset regions can contain reference CpGs without a supplied methylation call. `--mhapx-uncalled-cpgs unmarked`, the default for column offsets, keeps these positions as the reference `C` without a methylation mark. In the token string an unmarked `C` is indistinguishable from an unmethylated call. Each row records `uncalled_cpg_count`, and the manifest records `records_with_uncalled_cpgs`. Use `--mhapx-uncalled-cpgs reject` to fail on such records instead.

The selected reference sequence and its terminal six positions enter the existing body/terminal encoder. Methylation is attached before strand-dependent reversal. Rows and the manifest record `column_offset_window` and `terminal_context_available: true`. This reconstructs the specified reference window, not the observed read bases or read identifiers. Choose a checkpoint validated for this input representation.

To use the complete CpG span without a terminal segment, add `--mhapx-window cpg-span`. That mode runs from the first CpG C through the last CpG G and records `cpg_span_without_terminal` with `terminal_context_available: false`.

## Paired input with actual fragment bounds

As an alternative to column offsets, supply a tab-separated sidecar with `source_line,chrom,start,end`. Here `start,end` are actual fragment boundaries in zero-based half-open coordinates. `source_line` is the physical line number in the decompressed MHAPX file, including skipped comment lines. Rows must be strictly increasing and match every input data line. Use boundaries from the original conversion records. Do not combine `--mhapx-bounds` and `--mhapx-window`.

```text
source_line	chrom	start	end
2	chrSynthetic	2	18
3	chrSynthetic	2	18
```

```bash
ctdna-bert build-mhapx \
  --mhapx sample_A.mhapx.gz --reference-fasta reference.fa \
  --mhapx-coordinates one-based-inclusive --mhapx-bounds fragment_bounds.tsv \
  --sample-id sample_A --group class_A --label-map labels.json \
  --output-dir outputs/sample_A_paired
```

This mode uses the full supplied interval, attaches the CpG calls before strand-dependent reversal, and constructs the existing body/terminal pair. By default, a bounds interval containing additional uncalled CpGs is rejected; `--mhapx-uncalled-cpgs unmarked` keeps them as reference `C` instead. The manifest records `fragment_bounds` and `terminal_context_available: true`.

The resulting Arrow file can enter the existing pretraining, fine-tuning, explicit-checkpoint scoring and sample-aggregation interfaces. Preserve patient and source-library partitions before training or mixture construction.

## Small local example

The files in `examples/mhapx/` are synthetic and do not represent hg19 or study data:

```bash
ctdna-bert build-mhapx \
  --mhapx examples/mhapx/records.mhapx --reference-fasta examples/mhapx/reference.fa \
  --mhapx-coordinates one-based-inclusive \
  --sample-id example --output-dir outputs/mhapx_example
```

The two source rows expand to five observations. To exercise v2 detection, replace `records.mhapx` with `records_v2.mhapx`; it contains one ten-column record and one eleven-column record using the same synthetic reference. Both plain and gzip-compressed inputs use the same detection rules. Add `--mhapx-bounds examples/mhapx/bounds.tsv` for the alternative full-fragment example. `--limit` caps expanded observations, not compressed source rows. `--min-cpgs`, `--blacklist-bed`, token budgets and Arrow/HuggingFace writers remain available. A dry run with supplied input validates and traverses it; use `--limit 100 --dry-run` for a small inspection of a large file. BAM/FASTA inputs are not rewritten and existing dataset outputs are protected.
