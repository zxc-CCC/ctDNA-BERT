# Human/mouse read separation

`ctdna-bert separate-species` contains a local implementation for human-graft/mouse-host PDX and CDX libraries. It accepts separate BAM alignments of the same sequencing reads to the two reference genomes. FASTQ alignment is performed before this command. Install the `bio` or `all` extra; this workflow requires pysam >=0.23.3 and does not require a separate species-classification executable.

```bash
ctdna-bert separate-species \
  --human-bam sample_human.bam --mouse-bam sample_mouse.bam \
  --human-reference references/human.fa --mouse-reference references/mouse.fa \
  --bisulfite --mm-threshold 4 --unmapped-penalty 8 \
  --output-dir outputs/sample_species --write-decisions
```

The equivalent source command is `python pipelines/00_separate_species.py`. `--dry-run` prints parameters without inspecting inputs or executing separation.

## Alignment evidence and decisions

Inputs are sorted lexically by query name on disk and compared as a stream. Memory use does not grow with the number of templates. Query names must identify the same templates across the two BAMs. Use one source library per run or names that are unique across libraries. Multiple primary alignments for one query name and mate are rejected rather than silently choosing one. Paired and single-end libraries are supported; inconsistent mate flags are rejected.

Secondary, supplementary and unmapped records do not provide mapped evidence. `--min-mapq` can exclude low-MAPQ primary alignments. Duplicate and QC-fail flags are not additional exclusion criteria. Methylation tags are preserved on retained primary mapped records.

For each eligible mapped mate, the alignment score is `NM + inserted bases + soft-clipped bases`. NM already includes indels; insertion length is an additional penalty in this score. Missing, unmapped or MAPQ-excluded mates receive `--unmapped-penalty`. Paired-end genome scores sum both mates; single-end scores use one read.

The human cutoff is exclusive. When both genomes have mapped evidence, every human mate score, including missing-mate penalties, must be below `--mm-threshold`. Passing templates are assigned to the genome with the lower mate-score sum. Equal sums are ambiguous. When only human alignments remain, at least one mapped human mate must pass the cutoff. Mouse-only alignments are assigned to mouse. Templates with no eligible mapped evidence are recorded as unmapped. Ambiguous and quality-rejected templates are excluded from both output BAMs.

At least one query name must occur in both inputs by default, including records marked unmapped. `--allow-disjoint-names` explicitly disables this input-pairing check. Matching names alone do not establish that two BAMs represent the same source library.

## Reference and bisulfite modes

By default, mapped records require a nonnegative integer `NM` tag. Missing NM tags cause an error; they are not treated as zero.

To recalculate NM, provide both matching indexed FASTAs and `--recalculate-nm`. `--bisulfite` also recalculates NM and ignores C-to-T differences for `XG:Z:CT` and G-to-A differences for `XG:Z:GA`. These tags describe the alignment context; the comparison uses the BAM's stored alignment-oriented sequence without an additional strand reversal. Other substitutions and indels remain penalized. Missing or unsupported XG tags cause an error in bisulfite mode. Recalculation affects the decision score and leaves the source NM/XM tags unchanged.

```bash
ctdna-bert separate-species \
  --human-bam sample_human.bam --mouse-bam sample_mouse.bam \
  --human-reference references/human.fa --mouse-reference references/mouse.fa \
  --bisulfite --output-dir outputs/sample_species_bs
```

FASTA `.fai` indexes must already exist. BAM sequence names and lengths must agree with the supplied FASTA. `--human-assembly` and `--mouse-assembly` record explicit assembly identifiers; no assembly is inferred from filenames or contig names. Inputs and their indexes are not rewritten.

## Outputs and counts

The new output directory contains `human.bam`, `mouse.bam`, their indexes and `run_manifest.json`. BAMs are coordinate sorted. `--index-format csi` supports references beyond the BAI contig limit. Optional `decisions.tsv.gz` records each query name, both genome scores, the classification and reason. Sorting uses `--sort-memory` per thread and temporary disk space in the output directory.

The manifest records software versions, options, reference metadata, input file identities, BAM-header hashes, output BAM hashes and completion status. Input identities use file metadata and BAM-header hashes rather than full BAM/FASTA content hashes. Input file identities are checked again before successful completion. Failed runs retain a manifest marked `failed`; use outputs only from a completed run. Existing result directories are protected.

Classification counts use query-name groups in the union of both inputs. BAM counts use alignment records. The human retained fraction is retained human alignment records divided by mapped primary records in the human input; the mouse fraction uses the corresponding mouse denominator. These fractions describe read retention, not biological tumour fractions.

Pass `human.bam` to `ctdna-bert build-dataset` with the matching human FASTA.
