# Controlled BAM mixtures

## Entrypoints

```bash
python pipelines/00_mix_bams.py --help
python ctdna-bert mix-bams --help
bash scripts/downSampleBamMix_target_total_3KMreads.sh --help
```

The shell interface accepts `PREFIX REPLICATES OUTPUT_DIR RATIO1 BAM1 RATIO2 BAM2 ...` followed by optional long options. It delegates to the same Python implementation as `python ctdna-bert mix-bams`. Set `PYTHON=/path/to/python` for the wrapper if `python3` is older than 3.9. Set `SAMTOOLS` or use `--samtools` to select the external executable. At least two named sources are required; a source may have proportion zero.

## Sampling and counting

The default expected budget is 30,000,000 eligible alignment records. Source proportions must be finite, within [0, 1] and sum to one within 1e-6. Accepted proportions are normalized for allocation. A stable largest-remainder allocation ensures the integer source budgets sum to the requested expected total, including at small totals.

For source i, the sampling fraction is its integer budget divided by the eligible count in its input BAM. If a budget exceeds available data, a dry run displays the shortage and execution fails before generating output. No oversampling or silent reduction of the budget occurs. A zero-weight empty input is allowed, provided its BAM header and reference dictionary are valid.

The default mask is `-F 4`, so the denominator includes mapped primary, secondary, supplementary, duplicate and QC-failed records. Counting and sampling use the same mask. To retain only primary mapped alignments, pass `--exclude-flags 0x904`. Further exclusion flags can be combined, but unmapped records must remain excluded. No mapping-quality threshold or duplicate removal is applied implicitly.

Samtools samples by template name, so mates share the sampling decision. Filtering can still remove an unmapped or otherwise excluded mate. This is Bernoulli subsampling, not exact-size sampling. The target total and composition are expectations; actual source counts and fractions are recorded for every replicate. Very small positive source budgets can yield zero observations. A completely empty realized mixture fails. A pair normally contributes two alignment records; none of these counts represents unique molecules or a biological tumour fraction.

Technical sampling replicates can overlap and are not independent biological replicates. Replicate/source seeds are distinct and follow `base_seed + (replicate - 1) * source_count + source_index`, with source indices starting at zero. Source ordering therefore matters. Runs using the same inputs, order, samtools version, mask and seeds reproduce the selected alignment records. BAM bytes need not match because merged program/read-group header IDs may be adjusted by samtools. If inputs were previously subsampled, choose new seeds to avoid correlated re-sampling.

Input files should represent the intended separate libraries. Duplicate paths, symlink aliases and hard-link aliases are rejected. This does not detect shared patients, duplicate read content or shared original libraries. Do not distribute mixtures or overlapping source libraries across training and test sets. Reused query names across libraries remain unchanged; consumers that pair records by name must also distinguish read groups. Existing methylation tags are preserved by the BAM operations.

## Validation and resource use

Planning checks BAM integrity with `quickcheck`, reads headers and scans eligible counts without requiring input indexes. All sources must have identical ordered reference names and lengths. Conflicting M5 checksums, where present in both headers, are rejected. This does not establish identical reference FASTA contents when checksum metadata is absent.

All source inputs are validated, including zero-weight inputs. Each sampled nonzero source is coordinate-sorted before merging. The final BAM is checked, its count is reconciled against source counts, and a BAI index is built. BAI is suitable for the project's human reference; references with contigs exceeding the BAI limit need a future CSI option. Input file size, modification time, device/inode and header SHA-256 are recorded and checked for changes during a run. These metadata are not full input-content checksums.

`--threads` is the total thread budget for each sequential command; the code passes one fewer additional thread to samtools. `--sort-memory` is memory per sort thread and defaults to 256M. Allow scratch space for sampled BAMs, sorted source BAMs and the merged output. Temporary data use a unique directory inside the output directory, so publication stays on the same filesystem. Runs are sequential across sources and replicates to keep resources predictable.

## Outputs and failures

For `--prefix example --replicates 2`, each replicate produces:

- `example_1.bam`
- `example_1.bam.bai`
- `example_1.manifest.json`

The manifest contains the software version, samtools version, command argument arrays, input metadata, requested and realized counts/proportions, seeds and UTC timestamps. A completed manifest is the completion marker. No output or alternate BAI/CSI path may already exist. Choose a new prefix/directory for a new run; existing results are never overwritten.

A per-prefix lock prevents simultaneous writers. Successful processing publishes staged files without replacement and writes the manifest last. An exception during publication removes the files published by that attempt. A normal failure records `PREFIX_N.failed.UNIQUE.json` and cleans temporary data; earlier completed replicates remain available. Interruptions release normal locks and temporary directories when Python can clean up. A forced kill or machine crash may leave a stale lock or partial files. Check the PID, data and manifests before removing such files manually. There is no automatic resume that silently accepts existing outputs.

With real input arguments, `--dry-run` scans and validates inputs but creates no BAM output or output-directory lock. It still needs samtools and can take time for large inputs. `--emit-manifest plan.json` writes a new dry-run plan; existing files are protected. Without input arguments, `--dry-run` only prints an explicitly unvalidated input template.

## Slurm

Activate an environment containing Python >=3.9 and samtools >=1.15, then submit from the repository root on the intended cluster:

```bash
sbatch --partition=fat slurm/mix_bams.sbatch \
  tumor10 3 outputs/mixtures 0.10 tumor.bam 0.90 background.bam
```

Adjust partition, memory and time for the site and data size. The template requests one task and eight CPUs, and forwards the allocated CPU count. Logs go to `ctdna_mixbam.JOBID.out/.err` in the submission directory. Use absolute inputs/outputs or submit from the checkout; `CTDNA_BERT_ROOT` can override the checkout location. The template uses the selected Python runtime and its existing dependencies.

## Command reference

Samtools behavior is described in the official [view](https://www.htslib.org/doc/samtools-view.html), [merge](https://www.htslib.org/doc/samtools-merge.html), [sort](https://www.htslib.org/doc/samtools-sort.html) and [index](https://www.htslib.org/doc/samtools-index.html) manuals.
