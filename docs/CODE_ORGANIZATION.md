# Code Organization

The package separates original provenance from refactored publication interfaces.

## Refactored Package

- `src/ctdna_bert/config.py`: environment config loader.
- `src/ctdna_bert/methylation/tokens.py`: read-level methylation-aware tokenization.
- `src/ctdna_bert/readprep/`: BAM/CSV-to-Arrow dataset construction.
  - `schema.py`: normalized methylated-read records and legacy CSV row adapters.
  - `cigar.py`: CIGAR parsing and query-tag projection onto reference coordinates.
  - `bismark.py`: Bismark XM tag extraction from BAM alignments.
  - `features.py`: ctDNA-BERT model feature encoding.
  - `arrow.py`: Arrow IPC and HuggingFace `save_to_disk` writers with manifests.
  - `builders.py` and `cli.py`: pipeline orchestration used by `pipelines/00_build_read_dataset.py`.
- `src/ctdna_bert/bam/mixing.py`: BAM mixture sampling-plan calculations.
- `src/ctdna_bert/genomics/intervals.py`: BED overlap index used by DMR/DISMIR filtering.
- `src/ctdna_bert/genomics/blacklist.py`: gzipped BED loader and read-level genome blacklist exclusion logic.
- `src/ctdna_bert/models/architecture.py`: BERT-stage configuration for MLM, tissue fine-tuning and PDX/CDX calibration.
- `src/ctdna_bert/models/native/`: in-repository ctDNA-BERT implementation, including topology validation, methylation MLM masking, multimodal embeddings, relative-position attention, encoder blocks, MLM head and read classifier.
- `src/ctdna_bert/pipelines/registry.py`: publication pipeline registry linking new entrypoints to legacy source scripts.

## Native Model Submodules

- `configuration.py`: topology dataclasses, validation and parameter-count estimates.
- `components.py`: inspectable `NATIVE_MODEL_COMPONENTS` blueprint.
- `masking.py`: NumPy masking collator for methylation-aware MLM.
- `embeddings.py`: token, position, methylation, fragment and channel embeddings.
- `attention.py`: self-attention plus relative-position bias.
- `encoder.py`: residual Transformer blocks and encoder stack.
- `heads.py`: pooler, MLM head and read-classification head.
- `losses.py`: MLM/read-label loss composition.
- `initialization.py`: BERT-style initializer.
- `modeling.py`: `CtdnaBertModel` and `CtdnaBertForPreTraining`.
- `torch_utils.py`: optional PyTorch import boundary.
- `torch_native.py`: compatibility facade for older imports.

## Stable Entrypoints

- `pipelines/00_filter_genome_blacklist.py`
- `pipelines/00_build_read_dataset.py`
- `pipelines/01_pretrain_mlm.py`
- `pipelines/02_finetune_tissue.py`
- `pipelines/03_calibrate_pdx_cdx.py`
- `pipelines/04_infer_reads.py`
- `pipelines/05_aggregate_samples.py`
- `pipelines/06_run_stage_i.py`
- `pipelines/07_benchmark_mixtures.py`
- `pipelines/08_interpret_attention.py`

Most entrypoints currently emit resolved execution manifests and guard heavy execution. `pipelines/00_build_read_dataset.py` additionally contains an executable BAM/CSV-to-Arrow builder for Bismark XM-tagged BAMs or prepared read tables. The legacy scripts listed in each registry entry preserve the original implementation provenance in the local archive.

## Main Repository Scope

The GitHub main repository contains formal engineering code and publication-facing documentation only. Local raw remote snapshots, large-artifact manifests and exploratory legacy dumps are intentionally excluded from the main repository.

## Reference Resources

- `resources/reference/README.md` records the `hg19-blacklist.v2.bed.gz` source path used by the original T-MethBERT blacklist scripts.
- `configs/pipelines/publication_pipeline.json` exposes the blacklist resource under `reference_resources.genome_blacklist`.

## Environments

- Training: `configs/environments/ctdna_training.json`, remote conda env `ctdna_training`.
- Analysis: `configs/environments/ctdna_analysis.json`, remote conda env `ctdna_analysis`.
