# Remote Provenance

The main remote sources were collected from:

- `/data_center_03/project/SR/zhangxuchao/SY_all/T-MethBERT/code`: tokenizer, dataset construction, MLM training, SimCSE/contrastive MLM, RRBS classification, PDX/CDX fine-tuning and inference scripts.
- `/data_center_02/project/SR/zhangxuchao`: RRBS liver blood analyses, WGBS/RRBS benchmarks, final-sample inference, PDX/CDX and FFPE workflows, CelFEER comparator scripts, mHap/DMR/ATAC analysis code.
- `/data01/project/SR/zhangxuchao`: recent Stage I, binary classification, attention, WGBS benchmark and `dmr_ctdna_bert` DISMIR/PDX analysis package.

BIOMFM paths were removed from manifests and local raw archive after the user clarified that BIOMFM belongs to another project.

The most useful manifest files are:

- `archive/manifests/tmethbert_code_all.tsv`
- `archive/manifests/tmethbert_code_skipped_over_50mb.tsv`
- `archive/manifests/data01_all_code_like.tsv`
- `archive/manifests/data01_not_downloaded_large_or_data_like.tsv`
- `archive/manifests/not_downloaded_large_or_data_like.tsv`

The GitHub main repository does not include the local raw archive. It keeps formalized pipeline entrypoints, refactored package code and provenance notes. Local raw snapshots and manifests are offline release-preparation materials, not part of the main repository.

The genome-blacklist logic was recovered from the original T-MethBERT scripts under `/data_center_03/project/SR/zhangxuchao/SY_all/T-MethBERT/code/black_list*.sh`. Those scripts reference `hg19-blacklist.v2.bed.gz`, whose restore path is recorded in `resources/reference/README.md`.

Large data and model artifacts remain on the server and should be fetched only through a deliberate data-release step.
