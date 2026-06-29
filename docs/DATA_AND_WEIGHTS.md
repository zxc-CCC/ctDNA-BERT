# Data And Weights Manifest

Large artifacts are not stored in this Git-ready code package.

## Not Downloaded By Design

- Model checkpoints and `MLM_model` folders.
- BAM/BAI/CRAM and raw sequencing files.
- Arrow/HuggingFace datasets with read-level predictions.
- Multi-GB/TB CSV/TXT read-level intermediates.
- Large comparator outputs.
- Reference BED files such as `hg19-blacklist.v2.bed.gz` unless a final release policy explicitly vendors them.

## Where To Look

Large artifact manifests are maintained as local release-preparation materials and are intentionally excluded from the GitHub main repository. Public releases should provide curated data/weight accession records rather than raw server manifests.

## Reference Restore Targets

- Genome blacklist: `resources/reference/hg19-blacklist.v2.bed.gz`
- Original server path: `/data_center_03/project/SR/zhangxuchao/SY_all/T-MethBERT/blacklist/hg19-blacklist.v2.bed.gz`

The filtering code and pipeline entrypoint are included in source control; the reference BED itself is treated as a restorable resource.
