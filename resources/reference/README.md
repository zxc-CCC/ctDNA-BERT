# Reference Resources

This directory records small, versioned reference resources required by the
publication pipeline. The original remote preprocessing scripts referenced:

```text
/data_center_03/project/SR/project_user/SY_all/T-MethBERT/blacklist/hg19-blacklist.v2.bed.gz
```

The file is intentionally represented as a restore target rather than copied
automatically during source cleanup. The blacklist filtering implementation is
in `src/ctdna_bert/genomics/blacklist.py`, and the pipeline entrypoint is
`pipelines/00_filter_genome_blacklist.py`.

