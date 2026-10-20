# Distribution files

Source installation works directly from a checkout and does not require `dist/`:

```bash
python -m pip install -e '.[all]'
```

Build outputs are excluded from source control. [Installation and packaging](../docs/INSTALLATION.md) describes how to create the following files for version 0.2.10:

| File | Contents |
| --- | --- |
| `dist/pip/ctdna_bert-0.2.10-py3-none-any.whl` | Installable Python package, tokenizer, architecture template, MIT license and citation metadata |
| `dist/pip/ctdna_bert-0.2.10.tar.gz` | Source distribution, documentation, tests and synthetic examples |
| `dist/conda/noarch/ctdna-bert-0.2.10-py_0.conda` | Core Conda package |
| `dist/conda/noarch/ctdna-bert-full-0.2.10-0.conda` | Conda dependency bundle for the complete workflow |

Publish wheel and Conda archives as release assets separately from the tracked source. The Conda channel also requires the generated `repodata.json` indexes. `SHA256SUMS` records artifact checksums. Trained model weights and participant-level datasets are excluded.

The source tag `v0.2.10` identifies the corresponding source revision. A source-only snapshot can be produced from that tag:

```bash
git archive --format=tar.gz --prefix=ctDNA-BERT-0.2.10/ \
  --output=../ctDNA-BERT-0.2.10-source.tar.gz v0.2.10
```

`CITATION.cff` records the software title, version, contributor name and license. Add `repository-code` and `doi` only after the corresponding repository and archive identifiers have been assigned. Keep the citation version and source tag consistent with package metadata.
