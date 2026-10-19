# Trained BPE tokenizer

The base BPE vocabulary has 4096 entries; MG and GM have IDs 4096 and 4097, giving 4098 total entries. Control IDs are UNK=0, CLS=1, SEP=2, PAD=3 and MASK=4.

The tokenizer files define token IDs and special-token metadata. The MLM `tokenizer` masking policy uses that metadata; `controls-only` masks control tokens exclusively.

`methylation/subword.py` loads the local files, retains the paired terminal segment and computes a semantic tokenizer fingerprint. Checkpoint registration and inference compare that identity. No tokenizer is trained or downloaded during scoring.
