# Reference inputs

Supply the same assembly FASTA and contig naming used to align each BAM. Bismark input requires XM methylation tags. Pass a versioned blacklist BED through `--blacklist-bed`; a gzipped BED is supported. BED and BAM intervals are zero-based and half-open.

Reference sequence files and generated indexes are supplied through explicit local paths.
