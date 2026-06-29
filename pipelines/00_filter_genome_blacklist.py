#!/usr/bin/env python3
from ctdna_bert.pipelines.runner import main_for_pipeline


if __name__ == "__main__":
    main_for_pipeline("00_filter_genome_blacklist")

