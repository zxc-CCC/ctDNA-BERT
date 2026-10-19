#!/usr/bin/env python3
from _bootstrap import add_source_root

if __name__ == '__main__':
    add_source_root()
    from ctdna_bert.inference.registration import main
    main()
