#!/usr/bin/env python3
"""Build an exact-hash, CC0-only Wikidata text corpus from a Knowledge Ocean snapshot."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from aurora.cc0_wikidata_corpus import build_cc0_wikidata_corpus

def main()->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True)
    p.add_argument("--output-root",required=True)
    p.add_argument("--minimum-samples",type=int,default=12)
    a=p.parse_args()
    report=build_cc0_wikidata_corpus(a.input,a.output_root,minimum_samples=a.minimum_samples)
    print(json.dumps(report,indent=2))
    return 0

if __name__=="__main__":raise SystemExit(main())
