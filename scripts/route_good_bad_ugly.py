#!/usr/bin/env python3
"""Route AURORA text triage records into Good, Bad and Ugly shelves."""
import argparse,json
from aurora.good_bad_ugly import route_text_shelves
def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument("--input",required=True)
 p.add_argument("--output-dir",default="data/knowledge-ocean/shelves"); a=p.parse_args()
 print(json.dumps(route_text_shelves(a.input,a.output_dir),indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())
