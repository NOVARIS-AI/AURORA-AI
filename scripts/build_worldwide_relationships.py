#!/usr/bin/env python3
"""Build a conservative evidence-labelled concept relationship graph."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from aurora.worldwide_relationships import build_relationship_graph,load_jsonl


def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",action="append",required=True,help="JSONL input; repeat for each source")
    p.add_argument("--output",default="data/knowledge-ocean/links/worldwide-relationships.json")
    a=p.parse_args()
    rows=load_jsonl(a.input)
    graph=build_relationship_graph(rows)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(graph,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"output":str(out),**graph["summary"],"limits":graph["limits"]},indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
