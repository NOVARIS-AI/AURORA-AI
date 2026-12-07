"""Compare discovered Hugging Face model metadata with AURORA's target."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from aurora.hf_architecture_evaluation import build_architecture_evaluation, write_architecture_evaluation

def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discovery",default="reports/huggingface-model-discovery.json")
    parser.add_argument("--target",default="configs/aurora-hf-architecture-target.json")
    parser.add_argument("--output",default="reports/huggingface-architecture-evaluation.json")
    args=parser.parse_args()
    report=build_architecture_evaluation(args.discovery,args.target)
    write_architecture_evaluation(report,args.output)
    print(json.dumps({"report":str(Path(args.output)),"candidate_count":report["candidate_count"],
        "summary":report["summary"],"execution_and_approval":report["execution_and_approval"]},indent=2))
    return 0
if __name__=="__main__":
    raise SystemExit(main())
