"""Run an explicit local evaluation of an AURORA-native checkpoint."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from aurora.local_benchmark import evaluate_native_checkpoint
from aurora.benchmark_evidence import validate_benchmark_evidence

def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--data",required=True,help="Separate held-out UTF-8 evaluation text")
    parser.add_argument("--dataset-id",required=True)
    parser.add_argument("--evaluation-permission",required=True,help="Documented basis allowing this local evaluation")
    parser.add_argument("--dataset-split",default="test")
    parser.add_argument("--contamination-review",choices=("passed","reviewed_with_risk","not_reviewed"),default="not_reviewed")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--max-tokens",type=int,default=100000)
    parser.add_argument("--output",default="reports/local-benchmark-evidence.json")
    args=parser.parse_args()
    evidence=evaluate_native_checkpoint(args.checkpoint,args.data,args.dataset_id,args.evaluation_permission,
        args.device,args.dataset_split,args.contamination_review,args.max_tokens)
    suites=json.loads(Path("configs/aurora-benchmark-suites.json").read_text(encoding="utf-8"))
    evidence_validation=validate_benchmark_evidence(evidence,suites)
    output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps({"results":[evidence]},indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(f"Evaluated {evidence['test_count']} tokens; perplexity={evidence['metrics']['perplexity']:.4f}")
    print(f"Evidence comparable: {evidence_validation['comparable']} (contamination review: {args.contamination_review})")
    print(f"Evidence: {output}")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
