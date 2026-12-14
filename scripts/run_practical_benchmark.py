#!/usr/bin/env python3
"""Run an explicitly selected Practical Track model benchmark; no training or upload."""
import argparse, json
from pathlib import Path
from aurora.practical_benchmark import run_practical_benchmark

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks",type=Path,required=True)
    parser.add_argument("--model",required=True,help="Hugging Face model ID or local directory")
    parser.add_argument("--revision")
    parser.add_argument("--adapter",help="Optional PEFT adapter ID or local directory")
    parser.add_argument("--max-new-tokens",type=int,default=128)
    parser.add_argument("--predictions",type=Path,default=Path("reports/practical-predictions.jsonl"))
    parser.add_argument("--report",type=Path,default=Path("reports/practical-benchmark.json"))
    args=parser.parse_args()
    try:
        report=run_practical_benchmark(args.tasks,args.model,args.predictions,args.report,
            revision=args.revision,adapter_id=args.adapter,max_new_tokens=args.max_new_tokens)
    except (OSError,ValueError,RuntimeError) as exc:
        raise SystemExit(f"Practical benchmark blocked: {exc}") from exc
    print(json.dumps({"status":report["status"],"model":report["model"],"task_count":report["task_count"],
      "overall":report["evaluation"]["overall"],"predictions":str(args.predictions),"report":str(args.report),
      "training_authorized":False,"weights_modified":False,"uploaded":False},indent=2))
    return 0
if __name__=="__main__": raise SystemExit(main())
