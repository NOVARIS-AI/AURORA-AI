"""Validate externally collected benchmark records; performs no model execution."""
from __future__ import annotations
import argparse
from aurora.benchmark_evidence import _load, build_benchmark_report, write_benchmark_report

def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence",default="reports/benchmark-evidence-input.json")
    parser.add_argument("--suites",default="configs/aurora-benchmark-suites.json")
    parser.add_argument("--output",default="reports/aurora-benchmark-evidence-report.json")
    args=parser.parse_args()
    report=build_benchmark_report(args.evidence,args.suites)
    write_benchmark_report(report,args.output)
    print(f"Validated {report['result_count']} benchmark evidence record(s): {args.output}")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
