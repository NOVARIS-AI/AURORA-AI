"""Run bounded streaming intake for AURORA's frontier capability corpus."""
from __future__ import annotations
import argparse
from aurora.frontier_corpus_stream import stream_frontier_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/frontier-capability-corpus.json")
    parser.add_argument("--output-dir", default="data/frontier-corpus-stream")
    parser.add_argument("--max-rows-per-source", type=int, default=100)
    parser.add_argument("--max-sources", type=int, default=100)
    parser.add_argument("--max-total-rows", type=int, default=10000)
    args = parser.parse_args()
    report = stream_frontier_corpus(
        args.config, args.output_dir,
        max_rows_per_source=args.max_rows_per_source,
        max_sources=args.max_sources,
        max_total_rows=args.max_total_rows,
    )
    print(f"Sources staged: {report['sources_staged']}/{report['sources_attempted']}")
    print(f"Rows staged: {report['rows_staged']}/{report['row_limit']}")
    print(f"Capability families: {len(report['coverage']['families_covered'])}")
    print(f"Modalities: {', '.join(report['coverage']['modalities_covered'])}")
    print(f"Report: {args.output_dir}/report.json")


if __name__ == "__main__":
    main()
