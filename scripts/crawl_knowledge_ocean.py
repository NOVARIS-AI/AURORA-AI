"""Crawl explicitly allowlisted websites into AURORA's raw Knowledge Ocean staging area."""
import argparse

from aurora.ocean_crawler import OceanCrawlError, crawl_knowledge_ocean


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", required=True, help="UTF-8 text file with one seed URL per line")
    parser.add_argument("--allow-domain", action="append", required=True, help="Allowed host, e.g. example.org; repeat for each host")
    parser.add_argument("--output-dir", default="data/knowledge-ocean/raw")
    parser.add_argument("--max-pages", type=int, default=20)
    parser.add_argument("--max-depth", type=int, default=1)
    parser.add_argument("--delay-seconds", type=float, default=2.0)
    parser.add_argument("--max-page-bytes", type=int, default=1_000_000)
    args = parser.parse_args()
    try:
        seeds = [line.strip() for line in open(args.seeds, encoding="utf-8") if line.strip() and not line.lstrip().startswith("#")]
        report = crawl_knowledge_ocean(
            seeds, args.allow_domain, args.output_dir,
            max_pages=args.max_pages, max_depth=args.max_depth,
            delay_seconds=args.delay_seconds, max_page_bytes=args.max_page_bytes,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Pages staged: {report['document_count']}")
    print(f"Pages skipped: {report['skipped_count']}")
    print(f"Raw corpus: {report['raw_corpus_path']}")
    print("Status: raw_pending_aaia — nothing was approved, registered for training, or learned by AURORA.")


if __name__ == "__main__":
    main()
