"""Prepare approved frontier text records for AURORA's existing trainer."""
import argparse
from aurora.frontier_training_data import prepare_approved_frontier_text

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--staged-root", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    print(prepare_approved_frontier_text(args.manifest, args.staged_root, args.output_root))

if __name__ == "__main__":
    main()
