# AURORA dataset split integrity

Before a training run, `aurora/dataset_splits.py` requires every AAIA-approved intake sample to appear exactly once in an explicit `train`, `validation`, or `test` assignment. Blocked or merely staged-but-not-approved records cannot enter. All three splits must be non-empty.

The validator isolates entire `source_id` groups: one source cannot contribute samples to multiple splits. This is stricter than row-level random splitting and reduces leakage from duplicate or related documents. The source ID must identify the real provenance group, not an arbitrary per-file label.

This check does not establish copyright, licence, privacy or truth; AAIA evidence is still required. It also does not begin training. A future dataset runner must verify artifact hashes again at read time and retain the exact split report alongside every experiment.
