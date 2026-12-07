# AURORA second unified corpus slice

This run stages a second, non-overlapping streaming slice from the currently enabled frontier-corpus sources. Each enabled source starts at row offset 50 and contributes up to 50 further rows, for a global cap of 500 records. The source configuration retains each dataset's split and declared modality/task families.

The stream collector records the source offset in each source outcome and writes the absolute row index into each record's provenance. It does not download binary media, decode media, or infer training permission from public accessibility.

All records remain pending rights, privacy, quality, and training review. The manifest explicitly records training_approved=false and training_started=false. The gated FineVideo source remains enabled only as a declared target and is expected to report a source error unless access is independently granted; this workflow does not attempt to bypass dataset gating.

Reproducibility caveat: unless a dataset revision is pinned in the source catalogue, the Hub-resolved dataset revision may change between runs. The manifest preserves the revision string reported by the collector.
