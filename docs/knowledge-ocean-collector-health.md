# Knowledge Ocean collector health and freshness

The scheduled Knowledge Ocean collector runs every four hours. Its GitHub Actions concurrency group is separated by event type so a burst of push-triggered runs cannot replace a pending scheduled run. Runs of the same event type remain serialized; GitHub retains only one pending run per concurrency group, so operators should still monitor schedule cadence and run duration.

Every run attempts a health report, including partial failures. The report records the event, run ID/attempt, commit SHA, job outcome, JSONL files seen, record counts, malformed rows, file modification times, and new unique record fingerprints compared with the previous cached snapshot. Fingerprints combine stable source identifiers with payload hashes where available, so edits under a stable source ID are visible as changed records.

The state and append-only run history are stored beside the cumulative corpus and restored/saved through the existing GitHub Actions cache. Cache eviction is possible; the uploaded workflow artifact is the durable per-run report for its 90-day retention period. A missing cache means the tracker may count existing records as new again, so interpret the report's `previous_run_id` and known fingerprint count alongside cache availability.

The health report is observational. It does not assert that a source is current merely because its output file exists, and it does not approve any data. Rights, privacy, safety, quality, source terms, and explicit training approval remain separate gates. No optimizer is started by this workflow.

Artifacts include `collector-health-report.json` and `cumulative/collector-health-history.jsonl`. The workflow upload step runs even after collection failures so partial source output and failure health are retained where possible.
