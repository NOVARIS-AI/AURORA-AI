# Text Knowledge Ocean inventory

The Knowledge Ocean workflow now builds `triage/text-ocean-inventory.json` after source collection, adaptive discovery, graph linking and triage.

The inventory is deliberately observational. It reports:
- records and malformed JSONL rows per source file;
- provider counts and distinct source identifiers;
- repeated source IDs, DOIs and content hashes;
- metadata-only versus full-text records;
- observed rights, privacy and training-status labels;
- the Europe PMC candidate-audit status, when available.

It does not merge metadata into training text, infer rights from public access, declare claims true, or approve any sample. The report always states that no training corpus was created and no weights were changed.

Run locally:

    python scripts/build_text_ocean_inventory.py --root data/knowledge-ocean --output data/knowledge-ocean/triage/text-ocean-inventory.json

A clean inventory means the JSONL files were readable and structurally counted; it is not a factuality, privacy, legal-rights or training-readiness certificate.
