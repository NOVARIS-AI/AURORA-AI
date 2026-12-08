# Automatic dataset source filter

AURORA uses a small exact-identifier allowlist for automatic training-candidate routing: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC0-1.0 and CC-BY-4.0. Missing, compound, qualified, non-commercial, non-derivative, mixed, per-item, ODC-By and unknown claims are excluded from training automatically.

The streaming collector still records bounded discovery samples and source metadata; this is not a statement that those samples are training-cleared. Each outcome and record carries the automatic decision and exclusion reason. No manual review dashboard or per-source approval form is required.

The allowlist is deliberately conservative. A matching dataset-card identifier is only a candidate signal: upstream content rights, privacy, attribution obligations, dataset version and applicable terms can still matter. This filter is not a legal determination and never sets training_approved or starts training.
