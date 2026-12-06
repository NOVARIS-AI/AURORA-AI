# Training resource registry

The resource catalogue is now consumable by a small standard-library registry builder.

Run:

    python scripts/build_training_resource_registry.py --catalog configs/training-resource-catalog.json --output data/resource-registry/registry.json

The builder validates the four catalogue collections, globally unique resource IDs,
names, credential-free HTTPS links, and modality metadata. It writes a local JSON
registry with the source catalogue SHA-256 and carries through purpose, modality,
licence notes, source verification labels, recommendations, and constraints.

## Conservative statuses

- review_required: dataset or archive discovery only; item/version/subset rights,
  privacy, provenance, quality and intended-use review remain pending.
- exposure_only: a conservative catalogue hint for public-source discovery; it is
  not a crawler allowlist, legal permission, endorsement, or blanket training right.
- reference_only: frameworks, papers and educational implementations to study.
- approval_required: paid compute options; no instance is launched or purchased.

Every entry has training_approved=false. The output explicitly records that no
dataset was downloaded, no training approval was granted, and no training started.
The registry does not fetch remote pages, infer licence compatibility, inspect data
records, or replace AAIA. It is a metadata index, not a legal or factual verifier.

A later dataset-selection workflow should pin the exact dataset version and subset,
capture its card and terms, inspect a bounded sample, calculate hashes, preserve
source provenance, and route the exact candidate artifacts through ADIPE and AAIA.
Only then can an explicitly approved training manifest be assembled.
