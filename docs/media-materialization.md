# AURORA media materialization stage

scripts/materialize_frontier_media.py consumes a staged corpus manifest and writes a separate materialized manifest plus content-addressed media files. It supports image, audio and video references, but it does not run automatically during corpus staging.

Safety and governance controls:
- Every record must have rights, privacy, quality and training-use statuses set to approved; otherwise no request is made.
- Exact HTTPS hostnames must be explicitly allowlisted per dataset ID. There is no wildcard host support.
- Non-HTTPS URLs, credentials in URLs, non-standard ports, unlisted hosts, private/non-global DNS destinations and redirects are rejected.
- MIME types are modality-specific and checked against basic file signatures.
- Per-asset and total byte limits are enforced; defaults are 25 MiB and 250 MiB.
- Files are written atomically and receive SHA-256 hashes. Original manifests and approval states are not modified.
- The stage does not grant rights, approve training, decode media into model tensors, or start training.

Example allowlist shape (populate only after source-specific review):

    {
      "dataset-owner/dataset-name": ["media.example.org"]
    }

Run manually only after completing source-specific reviews:

    python scripts/materialize_frontier_media.py \
      --manifest data/frontier-corpus-stream/manifest.json \
      --output-dir data/frontier-media \
      --host-allowlist configs/approved-media-hosts.json

The repository does not ship an approved-host allowlist. The current staged corpus therefore remains metadata/reference-only until each source is reviewed and an operator supplies exact approved hosts.
