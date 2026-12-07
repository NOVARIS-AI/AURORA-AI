# AURORA corpus inventory — 2026-12-07

## Snapshot inspected

Artifact: `aurora-unified-multimodal-corpus-500-v5`
Workflow run: `47876480989`
Manifest rows: 500
Successful sources: 10 of 11 attempted
Total uncompressed artifact size: approximately 1.66 MB
Readiness: blocked; this is a staging/coverage sample, not a training corpus.

## Dataset inventory

| Dataset | Rows | Content represented | Declared modalities |
|---|---:|---|---|
| `AI-MO/NuminaMath-CoT` | 50 | Mathematics questions, worked solutions and verification-oriented examples | text, math |
| `HuggingFaceH4/CodeAlpaca_20K` | 50 | Programming prompts, Python code completions and explanations | text, code |
| `HuggingFaceM4/OBELICS` | 50 | Interleaved web-document text and image references/metadata | image, text |
| `allenai/ai2_arc` | 50 | Science questions, multiple-choice answers and reasoning | text |
| `HuggingFaceH4/ultrachat_200k` | 50 | Multi-turn instruction-following/dialogue messages | text |
| `ParitKansal/marsyas-gtzan` | 50 | Music genre audio examples and associated file metadata | audio, text, music-symbolic |
| `isaaccorley/GeoPathfinder` | 50 | Satellite/geospatial image references, coordinates and spatial-connectivity fields | image, text, geospatial, structured |
| `ConvergeBio/uniref100` | 50 | Protein cluster identifiers, representative/member accessions and biological annotations | biological-sequences, text, structured |
| `aidlab-wearables/AIDLAB-HAR` | 50 | Wearable-sensor/activity records, labels, durations and time-series metadata | sensor, time-series, structured |
| `PolyAI/minds14` | 50 | Speech audio references, English transcriptions, language and spoken-intent labels | audio, text |

The attempted `HuggingFaceFV/finevideo` source staged zero rows because it is gated and
requires authenticated access. It remains gated; no access restriction was bypassed.

## Measured artifact contents

- 500/500 JSON sample artifacts passed canonical content-hash verification.
- 200 records yielded a usable text view, about 473,400 UTF-8 bytes.
- 47 staged text views exceed the 4,096-byte context threshold.
- Text views came from four source datasets: NuminaMath, CodeAlpaca, ARC and UltraChat.
- 100 rows had image references marked metadata-only.
- 100 rows had audio references/payloads represented only as omitted local paths or omitted inline payload metadata.
- No raw image, audio or video payloads were materialized in this artifact. The audio binary bytes were deliberately omitted from JSON artifacts; hashes/lengths and safe metadata were retained.
- The source split labels in this snapshot are source-provided labels; they are not yet the source-isolated train/validation/test splits for AURORA pretraining.

## Approval and reproducibility

- All 500 rows are pending/unapproved for rights, privacy, quality and training.
- Approved training text: 0 bytes.
- All 500 source revisions in this older snapshot were recorded as
  `hub-resolved-at-run-time`, so this artifact is not fully reproducible.
- The stream collector has since been updated to resolve each dataset's Hub revision
  to an immutable 40-character commit SHA before streaming and to pass that SHA to
  the streaming loader. The next successful artifact should be inspected to verify
  the pinning in its manifest.

## Important source-specific review notes

- MINDS-14's reported CC-BY-NC-4.0 terms are non-commercial; it must not enter a
  commercial-training mixture unless an appropriate separate permission is established.
- UniRef100 and AIDLAB-HAR require review of underlying upstream data terms,
  attribution and, for human activity data, participant privacy conditions.
- OBELICS and GeoPathfinder contain web/image-related references; those references
  are not permission to download or train on the referenced media.
- GTZAN audio is not embedded in this artifact. Its metadata/path/hash references
  do not substitute for reviewing the exact audio release and rights.

This inventory describes what was staged. It does not certify that any sample is
legally cleared, privacy-safe, high-quality, or approved for model training.


## Immutable source revisions verified in the next build

The follow-up corpus build (run `47881086559`, artifact ID `16088475736`)
successfully resolved and recorded immutable Hub commit SHAs before streaming.
All 500 records passed the readiness auditor's content-integrity check, and all
10 successful datasets have one pinned 40-character revision (50 records each):

| Dataset | Pinned revision |
|---|---|
| `AI-MO/NuminaMath-CoT` | `9d8d210c9f6a36c8f3cd84045668c9b7800ef517` |
| `HuggingFaceH4/CodeAlpaca_20K` | `798c567f69c8f4b12fc191015e59ee34e9afe00d` |
| `HuggingFaceM4/OBELICS` | `08b7dca61ec09bacd68234ba6c388209b126d31c` |
| `allenai/ai2_arc` | `210d026faf9955653af8916fad021475a3f00453` |
| `HuggingFaceH4/ultrachat_200k` | `8049631c405ae6576f93f445c6b8166f76f5505a` |
| `ParitKansal/marsyas-gtzan` | `f5cd9d998dc281cc4a193da20501015245256ac4` |
| `isaaccorley/GeoPathfinder` | `7ea752096f0698c88a3e6922c22633c5c48fbad8` |
| `ConvergeBio/uniref100` | `e36eef48a71505d1eacb5323a0a78f384c9fd131` |
| `aidlab-wearables/AIDLAB-HAR` | `6792fbbaa5905171d2bba6e8c29532cd3d87043b` |
| `PolyAI/minds14` | `40ce77cb32a384e4d50a568e1ec39ac804019d33` |

The pinned build still has 473,400 staged text bytes and zero approved training
bytes. Pinning fixes reproducibility; it does not grant data rights or privacy
approval.
