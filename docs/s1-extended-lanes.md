# AURORA S1 extended capability lanes (6–20)

The S1 starter builder now has a lane-aware normalization contract for all 20 capability lanes. The five initial lanes remain the active bounded starter build. The remaining fifteen are registered with deterministic normalizers and their candidate source identifiers are retained from the user-supplied master directory.

## Added lanes

| Lane | Normalizer | Candidate sources |
|---|---|---|
| Audio & Speech | Transcript, speaker/language metadata, audio references | Emilia; Common Voice 17 |
| Music | Caption, title, tags/genre, audio references | MusicCaps; Free Music Archive |
| Video & Motion | Captions, actions, temporal metadata, video references | FineVideo; InternVid |
| Science | Questions, problems, explanations, abstracts, solutions | SciQ; CAMEL-AI Physics; arXiv |
| Biology & Microscopy | Observations, labels, species/tissue metadata, image references | Human Protein Atlas; UniRef50 |
| Chemistry & Molecules | SMILES, formulae, molecular/property fields | QM9; ChEMBL; Open Catalyst |
| Geospatial | Location, labels, imagery references, spatial metadata | SatlasPretrain; BigEarthNet |
| Sensors & Time Series | Signal names, timestamps, numeric series | Monash TSF; PhysioNet |
| Robotics & Actions | Instructions, task/action/state fields, video references | Open X-Embodiment; DROID |
| 3D & Spatial | Object, mesh, geometry and spatial descriptors | Objaverse-XL; ABC CAD |
| Graphs & Networks | Nodes, edges, relations, graph questions | Open Graph Benchmark; Wikidata5M |
| Documents | OCR, document text, questions/answers, image references | Dolma; peS2o; DocVQA |
| Haptics | Tactile descriptions, force/contact/sensor fields | Touch and Go; ObjectFolder; VisGel |
| Real-Time Streams | Timestamped events, messages, synchronized audio/video references | Ego4D; ActivityNet-Captions |
| Long-Context Memory | Long documents, content and code fields | Long-Data-Collections; RULER |

## Execution policy

- The five existing starter lanes keep their current bounded streaming behavior.
- Lanes 6–20 are included in the S1 lane map and have tested normalizers, but remain `catalogued_discovery_only` until each source's exact revision, dataset card and upstream terms can be checked.
- Candidate identifiers are not treated as confirmed working Hub repositories. Non-Hub portals and mixed-licence datasets remain catalogue entries until a supported adapter is available.
- Automatic allowlist filtering excludes unknown, ShareAlike, non-commercial, gated/private, and otherwise restricted sources from training.
- Binary audio, video, image, and other media payloads are not materialized by these normalizers. They retain only safe references or bounded metadata.
- Every extended record is marked not approved for training. This is data-pipeline readiness, not evidence that AURORA has learned these modalities.


## Multi-source Hugging Face discovery

A metadata-only discovery pass searches multiple Hub queries for **every one of the 20 capability lanes**. It can return up to 40 repositories per lane, recording repository IDs, immutable commit revisions, dataset-card licence claims, gated/private flags, tags and popularity metadata. A conservative allowlist automatically separates possible training candidates from unclear or restricted sources.

Curated candidate leads are expanded per lane rather than relying on one dataset per modality. Examples include Common Voice and ESB speech collections; MusicCaps and WavCaps; Sci-Base and SciQ; microscopy indexes and single-cell image data; QM9 and ChEMBL molecular mirrors; BigEarthNet and EuroSAT; Monash time series; DROID, Open X-Embodiment and LeRobot; Objaverse and ShapeNet; graph benchmark collections; Docmatix and DocVQA; ToucHD; and long-context collections.

A search result is not a rights decision. Hub card metadata is a discovery signal, not a guarantee about upstream images, audio, video, annotations, personal data or per-item terms. The report never authorizes training, and the discovery pass does not download dataset payloads.


The discovery config includes seed repository IDs for all 20 lanes plus two independent Hub search queries per lane. The workflow verifies seeds with `dataset_info`, searches each query, deduplicates repositories, pins the reported commit SHA, and produces a JSON inventory. Each lane is capped at 40 candidates by default; the cap can be raised for a broader scan. The search is not restricted to the curated seeds, so new relevant datasets can be found automatically.
