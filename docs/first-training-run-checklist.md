# AURORA first real training run checklist

This is the handoff point before AURORA changes its own model weights. Do not use the example JSON files as data; they are schema templates only.

## 1. Prepare a real corpus

- Put reviewed source files under a dedicated staging directory.
- Give every sample a unique `sample_id`.
- Use a meaningful `source_id` for the original source or provenance group. Related pages/files from the same source must share one ID.
- Record the correct modality, media type, exact relative file path, exact SHA-256 and required metadata.
- Do not add private, confidential, scraped paywalled, or unlicensed material.

## 2. Complete AAIA evidence

For every exact file, create a `traditional_training_data` candidate. Complete source/version, provenance, specific permission basis, privacy review, safety review, quality review, human approval, and independent evaluation plan. Set review fields to passed/approved only after the review actually happened.

Generate the AAIA report:

```bash
python scripts/run_learning_gate.py \
  --input configs/aaia-training-candidates.json \
  --output data/multimodal/aaia-report.json
```

The hash in the AAIA candidate must match the exact file bytes. A hash does not prove permission or truth; reviewers must assess the evidence.

## 3. Run multimodal intake

```bash
python scripts/prepare_multimodal_batch.py \
  --manifest data/multimodal/manifest.json \
  --staging-root data/multimodal/staging \
  --aaia-report data/multimodal/aaia-report.json \
  --output data/multimodal/intake-report.json
```

Blocked samples must be corrected or excluded and reviewed again. Do not manually change a blocked status to approved.

## 4. Create source-isolated splits

Create an explicit assignment for every approved sample. Keep all files from one source in exactly one split. Each modality intended for the first run must have at least one sample in train, validation and test. Keep the test split untouched until final evaluation.

## 5. Preflight — no training yet

```bash
python scripts/train_multimodal.py \
  --manifest data/multimodal/manifest.json \
  --staging-root data/multimodal/staging \
  --intake-report data/multimodal/intake-report.json \
  --aaia-report data/multimodal/aaia-report.json \
  --splits data/multimodal/splits.json \
  --output-dir runs/first-multimodal
```

Read `aurora-multimodal-experiment.json`. A successful preflight means the configured adapters can decode the reviewed corpus and the split checks pass. It is not a model benchmark.

## 6. Human-approved launch

Only after reviewing source rights, sample quality, modalities, split integrity, compute budget and the preflight report should the operator run the same command with `--launch`. Begin with a small CPU run if the dataset is small. Do not mistake this first engineering run for frontier-scale pretraining.

The run writes a best-validation checkpoint and a held-out test report. Preserve the checkpoint, experiment report, AAIA report, intake report, manifest and split file together.

## Current modality coverage

The experiment runner accepts mixed-modality manifests and trains each modality through its own decoder/objective while sharing the common Transformer. A modality must have approved samples in train, validation and test. Current supported task paths include:

- text, documents, code, mathematics, biological sequences and tool traces: byte-token next-token learning;
- images: masked patch reconstruction (optional Pillow decoder);
- audio and waveform music: next-audio-chunk reconstruction;
- MIDI music: symbolic event-token next-token learning (optional mido decoder; install `pip install -e ".[music]"`);
- video: sampled-frame temporal-order classification (optional PyAV/Pillow; at least four frames);
- tables, scientific data, sensor time series and CSV/JSON geospatial features: numeric next-step reconstruction;
- GeoJSON: coordinate-sequence numeric learning;
- spatial motion and robotics action records: coordinate/action next-step prediction;
- OBJ and embedded-buffer glTF: vertex-coordinate sequence learning;
- knowledge graphs: link prediction from node features and edges.

These are trainable research objectives, not proof of useful learned competence. OBJ/glTF currently ignore mesh topology/materials; speech currently learns waveform chunks, not transcription; robotics traces are never executed. Optional dependencies are required for some formats. The first experiment may mix any subset of supported paths, but each included modality needs all three source-isolated splits.

## Current modality limits

The current pipeline supports UTF-8 text-like content, PDF/DOCX text extraction (optional), JPEG/PNG/WebP images (optional), sampled-frame video (optional), PCM WAV and optional FLAC/Ogg/MP3 audio, numeric JSON/CSV, spatial JSON and graph JSON. Speech is currently waveform prediction rather than transcription; music is waveform prediction rather than MIDI; 3D geometry is currently coordinate-feature learning rather than full mesh modelling; robotics actions are numerical prediction only and are never executed. Unsupported formats fail closed.
