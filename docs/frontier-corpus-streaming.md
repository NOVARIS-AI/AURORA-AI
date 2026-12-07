# AURORA Frontier Corpus Streaming Intake

The frontier capability corpus now has an executable, bounded Hugging Face streaming lane. It connects configured sources across reasoning, code, general instruction/dialogue, interleaved image/text, speech and video to one provenance-preserving staging manifest.

## Install and run

```bash
python -m pip install -e ".[corpus]"
python scripts/stream_frontier_corpus.py \
  --config configs/frontier-capability-corpus.json \
  --output-dir data/frontier-corpus-stream \
  --max-rows-per-source 100
```

The default source register is a starter set, not an exhaustive corpus. Add sources under `streaming_sources` with their Hugging Face dataset path, family, split, modalities, task types and licence claim. The runner uses `streaming=True`; it does not intentionally download complete dataset shards. If a source is gated, unavailable, renamed or has a different split, its failure is written to the report rather than silently substituted. Set `HF_TOKEN` in the local environment only when a dataset's official access process requires it; never commit credentials.

## Outputs

- `manifest.json`: staged rows with stable sample IDs, content hashes, source URL, dataset revision field, split, row index, family, modalities and task types.
- `report.json`: source-by-source outcomes, row counts and limitations.
- One JSON artifact per staged row.

Rows are bounded and secret-like fields are redacted. Binary payloads and decoded image/audio/video objects are represented by metadata in this first lane; modality-specific binary materializers must be added for actual media bytes. This avoids pretending that a text/metadata stream is equivalent to a fully ingested multimodal corpus.

## Reproducibility and training boundary

The runner records the resolved revision when the source configuration supplies one; for sources without a pinned revision, the report explicitly identifies the run-time resolution. Pin revisions before a reproducible training build. Dataset card claims are recorded as claims, not clearance. Staging does not certify underlying work rights, privacy, safety, quality, benchmark separation or training eligibility. It does not launch training or modify model weights.

The corpus is intentionally open-world: add more language, science, mathematics, software, tools, GUI, memory, document, image, audio, music, video, geospatial, biological, graph, 3D, robotics and real-time sources as they are identified. A source may contribute to multiple capability families without duplicating the original item.
