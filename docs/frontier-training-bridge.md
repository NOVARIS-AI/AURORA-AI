# Frontier corpus to unified training bridge

Install corpus streaming support with `pip install -e ".[corpus,dev]`.

1. Stage bounded source records:
   `python scripts/stream_frontier_corpus.py --config configs/frontier-capability-corpus.json --output-dir data/frontier-corpus-stream --max-rows-per-source 100`
2. After the independent source review is complete, update each eligible record's source context to the verified states: `rights_status=cleared`, `privacy_status=approved`, `quality_status=approved`, and `training_status=approved`. Keep the evidence and source terms in the governance record; do not infer clearance from public availability.
3. Prepare the approved text view:
   `python scripts/prepare_frontier_training.py --manifest data/frontier-corpus-stream/manifest.json --staged-root data/frontier-corpus-stream --output-root data/frontier-text-training`
4. Feed `data/frontier-text-training/manifest.json` and its directory into the existing modern foundation trainer with its separately reviewed rights report and tokenizer.

The bridge splits by source ID, so one dataset/source cannot leak across train, validation and test. It preserves provenance and content hashes. Rows without an approved text view are rejected. Image, audio, video, graph, 3D and other structured records are deliberately not converted into fabricated text; they stay in their modality lanes for native encoder/decoder objectives.

This creates a real handoff into the existing trainer, but it does not start training automatically. A multimodal training scheduler and native modality objectives are still required before the whole corpus can train one unified multimodal model.
