# Verified multimodal forward pipeline

The end-to-end forward pipeline composes the existing verified dataset records, hash-rechecking artifact decoder registry, and explicit shared-model bridge. It records per-modality and per-split counts and returns provenance-carrying forward results.

This is an inference/forward integration layer only. It does not call backward(), an optimizer, or the unified training engine. Training still requires independently verified approval provenance, task-specific targets, and the engine's strict approval gate. Unsupported codecs or missing model adapters fail closed rather than being guessed.
