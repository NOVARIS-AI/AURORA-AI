# Multimodal model bridge

The bridge routes verified decoded artifacts to the shared model using explicit per-modality input builders. Its registry covers all 21 capability lanes and keeps source modality IDs distinct from taxonomy labels.

Built-in contracts cover tokenized text/code/documents/mathematics, biological sequences, images, PCM audio, video frame tensors, structured numeric data, spatial coordinates, and graph node features. Specialized lanes may need explicit schema-aware adapters. Numeric tensors are never silently reinterpreted as video frames, robotics actions, chemistry graphs, or haptic signals.

The bridge preserves sample/source IDs, split, content hash and metadata in the forward result. It does not grant training approval or create optimizer batches. The caller must still provide task-specific targets and explicit provenance approvals to the unified training engine.

A successful forward pass is not evidence of learned capability; weights must be trained and evaluated.
