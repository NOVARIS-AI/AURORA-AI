# 21-lane multimodal artifact loader

The new aurora.multimodal_artifact_loader module adds a disk-backed decoding stage after load_verified_dataset.

## Coverage

The explicit 21 capability lanes are text/language, code/software, images/diagrams, audio/speech, video/motion, 3D/spatial, mathematics, scientific data, biological/molecular, geospatial, sensors/time series, robotics/actions, haptics/touch, structured data, documents, music, graphs/networks, chemistry, physics, real-time streaming, and long-context/memory.

Concrete manifest modality identifiers map into these lanes. The registry is extensible and accepts reviewed decoder plugins.

## Safety and limitations

- Only VerifiedSample objects from multimodal_dataset are accepted.
- read_bytes() rechecks the exact SHA-256 immediately before decoding.
- NumPy uses allow_pickle=False; arbitrary pickle/object deserialization is prohibited.
- Text uses the current byte-token representation; biological sequences require a declared alphabet.
- Built-ins cover images with Pillow, PCM WAV with the standard wave module, UTF-8 text, and numeric JSON/CSV/NumPy payloads.
- Video and compressed audio need a reviewed codec plugin; unsupported formats fail closed.
- The loader preserves sample/source IDs, split, content hash and metadata.
- It does not grant rights, privacy, quality, safety or training approval. It does not itself create optimizer batches.
- Some capability lanes remain task/context categories, not standalone physical codecs. Each still needs a suitable model adapter and objective.

A decoded tensor is not proof of a learned capability. No training is started by this loader.
