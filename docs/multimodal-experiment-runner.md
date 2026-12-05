# AURORA multimodal experiment runner

`scripts/train_multimodal.py` is the explicit entry point for the first governed end-to-end experiment. It combines:

1. exact-hash AAIA approval re-verification;
2. safe artifact path and SHA-256 verification at read time;
3. source-isolated train/validation/test splits;
4. registered byte-to-tensor modality adapters;
5. a single multimodal system with modality encoders, shared Transformer and task heads;
6. modality-specific training objectives;
7. epoch training, validation loss, gradient clipping, early stopping and best-checkpoint saving;
8. a final test evaluation after the best validation checkpoint is restored.

## Preflight only

Omitting `--launch` validates the corpus and installed decoders but does not update model weights:

```bash
python scripts/train_multimodal.py \
  --manifest data/multimodal/manifest.json \
  --staging-root data/multimodal/staging \
  --intake-report data/multimodal/intake-report.json \
  --aaia-report data/multimodal/aaia-report.json \
  --splits data/multimodal/splits.json \
  --output-dir runs/first-multimodal
```

## Explicit training launch

Only after reviewing the preflight report, source permissions, split assignments, and compute budget should a human add `--launch`. The first run should use conservative settings and be treated as an engineering baseline, not a frontier-model training result.

```bash
python scripts/train_multimodal.py \
  --manifest data/multimodal/manifest.json \
  --staging-root data/multimodal/staging \
  --intake-report data/multimodal/intake-report.json \
  --aaia-report data/multimodal/aaia-report.json \
  --splits data/multimodal/splits.json \
  --output-dir runs/first-multimodal \
  --epochs 3 --patience 2 --device cpu --launch
```

The run writes `aurora-multimodal-best.pt` and a JSON experiment report containing train/validation history and held-out test loss. Keep the original manifest, AAIA report, intake report and split file beside the run.

## Important limitations

Install optional decoders only for formats in the reviewed dataset: `pip install -e ".[vision,video,documents,audio]"`. The base decoder registry supports UTF-8 symbolic data, numeric JSON/CSV, spatial JSON, graph JSON and PCM WAV. Optional extras add raster images, sampled-frame video, PDF/DOCX text extraction and supported FLAC/Ogg/MP3 audio. Unsupported formats fail closed. Speech currently uses a waveform prediction objective, not speech recognition; music currently uses waveform prediction, not MIDI generation.

This runner is a first controlled research loop. It does not create frontier-scale compute, pretrained encoders, or expert-quality multimodal ability. A successful run demonstrates that the pipeline optimises on the selected data and evaluates a held-out split; benchmark capability must be measured separately.


## Modality sampling transparency

Training uses equal sample-presentation counts per modality in each training epoch. The experiment report now records, for each modality, its unique training sample count, presentations per epoch, oversampling factor and whether samples repeat. This prevents a small modality from silently disappearing behind a much larger one, but oversampling is not new data: repeated samples do not create additional knowledge and can increase overfitting risk. Review these diagnostics before launch and expand genuinely permissioned data for any heavily repeated modality.
