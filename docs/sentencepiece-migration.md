# AURORA tokenizer migration

AURORA keeps `byte-v1` as the default baseline and now supports a versioned `sentencepiece-v1` path end-to-end in the scalable text trainer and shared multimodal symbolic encoder/decoder.

## Build a tokenizer

Use only the train split of a corpus that already has exact-sample model-training rights evidence:

```bash
python scripts/train_sentencepiece_tokenizer.py \
  --manifest /path/to/approved-text-manifest.json \
  --corpus-root /path/to/corpus \
  --rights-report /path/to/exact-sample-rights.json \
  --model-prefix artifacts/tokenizers/aurora-spm-32k \
  --vocab-size 32000 \
  --model-type unigram
```

The script emits a SentencePiece model, vocabulary and hash-bound provenance receipt. The receipt records that it is not itself a legal clearance certificate or model-training authorization.

## Configure and train

Copy `configs/model-70m-sentencepiece.example.json` and set `model.vocab_size` to the actual piece count in the generated model. The configured vocabulary must exactly match the model file. The example uses a smaller hidden width/depth than byte-v1 to remain under the same parameter ceiling with a 32K vocabulary.

Run the native trainer with:

```bash
python scripts/train_text_pretraining.py \
  --config configs/my-sentencepiece-model.json \
  --manifest /path/to/approved-text-manifest.json \
  --corpus-root /path/to/corpus \
  --rights-report /path/to/exact-sample-rights.json \
  --tokenizer-model artifacts/tokenizers/aurora-spm-32k.model \
  --output-dir runs/aurora-spm
```

The trainer tokenizes each document independently, validates every token ID against the configured vocabulary, samples document windows using the existing weighted sampler, and records the tokenizer model SHA-256 in checkpoints and the training report. Resume requires the same model config and exact tokenizer model hash.

## Checkpoints and multimodal use

A SentencePiece model changes embedding and output-head shapes. It is a new model/checkpoint family: byte-v1 checkpoints cannot be loaded into sentencepiece-v1 models. The multimodal shared symbolic encoder and output head use the same configured vocabulary, while image/audio/video/structured/spatial pathways keep their own modality-specific feature contracts.

No SentencePiece tokenizer or model weights are trained by CI. Training still requires a separately rights-cleared corpus and available compute.
