# AURORA first bootstrap training run

This is the first runnable, from-scratch CPU training experiment for the independent AURORA model.

## Run it

1. Open **Actions** in the repository.
2. Select **AURORA First Bootstrap Training**.
3. Select **Run workflow** on the default branch.
4. Open the completed run and download the `aurora-first-bootstrap-training` artifact.

The workflow uses CPU PyTorch and needs no API key. It initialises AURORA's own small byte-level Transformer from random weights, trains it with next-byte prediction, validates on a held-out document, evaluates on a separate test document, and uploads a checkpoint plus report.

## What this proves — and what it does not

The small built-in corpus is original project-authored instructional text. Train, validation and test documents are separate. The run is designed to prove that the independent model's optimiser, validation, checkpointing and evaluation path actually execute.

It is **not** large-scale pretraining, a useful general-purpose assistant, or evidence of factual reasoning. The bootstrap run does not use an external AI provider or Knowledge Lobby assessments. The local Knowledge Lobby reviewer is a separate research tool; its provisional assessments never become training data or grant training permission. Any later training corpus must independently pass the rights, provenance, privacy, safety, quality and evaluation gates.

## External provider credentials

This bootstrap workflow requires no API key. The local Knowledge Lobby review path is designed for a model already running on your own device and does not need hosted provider credentials. Remove any obsolete `GROQ_API_KEY` repository secret; never paste credentials into chat or commit them.

## Expected outputs

- `aurora-bootstrap-best.pt`: checkpoint from the best validation epoch
- `aurora-bootstrap-report.json`: model configuration, corpus hash, split counts, initial/final validation loss, test loss, and limitations

A successful workflow means this tiny experiment completed. It does not mean the full Knowledge Ocean corpus or multimodal training has started.
