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

It is **not** large-scale pretraining, a useful general-purpose assistant, or evidence of factual reasoning. It does not use Groq to train model weights. Groq is used by the separate Knowledge Lobby workflow to investigate candidate information. Once the Knowledge Ocean has collected sources and automated investigation has assessed them, each proposed training subset still needs machine-checkable rights, provenance, privacy, safety, quality and evaluation evidence before the gated multimodal training workflow can accept it.

## API key

For Knowledge Lobby AI investigation only, add `GROQ_API_KEY` under repository **Settings → Secrets and variables → Actions**. Do not place it in workflow inputs, source files, commits, or chat. GitHub Actions secrets are separate from Cloudflare Worker secrets. Check the provider's age and usage terms and involve a parent/guardian where required.

## Expected outputs

- `aurora-bootstrap-best.pt`: checkpoint from the best validation epoch
- `aurora-bootstrap-report.json`: model configuration, corpus hash, split counts, initial/final validation loss, test loss, and limitations

A successful workflow means this tiny experiment completed. It does not mean the full Knowledge Ocean corpus or multimodal training has started.
