# Modern foundation pretraining preflight

Run `python scripts/preflight_modern_pretraining.py` with the same config,
SentencePiece model, prepared corpus manifest, corpus directory and exact-sample
rights report that would be supplied to `scripts/train_modern_foundation.py`.

The preflight performs no model initialization, optimizer creation, checkpoint
write or training step. It checks:

- explicit model training authorization in the candidate config;
- required tokenizer, corpus and rights-report files;
- manifest structure, source-isolated splits and exact artifact hashes;
- rights receipts matching every exact sample and declaring model-training scope;
- corpus volume, context coverage and integrity;
- SentencePiece vocabulary compatibility and per-split token context length;
- selected compute device and a CPU efficiency warning.

A successful preflight means only that the supplied technical checks passed and
the run is ready for a separately approved manual launch. The rights verifier
does not authenticate the issuer or independently determine legal permission.

The current research config deliberately sets
`promotion.training_authorized=false`, and its tokenizer is still described as
untrained. The staged 500-row multimodal corpus is not a cleared text-training
manifest. Do not bypass these gates or relabel a smoke test as meaningful
pretraining.
