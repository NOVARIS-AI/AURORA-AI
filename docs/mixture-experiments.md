# AURORA Controlled Data-Mixture Experiments

The planning CLI creates reproducible, plan-only manifest variants from a
prepared dataset manifest. It does not start training.

Run:

    python scripts/plan_mixture_experiments.py --manifest data/prepared/foundation-v1/dataset-manifest.json --output-dir experiments/mixtures-v1 --seed 42

Strategies:
- uniform: equal training-document weights.
- language_balanced: inverse-frequency weighting by explicit language metadata.
- source_balanced: inverse-frequency weighting by source metadata.
- subject_balanced: inverse-frequency weighting by subject/domain metadata; skipped if labels are absent.

Weights are normalized to mean 1 across training documents and capped before
normalization. Validation and test documents always retain weight 1.0. Sampling
is by document, not token. No region, country, language, or subject is inferred.

Each strategy receives a manifest copy and experiment receipt containing source
manifest hash, dataset fingerprint, tokenizer hash, seed, group count and weight
summary. Keep model, tokenizer, hyperparameters and seed identical across
strategies; repeat across multiple seeds before drawing conclusions.

All outputs are marked planned_not_started. To execute a run, use the existing
train_modern_foundation.py with that strategy's dataset manifest, the same
tokenizer/model/hyperparameters and the original scoped rights receipt.
Training remains subject to corpus-size, rights and hardware gates. The planner
does not grant rights or launch training.

Validation loss is one signal, not proof of reasoning, factuality, coverage or
general capability. Compare repeated runs and preserve evaluation integrity.
