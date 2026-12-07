# AURORA Training Constitution

The machine-readable source of truth is `configs/training-constitution.json`. This is a **living research specification**, not a claim that AURORA already has the listed capabilities.

## What we are training

A unified **multimodal** foundation model with eight connected capability domains. Multimodality is a core architectural and training commitment from the beginning, not a future optional add-on. Text is the first engineering/training milestone, but the target model must ultimately learn jointly across text/code, images, audio/speech/music, video, spatial/3D, scientific/sensor signals and structured data.

1. Knowledge and world understanding.
2. Reasoning and problem solving.
3. Learning and adaptation.
4. World models and simulation.
5. Technical and practical competence.
6. Language and communication.
7. Multimodal perception and alignment.
8. Evidence, ethics and safe judgment.

The domains are cross-cutting. A shared backbone with modality-aware pathways is the research target; actual integration requires trained encoders/decoders, aligned data and held-out cross-modal evaluation. Metadata links alone do not constitute multimodal learning. The global subject ontology describes what knowledge areas exist; this constitution describes what the model should be able to do with knowledge. Neither is a closed-world list.

## Learning objectives

The specification connects causal next-token pretraining, supervised task learning, verifiable outcome learning, preference and calibration, cross-modal alignment, predictive dynamics, and continual-retention objectives to staged development. Each objective includes a limitation so a proxy metric is not mistaken for the capability itself.

## Data admission

Truth status, evidence quality, rights, privacy, safety and training eligibility are independent dimensions. A source can be useful for discovery while remaining ineligible for training. Metadata-only records do not count as training text. Disputed or refuted material can be retained as a provenance-aware research record where lawful and safe, but must not be silently presented to the model as verified truth.

Global scope includes formal, non-formal, informal, certified, non-certified, indigenous, community-held, experiential, apprenticeship, trade, research, historical and emerging knowledge. Language is not geography; preserve original scripts and avoid invented translations.

## Stages and gates

The stages run from specification and measurement through tokenizer/data readiness, foundation pretraining, continued pretraining, supervised capability learning, reasoning, simulation, multimodal unification, and controlled continual learning. Every stage has a measurable gate. No stage automatically authorizes the next.

Continual learning is controlled and evaluated. No uncontrolled self-modification or autonomous weight updates are authorized. Simulation outputs must be labelled as simulated, validated against observations, and kept distinct from real-world evidence.

## Validate

```bash
python scripts/audit_training_constitution.py
pytest tests/test_training_constitution.py tests/test_mixture_experiments.py
```

The audit validates specification structure only. It does not validate dataset permissions, prove model capability, run training, or authorize a compute job.

## Current boundary

The constitution does not launch training, approve any corpus, select a final architecture, claim consciousness, or establish human-equivalent understanding. Those require separate evidence and explicit gates.


## Universal multimodal understanding and generation

See [`docs/universal-multimodal-capability-contract.md`](universal-multimodal-capability-contract.md). Every modality family, current or future, must have both an understanding pathway and a meaningful generation/output pathway. The open-world capability matrix in the JSON constitution defines input forms, understanding tasks, generation tasks, transformations and output validation for each initial family. This is a target and audit contract, not a claim that all pathways are implemented or trained.
