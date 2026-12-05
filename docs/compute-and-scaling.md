# AURORA compute and scaling strategy

## Current constraints

The current project is a small, text-only PyTorch Transformer. The user's available phone and older entry-level laptop are useful for editing code, managing datasets, running tests, and very small CPU experiments. They are not suitable for training a frontier-scale language model.

GitHub stores source code, documentation, experiment manifests, and test history. It does not provide the GPU compute needed for large-scale training.

## Three operating modes

### 1. Local engineering mode

Use the phone or laptop for:
- repository work and documentation;
- data manifests, audits, and small text preprocessing;
- unit tests and tiny CPU smoke tests;
- very small model experiments where runtime is acceptable.

Avoid downloading huge corpora to a phone or expecting a CPU run to produce a capable general model.

### 2. Temporary hosted accelerator mode

When an age-appropriate account and permitted free quota are available, use hosted notebook/compute environments for short, reproducible experiments. Availability, GPU type, session duration, storage, and quotas can change. Never build the research plan around guaranteed free GPU access.

Keep source code in GitHub and store datasets/checkpoints in storage permitted by the provider. Do not put API keys, private datasets, or large checkpoint files in the public repository. Record hardware, software versions, runtime, and accelerator details for each run.

### 3. Scaled distributed mode (future)

Only after the single-device pipeline is correct and a model/data scale justifies it should AURORA investigate multi-GPU or multi-node training. PyTorch provides distributed approaches such as DistributedDataParallel and Fully Sharded Data Parallel. These add communication, memory, and operational complexity; they do not make a small project frontier-scale by themselves.

PyTorch distributed overview: https://docs.pytorch.org/tutorials/distributed.html

## Scaling sequence

1. Verify the current tiny single-device trainer and checkpoint reload.
2. Measure tokens/second, peak memory where available, and validation loss.
3. Improve data quality and tokenizer efficiency before increasing model size.
4. Run controlled configuration comparisons with matched data and documented compute.
5. Introduce mixed precision or gradient accumulation only with tests and measured benefit.
6. Consider distributed training only when a suitable accelerator environment is available.

## Budget and safety

The project should remain runnable without paid services. Do not enter payment details, bypass quotas, or misrepresent age to obtain compute. If a service requires adult consent or account setup, involve a parent/guardian. Treat free compute as an optional experiment resource, not a dependency.
