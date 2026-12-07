# AURORA Training Resource Catalogue

Reviewed: 2026-12-06

This catalogue records official dataset hubs, corpora, archives, training frameworks, reference implementations and compute options for the AURORA-AI project. It is a research index, not an approval list.

## Important distinctions

- A verified official repository or dataset card verifies the project identity and its stated purpose; it does not verify every record or grant blanket training rights.
- Public access, crawl permission and training permission are different things.
- FineWeb's current card describes more than 18.5 trillion tokens (originally 15T). That is a scale reference, not a practical download target for our current hardware.
- Free notebook GPUs are dynamic, quota-limited and not guaranteed. Paid GPUs require explicit budget approval and guardian involvement where required.
- The first real training run should use a small, permitted, source-isolated subset and a successful preflight.

## Highest-priority data pipeline references

1. [Hugging Face Datasets](https://huggingface.co/datasets) — dataset discovery, streaming and loaders. Each dataset has its own terms.
2. [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) — large English web corpus; ODC-By 1.0 stated on its card; select small subsets only.
3. [Dolma](https://huggingface.co/datasets/allenai/dolma) and [Dolma toolkit](https://github.com/allenai/dolma) — pretraining corpus and data curation toolkit.
4. [Common Crawl](https://commoncrawl.org/) and [CC Index Table](https://github.com/commoncrawl/cc-index-table) — web archive discovery; archived pages retain their own rights.
5. [DataTrove](https://github.com/huggingface/datatrove) — scalable extraction, filtering, deduplication and tokenisation.
6. [arXiv](https://arxiv.org/) — research discovery; paper licences vary.

## Model and multimodal references

- [nanoGPT](https://github.com/karpathy/nanoGPT) — compact GPT training reference.
- [LLMs from Scratch](https://github.com/rasbt/LLMs-from-scratch) — educational end-to-end Transformer implementation.
- [nanoVLM](https://github.com/huggingface/nanoVLM) — small vision-language training reference. Pin a known working revision because the repository notes breaking changes.
- [Prismatic VLMs](https://github.com/TRI-ML/prismatic-vlms) — modular VLM research reference; verify current repository status before adopting.
- [PyTorch tutorials](https://pytorch.org/tutorials/) — primary training framework learning path.
- [Transformers](https://github.com/huggingface/transformers), [Unsloth](https://github.com/unslothai/unsloth), and [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) — useful ecosystem references, especially for fine-tuning/post-training, not replacements for our from-scratch pretraining objective.

## Compute

- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html) — free GPU access is dynamic, limited and not guaranteed.
- [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) — free GPU notebooks with queues and quotas.
- [RunPod pricing](https://www.runpod.io/pricing), [Lambda GPU Cloud](https://lambda.ai/service/gpu-cloud), [Vast.ai](https://vast.ai/) — paid options to compare only if funding and explicit approval exist.

## Multimodal candidates requiring item-level review

- [Mozilla Common Voice](https://commonvoice.mozilla.org/) — speech; verify current Yoruba, Hausa and Igbo releases and terms.
- [LAION](https://laion.ai/), [DataComp](https://www.datacomp.ai/), [OBELICS](https://huggingface.co/datasets/HuggingFaceM4/OBELICS) — image/text and interleaved data; underlying media rights and privacy need review.
- [InternVideo](https://github.com/OpenGVLab/InternVideo) — video-language research; verify dataset access terms and rights.

## Machine-readable catalogue

See [training-resource-catalog.json](../configs/training-resource-catalog.json) for structured entries, verification states, modality labels, constraints and recommendations.

## Current decision

Do not download the full FineWeb, Dolma or Common Crawl archives. First build a small candidate shortlist, inspect cards and licences, run a tiny data-loader test, pass ADIPE/AAIA training eligibility, create source-isolated splits and run multimodal preflight. The current Knowledge Exposure lane remains separate and does not update weights.

## Frontier-capability corpus coverage

The new [frontier-capability corpus blueprint](frontier-capability-corpus-blueprint.md) connects reasoning, coding, tools, GUI/browser use, long context, memory/retrieval, interleaved vision, audio, video, scientific/structured data, robotics/action and real-time interaction into one extensible corpus programme. Its [machine-readable register](../configs/frontier-capability-corpus.json) records candidate datasets and per-family review gates. All candidates remain subject to exact-release rights, privacy, quality, safety and benchmark-contamination checks; the register is not training approval.
