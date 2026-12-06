# AURORA multimodal architecture and dataset reference map

This catalogue separates **engineering references** from **candidate data sources**. A repository or paper can teach us how a system was designed; it is not itself a training corpus. A dataset card can describe data; it does not prove that every linked image, recording, or video is cleared for AURORA training.

## Architecture references

| Reference | What AURORA should study | What it does not grant |
|---|---|---|
| [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) | Attention, residual paths, embeddings and Transformer blocks | A corpus or implementation licence |
| [nanoVLM](https://github.com/huggingface/nanoVLM) | A compact, readable PyTorch VLM split into vision encoder, language decoder, projector and training loop | Its pretrained weights or underlying datasets |
| [Prismatic VLMs](https://github.com/TRI-ML/prismatic-vlms) | Modular vision backbones, projector design, staged alignment/fine-tuning and evaluation | A low-cost recipe: its published scale uses large backbones and distributed GPU training |
| [Qwen2.5-Omni](https://github.com/QwenLM/Qwen2.5-Omni) | Thinker-Talker separation, chunked audio/visual perception, streaming output and time-aligned multimodal sequences | Qwen weights, its training corpus or its model capabilities |
| [MiniCPM-o](https://github.com/OpenBMB/MiniCPM-V) | Real-time audio/video interaction and simultaneous speech/text output | AURORA-ready weights or training examples |
| [Chameleon](https://arxiv.org/abs/2405.09818) | Early-fusion mixed-modal token sequences and unified image-text modelling | A ready-made AURORA implementation or training data |

**AURORA design implication:** keep the current 70,405,120-parameter text model as the text backbone. Build image/audio/video encoders and modality-specific tokenisers or feature adapters as separate, testable components first. Add a shared multimodal sequence/fusion layer only after each path has independent input validation, alignment metadata, objectives, and held-out evaluation. Do not simply concatenate raw image/audio/video bytes into the current UTF-8 byte tokenizer.

nanoVLM is a particularly approachable learning reference, but its repository describes a 222M example using an 85M SigLIP vision backbone and a 135M language model, trained on about 1.7M samples with a single H100 for roughly six hours. That is an educational scale reference, not a promise that AURORA can reproduce it on a free CPU runner or phone. Prismatic's code is MIT-licensed, while the pretrained model/base-model licences and dataset restrictions remain separate.

## Candidate dataset map

| Dataset | Lane | What is available | Rights and safety status |
|---|---|---|---|
| [LAION](https://laion.ai/faq/) | Image + text | URL/ALT-text indexes; images are reconstructed from original sites | Index/software licence does not grant rights to linked images. Original-source rights, privacy and safety checks required |
| [DataComp](https://www.datacomp.ai/) | Image + text | Dataset-curation benchmark and evaluation framework | Benchmark splits stay evaluation-only; inspect each source dataset and image rights |
| [OBELICS](https://huggingface.co/datasets/HuggingFaceM4/OBELICS) | Interleaved image + text | Web documents with interleaved text and image references | Dataset card declares CC-BY-4.0 but requires compliance with original source licences; sensitive-content screening required |
| [InternVid / InternVideo](https://github.com/OpenGVLab/InternVideo) | Video + text | Video-language research resources and code | Repository code is Apache-2.0; linked videos have separate rights |
| [WebVid](https://github.com/m-bain/webvid/blob/main/TERMS.md) | Video + captions | Video-caption research resource | Published terms describe time-limited, non-commercial research permission; not general-purpose training clearance |
| [Common Voice](https://commonvoice.mozilla.org/en/datasets) | Speech + transcripts | Language-specific ASR releases; current catalogue lists Hausa, Igbo and Yoruba | Current catalogue lists language datasets as CC0-1.0; verify exact release. Never attempt to identify speakers |
| [LibriSpeech](https://www.openslr.org/12/) | Speech + transcripts | Read English speech corpus | OpenSLR lists CC-BY-4.0; preserve attribution and source-defined splits |
| [AudioSet](https://research.google.com/audioset/download.html) | Audio events | Labels, ontology, segment metadata and precomputed features | AudioSet metadata is CC-BY-4.0 and ontology CC-BY-SA-4.0; underlying YouTube media rights are separate |

The current source catalogue is a discovery map, not a bulk downloader. Large video/image datasets are not suitable for the current low-storage workflow. The Knowledge Ocean's active ingestion phase remains text-only: it may collect captions, transcripts, descriptions, papers, metadata and documentation that support these modalities, while leaving binary media untouched until a dedicated lane is implemented.

## Required per-item gates

Before a sample can enter a training manifest, AURORA must retain the exact dataset version, item/source ID, original URL, retrieval timestamp, content hash, modality, split, licence/permission evidence, privacy/safety scan result and transformation lineage. Dataset-level licences do not automatically clear third-party media. Benchmark/evaluation items must never leak into training. Keep uncertain items in a review/quarantine state instead of silently approving or deleting them.

Architecture references are for independent implementation and comparison. Do not copy pretrained model weights, model-generated answers, benchmark solutions or another model's output into AURORA's training corpus. The exact-sample rights gate and source-isolated split checks remain mandatory.
