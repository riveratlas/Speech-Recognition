# State-of-the-Art Speech Recognition Models

[![Validate Catalog](https://github.com/riveratlas/Speech-Recognition/actions/workflows/validate.yml/badge.svg)](https://github.com/riveratlas/Speech-Recognition/actions/workflows/validate.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981)](LICENSE)

> Part of [**River Atlas**](https://github.com/riveratlas) · [Master SOTA Hub](https://github.com/riveratlas/SOTA) · [atlas-kit CLI](https://github.com/riveratlas/atlas-kit)

A citation-verified catalog of foundational and state-of-the-art Automatic Speech Recognition (ASR) models spanning end-to-end neural transducers, self-supervised speech encoders, and large-scale multilingual weakly supervised systems. Machine-readable metadata is available in [`catalog.json`](catalog.json).

---

## Model Index

| Model | Category | Year | Organization | Primary Paper | Official / Reference Code |
|---|---|---:|---|---|---|
| **RNN-Transducer (RNN-T)** | Streaming ASR | 2012 | University of Toronto | [arXiv:1211.3711](https://arxiv.org/abs/1211.3711) | [NVIDIA/NeMo](https://github.com/NVIDIA/NeMo) |
| **Deep Speech 2** | End-to-End CTC | 2015 | Baidu Research | [arXiv:1512.02595](https://arxiv.org/abs/1512.02595) | — |
| **Conformer** | End-to-End ASR | 2020 | Google Research | [arXiv:2005.08100](https://arxiv.org/abs/2005.08100) | [espnet/espnet](https://github.com/espnet/espnet) |
| **wav2vec 2.0** | Self-Supervised ASR | 2020 | Facebook AI Research | [arXiv:2006.11477](https://arxiv.org/abs/2006.11477) | [facebookresearch/fairseq](https://github.com/facebookresearch/fairseq) |
| **HuBERT** | Self-Supervised ASR | 2021 | Facebook AI Research | [arXiv:2106.07447](https://arxiv.org/abs/2106.07447) | [facebookresearch/fairseq](https://github.com/facebookresearch/fairseq) |
| **Whisper** | Multilingual ASR | 2022 | OpenAI | [arXiv:2212.04356](https://arxiv.org/abs/2212.04356) | [openai/whisper](https://github.com/openai/whisper) |

---

## Highlights

- **Streaming & CTC Foundations:** **RNN-Transducer** enabled frame-synchronous streaming sequence transduction; **Deep Speech 2** demonstrated scalable end-to-end CNN+RNN+CTC training across English and Mandarin.
- **Conformer & Self-Supervised Encoders:** **Conformer** fused local depthwise convolutions with global multi-head self-attention; **wav2vec 2.0** (contrastive masked latent quantization) and **HuBERT** (offline k-means hidden-unit prediction) dramatically reduced labeled speech requirements.
- **Multilingual Weak Supervision:** **Whisper** scaled multitask encoder-decoder training to 680,000 hours of weakly supervised audio for robust zero-shot multilingual ASR, translation, and language identification.

---

## Querying & Validation

```bash
pip install "git+https://github.com/riveratlas/atlas-kit.git"
atlas-kit validate catalog.json
atlas-kit export catalog.json --format bibtex -o speech_refs.bib
```

## Contributing & License

See the [River Atlas Contributing Guidelines](https://github.com/riveratlas/.github/blob/main/CONTRIBUTING.md). Licensed under the [MIT License](LICENSE).
