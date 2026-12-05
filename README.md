# EmbGA — Embedding-Space Genetic Algorithm

[![arXiv](https://img.shields.io/badge/arXiv-2610.27473-b31b1b.svg)](https://arxiv.org/abs/2610.27473)
![Python](https://img.shields.io/badge/Python-3-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C.svg)

**A gradient-free prompt optimization algorithm that searches for visual concepts missing from a text prompt using CLIP and evolutionary search.**

## Research paper

**Beyond the Prompt: Recovering Hidden Concepts in Text-to-Image Models**  
Zhengfeng Zheng and Minghong Fang · University of Louisville · 2026

[Read the paper (arXiv)](https://arxiv.org/abs/2610.27473) · [PDF](https://arxiv.org/pdf/2610.27473)

## How it works

Given an original prompt and a collection of reference images, EmbGA searches for additional tokens that maximize CLIP text–image similarity.

```mermaid
flowchart LR
    A[Prompt + Images] --> B[Candidate Population]
    B --> C[Embedding Crossover & Mutation]
    C --> D[Vocabulary Projection]
    D --> E[CLIP Evaluation]
    E --> F[Best Prompt]
    E -->|Next generation| C
```

- **Gradient-free search:** requires forward inference and access to the token embedding table, not backpropagation.
- **Embedding-space genetic operators:** continuous crossover and mutation followed by nearest-neighbor token projection.
- **Efficient implementation:** vectorized PyTorch operations, batched CLIP inference, cached image features, and FP16 distance computations.
- **Diversity preservation:** tournament selection and deterministic crowding.

## Research results

The paper evaluates EmbGA against six baselines: DiscreteGA, GCG, AutoPrompt, PEZ, EvoPrompt, and OPRO, using controlled hidden-attribute and COCO caption-recovery benchmarks.

Under the reported high-budget hidden-attribute setting, EmbGA achieved **49.2% higher token-level grounding scores** than DiscreteGA with approximately **2.5% additional runtime**. The paper also reports competitive grounding scores on natural images and limitations of the method.

See the [paper](https://arxiv.org/pdf/2610.27473) for full results, ablation studies, and experimental settings. These findings do not establish universal optimizer superiority or reliable real-world bias detection.

## Quick start

```bash
git clone https://github.com/zh1322114772/EmbGA.git
cd EmbGA
python -m pip install torch torchvision numpy pillow tqdm
python -m pip install git+https://github.com/openai/CLIP.git
python main.py
```

A CUDA-capable GPU is recommended. For CUDA-specific PyTorch installation, see [PyTorch's setup guide](https://pytorch.org/get-started/locally/).

The demo uses sample images in `Data/` and a prompt defined in `main.py`. To try your own example, replace the images and edit the prompt. You can also adjust population size, iterations, suffix length, and mutation rate in the search configuration. Reduce the population size and iterations for smaller test runs; keep the full token sequence within CLIP's 77-token context limit.

## Project structure

```text
EmbGA/
├── EmbGa.py   # Core genetic algorithm
├── algs.py    # Search interface and logging
├── utils.py   # CLIP inference and vector operations
├── main.py    # Runnable example and configuration
└── Data/      # Sample images
```

This repository provides the core research implementation and a runnable example, rather than the complete experimental reproduction package.

## Citation

```bibtex
@article{zheng2026embga,
  title   = {Beyond the Prompt: Recovering Hidden Concepts in Text-to-Image Models},
  author  = {Zheng, Zhengfeng and Fang, Minghong},
  journal = {arXiv preprint arXiv:2610.27473},
  year    = {2026}
}
```
