<div align="center">

# ACE: Can Circuit Alignment Predict OOD Generalization?

**Tracing class-specific circuits in vision models and measuring how they shift across domains**

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: GPL v2](https://img.shields.io/badge/License-GPL_v2-blue.svg)](LICENSE)
![Status](https://img.shields.io/badge/status-work%20in%20progress-orange)

</div>

---

## Overview

This repository studies whether the **alignment of internal circuits** between a source and a
target domain can predict a model's **out-of-distribution (OOD) generalization**.

For each backbone we:

1. Train (or fine-tune) a classifier on a source domain, with lightweight adapters inserted at
   selected layers.
2. **Trace class-specific circuits**: the top-*k* most important neurons/channels per layer and
   the edges connecting them, stored as `networkx` graphs.
3. Compare circuits across domains and relate their overlap / drift to OOD accuracy.
4. Optionally decompose activations with **sparse autoencoders (SAEs)** to trace circuits over
   interpretable features instead of raw neurons.

> [!NOTE]
> This is active research code. APIs, file layout and results may change.

## Supported models and datasets

| Backbones | Datasets |
|---|---|
| VGG-19, ResNet-50, MobileNetV2, ViT, Swin, DINOv2, CLIP | PACS, Office-Home, DomainNet, VLCS, Colored-MNIST |

## Repository structure

```
ACE/
├── circuits/                 # Circuit tracing per backbone
│   ├── circuit_{vgg,resnet,mobilenet,vit,swin,dinov2,clip}.py
│   └── sae/                  # SAE-based circuit tracing (VGG, MobileNet, MobileNetV2)
├── drift/                    # Circuit-drift diagnostics (one model, two distributions)
│   ├── drift_diagnostics.py  #   concentration / connectivity / divergence / stability tests
│   ├── officehome_circuits.py#   adapter tracer + channel-importance scores
│   └── run_officehome.py     #   end-to-end Office-Home pipeline (CLI)
├── baselines/                # Domain-generalization baselines (ERM, IRM, DANN, CORAL, MixStyle)
├── analysis/                 # Evaluation, domain similarity (FID / CKA / EMD), visualization
├── notebooks/                # Exploratory notebooks
└── docs/assets/              # Example interactive circuit visualization
```

## Installation

```bash
git clone https://github.com/ayanban011/ACE.git
cd ACE
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# for the CLIP backbone only:
pip install git+https://github.com/openai/CLIP.git
```

## Data

Download the datasets and arrange them in `ImageFolder` layout (`<root>/<domain>/<class>/*.jpg`):

- [PACS](https://domaingeneralization.github.io/) (`photo`, `art_painting`, `cartoon`, `sketch`)
- [Office-Home](https://www.hemanthdv.org/officeHomeDataset.html) (`Art`, `Clipart`, `Product`, `Real_World`)
- [DomainNet](http://ai.bu.edu/M3SDA/) (`clipart`, `infograph`, `painting`, `quickdraw`, `real`, `sketch`)

Dataset paths are currently set as constants near the top of each script (`DATA_ROOT`,
`datasets.ImageFolder(...)`, `SAVE_DIR`); edit them to match your setup.

## Usage

**Trace circuits for a backbone**

```bash
python circuits/circuit_vgg.py        # trains/loads the model, saves circuits_*.pkl to SAVE_DIR
python circuits/sae/circuit_vgg_sae.py
```

**Circuit-drift diagnostics (Office-Home)**

```bash
cd drift
python run_officehome.py --train    --source Art
python run_officehome.py --extract  --source Art --targets Clipart Real_World
python run_officehome.py --diagnose --source Art --targets Clipart Real_World
# or everything at once
python run_officehome.py --all --source Art --targets Clipart Real_World
```

**Domain-generalization baselines**

```bash
python baselines/dg_exp.py            # settings in baselines/config.yaml
```

**Domain similarity and evaluation**

```bash
python analysis/domain_similarity.py  # FID, CKA, EMD between domains
python analysis/evaluation.py --data_root /path/to/PACS --output_dir ./results
```

Circuits are saved as pickled `networkx` graphs and can be rendered as interactive HTML with
`pyvis` (see [`docs/assets/circuit_layered.html`](docs/assets/circuit_layered.html)).

## Citation

```bibtex
@misc{banerjee2026circuitalignmentpredictood,
      title={Can Circuit Alignment Predict OOD Generalization?}, 
      author={Ayan Banerjee and Abhra Chaudhuri and Josep Llados and Umapada Pal and Anjan Dutta},
      year={2026},
      eprint={2609.31996},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2609.31996}, 
}
```

## License

Released under the [GNU General Public License v2.0](LICENSE).
