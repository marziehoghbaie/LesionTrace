<p align="center">
  <img src="Figures/LesionTrace-Logo.png" alt="LesionTrace logo" width="600">
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-1.13.0-orange.svg" alt="PyTorch"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
  <!-- <a href="https://arxiv.org/abs/XXXX.XXXXX"><img src="https://img.shields.io/badge/arXiv-XXXX.XXXXX-red?logo=arXiv&logoColor=white" alt="arXiv"></a> -->
</p>

<p align="center">
  <b>Weakly supervised lesion change detection for longitudinal retinal OCT</b>
</p>

LesionTrace is a weakly supervised change detection model for longitudinal retinal OCT. It produces spatially grounded lesion and change maps as interpretable outputs, together with a pair-level disease activity prediction.

---

## Overview

LesionTrace bridges the complementary limitations of segmentation-based and pair-level change detection approaches by jointly producing:

- **Per-visit lesion maps** $\mathbf{M}_t$ and $\mathbf{M}_{t+1}$ highlight lesion regions at each visit.
- **Content change map** $\mathbf{E}_{\text{content}}$ highlights changes in lesion appearance within regions where the lesion persists across visits.
- **Extent change map** $\mathbf{E}_{\text{extent}}$ highlights regions where lesions appear or resolve between visits.
- **Pair-level change prediction** $\hat{y} \in \lbrace\text{Reduced}, \text{Stable}, \text{Increased}\rbrace$ gives the predicted change class for the B-scan pair.

<p align="center">
  <img src="Figures/LesionTrace-LesionTrace.png" alt="LesionTrace overview" width="500">
</p>

<!--
## Method

LesionTrace comprises four learnable components:

| Component | Description |
|---|---|
| **Lesion scorer** | Lightweight MLP supervised by pseudo-lesion masks $\tilde{\mathbf{M}}_t$ via $\mathcal{L}_{\text{map}}$ |
| **Local lesion-aware pathway** | Lesion-masked cross-attention decomposing change into content $\cap$ and extent $\triangle$ |
| **Global progression-aware pathway** | CLS cross-attention producing change vector $\Delta\mathbf{g}$, supervised by $\mathcal{L}_{\text{dir}}$ |
| **Classification head** | Combines local and global representations to predict $\hat{y}$ |

### Training Strategy

LesionTrace uses a two-phase training strategy:

1. **Pseudo-lesion mask preparation**: PiPViT is trained on AMD-Mix and applied to the MARIO training set to generate per-visit pseudo-lesion masks $\tilde{\mathbf{M}}_t$.
2. **Change detection training**: LesionTrace is trained end-to-end using pseudo-lesion masks and pair-level change labels.

At inference, only LesionTrace is required.
-->

---

## Requirements

Key dependencies:

- Python >= 3.8
- torch == 1.13.0
- torchvision == 0.14.0
- timm == 0.4.12

---

## Installation

```bash
git clone https://github.com/marziehoghbaie/LesionTrace.git
cd LesionTrace
pip install -r requirements.txt
```

---

## Dataset Preparation

LesionTrace is trained and evaluated on the [MARIO challenge dataset](https://youvenz.github.io/MARIO_challenge.github.io/).

---

## Training

```bash
python LesionTrace/main/Smain.py --config_path LesionTrace/config/Train/LesionChangeDetector.yaml
```

Entry point: [`Smain.py`](LesionTrace/main/Smain.py) · Config: [`Train/LesionChangeDetector.yaml`](LesionTrace/config/Train/LesionChangeDetector.yaml)

---

## Evaluation

> **Note:** The evaluation code is coming soon.

### Change Classification (MARIO)

```bash
python LesionTrace/main/Smain.py --config_path LesionTrace/config/Test/LesionChangeDetector.yaml
```

Reports macro F1, Kendall rank correlation (RK), specificity, and the aggregate average score.

### Spatial Localisation (TREND / CSC)

Reports AUPRC and Dice coefficient for visit-level lesion maps and pair-level change maps.

---

## Results

### Change Classification on MARIO

Coming soon.

<!--
| Model | F1 (macro) | RK corr. | Specificity | Average |
|---|---|---|---|---|
| Yiding Hao | **0.839** | **0.761** | **0.922** | **0.841** |
| Beltrán-Carrero et al. | 0.832 | 0.758 | 0.906 | 0.832 |
| **LesionTrace (ours)** | 0.833 | 0.754 | 0.912 | 0.833 |
-->

### Spatial Localisation on TREND and CSC

Coming soon.

<!--
| Model | TREND AUPRC | CSC AUPRC |
|---|---|---|
| Best baseline | 0.045 | 0.118 |
| **LesionTrace (ours)** | **0.144** | **0.266** |
-->

---

## Model Weights

Coming soon.

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{LesionTrace2025,
  title   = {LesionTrace},
  author  = {Oghbaie, Marzieh and others},
  journal = {},
  year    = {2025}
}
```

---

## Acknowledgements

This work uses [PiPViT](https://github.com/marziehoghbaie/PiPViT/tree/main) for pseudo-lesion mask generation and [RetFiner](https://github.com/ronnief1/RetFiner) for backbone initialisation. The MARIO challenge dataset is described in [Zeghlache et al. 2025](https://arxiv.org/abs/2501.xxxxx).

For the baselines, we used the repositories listed in [Baseline_readme.md](Baselines/Baseline_readme.md).