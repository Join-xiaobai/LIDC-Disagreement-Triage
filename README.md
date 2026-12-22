# Breaking the Dirichlet Floor: Dispersion-Regularized Uncertainty Modeling for Multi-Annotator Visual Ambiguity

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](https://pytorch.org/)

Official reproducible codebase, patient-disjoint split manifests, 5-seed full-convergence JSON/NPZ benchmarks, complexity & GPU latency profiles, and 600 DPI publication figures for:

> **Breaking the Dirichlet Floor: Dispersion-Regularized Uncertainty Modeling for Multi-Annotator Visual Ambiguity**  
> Wanjun Ma<sup>1,\*</sup>, Ding Deng<sup>1</sup>, Mingxuan He<sup>1</sup>, Yiting Zhou<sup>2</sup>, Wei Shi<sup>3,\*</sup>  
> <sup>1</sup>School of Computer Science, Hunan First Normal University, Changsha 410205, Hunan, China  
> <sup>2</sup>School of Computer Science and Technology, Changsha University of Science and Technology, Changsha 410114, Hunan, China  
> <sup>3</sup>School of Artificial Intelligence, Changsha Medical University, Changsha 410219, Hunan, China  
> <sup>\*</sup>Corresponding authors: `wanjun@hnfnu.edu.cn`, `shiwei@csmu.edu.cn`

*(Previous project milestones are preserved under git tags [`v1-archive`](../../tree/v1-archive) and [`v2-archive`](../../tree/v2-archive). The `main` branch hosts the complete cross-domain DispKL + MGA-Net benchmark and supplementary sensitivity/calibration suite.)*

---

## Overview & Framework (Figure 1)

![Unified Framework and MGA-Net](figures/fig1_framework.png)

### Key Contributions

1. **Theorem 1 (Dirichlet Floor Distortion):** Under the canonical evidential parameterization $\alpha_k = e_k + 1$ with vacuity $u = K/S$, the predictive mean follows the convex mixture $\hat{p} = (1-u)q + u\bar{p}_U$. On ordinal rating scales $\{1,\dots,5\}$, this floor simultaneously inflates unanimous extreme-class variance to $\mathrm{Var}_U(u) = 6u - 4u^2$ and compresses bimodal conflict variance to $\mathrm{Var}_C(u) = 4 - 2u$, quadratically collapsing the ordinal separation margin to $\Delta_{\mathrm{ord}}(u) = 4(1-u)^2$ (verified numerically to $1.33 \times 10^{-15}$).
2. **Floor-Free Dispersion-Regularized KL (*DispKL*):** Eliminates the $\alpha_k \ge 1$ floor and supervises both the full soft distribution and geometry-matched dispersion moments (normalized entropy & Gini dispersion for nominal tasks; ordinal variance, 1-Wasserstein EMD, and mean alignment for ordinal scales) with a lightweight auxiliary dispersion residual head (`+9,313` params / `+0.031%` on Swin-Tiny MGA-Net; single-pass `14.93 ms/sample` on RTX 2080 Ti).
3. **Multi-Scale Gated Cross-Modal Attention (*MGA-Net*):** Fuses a tri-planar 2.5D Swin-Tiny transformer, a GPU morphological perilesional ring encoder, a 3D volumetric CNN, and standardized 38-D radiomics under modality dropout ($p=0.15$). Pure visual `MGA-Visual-3D` already matches or exceeds 38-D radiomics on Direct-Conflict AUROC (`0.7201` vs. `0.7005`), variance correlation (`0.4033` vs. `0.3950`), EMD (`0.5000` vs. `0.5032`), and Consensus AUC (`0.8598` vs. `0.8395`).
4. **Cross-Domain 5-Seed Verification, Complexity/Sensitivity Profiling & Spatial–Semantic Audit:** Validated across 5 full-convergence random seeds (`42, 102, 202, 302, 402`) on CIFAR-10H (DINOv3-ConvNeXt-Tiny & ResNet34d), FER+ (ConvNeXtV2-Tiny), LIDC-IDRI ($n=1,880$), 4-vendor Leave-One-Manufacturer-Out (LOMO), external SPIE-AAPM LUNGx ($n=73$), and NSCLC-Radiomics-Interobserver1 ($n=21$), revealing near-zero coupling between spatial contour disagreement ($1-\text{Dice}$) and semantic malignancy disagreement ($\rho_{\text{partial}} = -0.040$).

---

## Summary of 5-Seed Experimental Results

### 1. Natural-Image Multi-Annotator Benchmarks (Table 1 / Figure 3)

| Objective | CIFAR-10H (DINOv3-ConvNeXt-Tiny) DisAUROC / KL / Soft-ECE | CIFAR-10H (ResNet34d) DisAUROC / KL / Soft-ECE | FER+ (ConvNeXtV2-Tiny) DisAUROC / KL / Soft-ECE |
| :--- | :---: | :---: | :---: |
| Hard-CE | `0.7476 ± 0.0110` / `0.3712` / `0.0686` | `0.7330 ± 0.0080` / `0.3976` / `0.0725` | `0.8026 ± 0.0040` / `0.5790` / `0.0977` |
| Label-Smoothing | `0.6752 ± 0.0079` / `0.3510` / `0.0884` | `0.6698 ± 0.0077` / `0.3563` / `0.0906` | `0.7779 ± 0.0038` / `0.4090` / `0.0720` |
| Deep-Ensemble | `0.7920 ± 0.0074` / `0.2994` / `0.0480` | `0.7852 ± 0.0063` / `0.3082` / `0.0522` | `0.8149 ± 0.0030` / `0.4651` / `0.0721` |
| CrowdLayer-CM | `0.7802 ± 0.0065` / `0.3127` / `0.0558` | `0.7706 ± 0.0045` / `0.3199` / `0.0557` | `0.8477 ± 0.0029` / `0.3536` / `0.0258` |
| Soft-KL | `0.8229 ± 0.0085` / `0.2286` / `0.0161` | `0.8278 ± 0.0042` / `0.2202` / `0.0138` | `0.8403 ± 0.0024` / `0.3119` / `0.0156` |
| EDL (NeurIPS 2018) | `0.7526 ± 0.0149` / `0.3435` / `0.1303` | `0.7556 ± 0.0110` / `0.3316` / `0.1258` | `0.8373 ± 0.0037` / `0.3991` / `0.1190` |
| R-EDL (ICLR 2024) | `0.8392 ± 0.0077` / `0.2279` / `0.0211` | `0.8405 ± 0.0030` / `0.2229` / `0.0185` | `0.8445 ± 0.0024` / `0.3143` / `0.0162` |
| F-EDL (NeurIPS 2025) | `0.8107 ± 0.0088` / `0.2759` / `0.0891` | `0.7998 ± 0.0056` / `0.2747` / `0.0885` | **`0.8565 ± 0.0023`** / `0.3584` / `0.0789` |
| MPU-EDL (ICLR 2026) | `0.8168 ± 0.0068` / `0.2336` / `0.0217` | `0.8194 ± 0.0043` / `0.2271` / `0.0219` | `0.8550 ± 0.0014` / `0.3144` / `0.0177` |
| ED-PLL (CVPR 2026) | `0.7795 ± 0.0117` / `0.2899` / `0.0956` | `0.7797 ± 0.0081` / `0.2869` / `0.0926` | `0.8319 ± 0.0011` / `0.3694` / `0.0968` |
| **DispKL (Ours)** | **`0.8470 ± 0.0057`** / **`0.2149`** / **`0.0121`** | **`0.8466 ± 0.0056`** / **`0.2062`** / **`0.0093`** | `0.8483 ± 0.0015` / **`0.3049`** / **`0.0129`** |

### 2. Volumetric Thoracic CT — LIDC-IDRI 14-Objective SOTA Benchmark on Swin-Tiny MGA-Net (Table 3 / Figure 4)

| Objective | DisAUROC | Direct-Conflict AUROC | Variance Spearman $\rho$ | Selective Risk (AURC $\downarrow$) | RTX 2080 Ti Latency (ms) | Bootstrap $p$ vs. DispKL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Hard-CE | `0.6790 ± 0.0171` | `0.6594` | `0.2867` | `0.2749` | `14.74` | `0.016` |
| MC-Dropout ($T=15$) | `0.6801 ± 0.0138` | `0.6656` | `0.2994` | `0.2755` | `217.22` | — |
| Deep-Ensemble ($5\times$) | `0.6760 ± 0.0102` | `0.6645` | `0.2921` | `0.2860` | `72.28` | `0.014` |
| Soft-KL | `0.7105 ± 0.0068` | `0.7037` | `0.3653` | `0.2587` | `14.80` | `0.020` |
| CORAL | `0.7214 ± 0.0052` | `0.7082` | `0.3863` | `0.2572` | `14.71` | — |
| CORN | `0.7169 ± 0.0079` | `0.7024` | `0.3802` | `0.2591` | `14.72` | — |
| EDL (NeurIPS 2018) | `0.6346 ± 0.0132` | `0.6197` | `0.2136` | `0.3055` | `14.72` | `< 0.001` |
| R-EDL (ICLR 2024) | `0.6883 ± 0.0155` | `0.6673` | `0.3108` | `0.2704` | `14.77` | `0.024` |
| F-EDL (NeurIPS 2025) | `0.6324 ± 0.0080` | `0.6186` | `0.2072` | `0.3081` | `15.04` | `< 0.001` |
| MPU-EDL (ICLR 2026) | `0.6122 ± 0.0110` | `0.5944` | `0.1753` | `0.3189` | `14.85` | `0.004` |
| ED-PLL (CVPR 2026) | `0.6000 ± 0.0074` | `0.5852` | `0.1518` | `0.3282` | `14.70` | `< 0.001` |
| **DispKL (Ours)** | **`0.7313 ± 0.0073`** | **`0.7163`** | **`0.3985`** | **`0.2484`** | **`14.93`** | — |

### 3. Cross-Scanner 4-Vendor LOMO & Zero-Shot External SPIE-AAPM LUNGx (Table 4 / Figure 5)

| Objective | GE ($1105$) | Philips ($191$) | Siemens ($440$) | Toshiba ($144$) | Macro Avg | Weighted Avg | LUNGx ($n=73$) Pathology AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Hard-CE | `0.6397` | `0.6052` | **`0.6901`** | `0.6869` | `0.6555` | `0.6516` | `0.6194` |
| EDL | `0.6115` | `0.6190` | `0.6884` | `0.7183` | `0.6593` | `0.6384` | `0.6276` |
| F-EDL | `0.5891` | **`0.6573`** | `0.6063` | `0.6887` | `0.6354` | `0.6077` | `0.6389` |
| **DispKL (Ours)** | **`0.6706`** | `0.6472` | `0.6834` | **`0.7292`** | **`0.6826`** | **`0.6757`** | **`0.6494`** |

### 4. Dispersion Weight $\lambda_{\text{disp}}$ Sensitivity & Calibration / Risk–Coverage (Table S7 / Figure S1)

| Setting (Swin-Tiny MGA-Net, 5 seeds) | DisAUROC $\uparrow$ | ConfAUROC $\uparrow$ | VarRho $\uparrow$ | EMD $\downarrow$ | AURC $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $\lambda_{\text{disp}} = 0.00$ (Soft-KL) | `0.7008 ± 0.0164` | `0.6738 ± 0.0151` | `0.3371` | `0.5061` | `0.2727` |
| $\lambda_{\text{disp}} = 0.10$ | `0.7171 ± 0.0083` | `0.6869 ± 0.0133` | `0.3688` | `0.4998` | `0.2566` |
| $\lambda_{\text{disp}} = 0.20$ | `0.7203 ± 0.0110` | `0.7043 ± 0.0125` | `0.3816` | `0.5066` | `0.2558` |
| **$\lambda_{\text{disp}} = 0.35$ (Default DispKL)** | **`0.7313 ± 0.0073`** | `0.7163 ± 0.0118` | `0.3985` | `0.5021` | **`0.2484`** |
| $\lambda_{\text{disp}} = 0.60$ | `0.7305 ± 0.0087` | **`0.7168 ± 0.0198`** | **`0.3998`** | **`0.4991`** | `0.2512` |
| $\lambda_{\text{disp}} = 1.00$ | `0.7219 ± 0.0100` | `0.7064 ± 0.0103` | `0.3883` | `0.5030` | `0.2565` |

![Calibration Reliability and Selective Risk-Coverage](figures/figS1_calibration_risk_coverage.png)

---

## Repository Structure

```text
.
├── code/
│   ├── objectives.py                       # Unified implementations of DispKL and 13 competing objectives (incl. 2024–2026 SOTA)
│   ├── exp1_theory_dirichlet_snr.py        # Theorem 1 machine-precision check & controlled 6-level SNR sweep
│   ├── exp2_natural_benchmarks.py          # CIFAR-10H & FER+ 5-seed full-convergence benchmark
│   ├── exp3_lidc_mganet_sota.py            # LIDC-IDRI Swin-Tiny MGA-Net ablation, 14-objective SOTA, LOMO & external evaluation
│   ├── exp4_spatial_semantic_audit.py      # Cohort-wide (n=1,880) spatial–semantic decoupling & Swin-Tiny dual-head Grad-CAM
│   ├── exp5_cviu_sensitivity_and_curves.py # Single-GPU latency profiling, 5-seed lambda_disp sweep & curve extraction
│   ├── profile_complexity.py               # Exact total/trainable params & single-sample GFLOPs (PyTorch FlopCounterMode)
│   ├── generate_fig1_v2.py                 # Generates 600 DPI Framework Figure 1 with real CIFAR-10H & LIDC-IDRI samples
│   ├── generate_cviu_figures.py            # Generates Figures 2–6 at 600 DPI from results/
│   ├── generate_figS1.py                   # Generates 600 DPI Supplementary Figure S1 (Reliability & Risk-Coverage)
│   └── run_all_experiments.sh              # End-to-end 5-seed reproduction launcher
├── data/
│   ├── nodules_metadata.csv                # LIDC-IDRI cohort metadata manifest (N=2,651; R>=2 n=1,880)
│   └── patient_splits.json                 # Strict patient-disjoint 70/10/20 Train/Cal/Test splits
├── results/
│   ├── exp1_theory_snr.json
│   ├── exp2_cifar10h_convnext_tiny.json
│   ├── exp2_cifar10h_resnet34d.json
│   ├── exp2_ferplus_convnextv2_tiny.json
│   ├── exp3_lidc_master.json
│   ├── exp4_spatial_semantic_audit.json
│   ├── exp5_cviu_sensitivity_latency.json
│   ├── exp5_curves_data.npz
│   ├── exp_complexity_profile.json
│   ├── fig1_real_samples.npz
│   └── fig6_attribution_cases.npz
├── figures/
│   ├── fig1_framework.png
│   ├── fig2_theory_snr.png
│   ├── fig3_natural_benchmarks.png
│   ├── fig4_lidc_sota_ablation.png
│   ├── fig5_generalization_lomo.png
│   ├── fig6_spatial_semantic_audit.png
│   └── figS1_calibration_risk_coverage.png
├── requirements.txt
└── LICENSE
```

---

## Quick Start & Reproduction

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify Theorem 1 & controlled SNR sweep (CPU only)
python3 code/exp1_theory_dirichlet_snr.py results

# 3. Profile exact parameters & GFLOPs
python3 code/profile_complexity.py

# 4. Regenerate Figures 2–6 and Supplementary Figure S1 (600 DPI PNG) from verified outputs
python3 code/generate_cviu_figures.py --results-dir results --out-dir figures
python3 code/generate_figS1.py --npz results/exp5_curves_data.npz --out figures/figS1_calibration_risk_coverage.png

# 5. Run full 5-seed natural-image + volumetric CT + sensitivity/latency suite (requires datasets & GPU)
DATA_DIR=/path/to/datasets CT_CACHE_DIR=/path/to/ct_cache bash code/run_all_experiments.sh
```

### Public Datasets
- **CIFAR-10H:** [jcpeterson/cifar-10h](https://github.com/jcpeterson/cifar-10h)
- **FER+:** [microsoft/FERPlus](https://github.com/microsoft/FERPlus)
- **LIDC-IDRI:** TCIA DOI [`10.7937/K9/TCIA.2015.LO9QL9SX`](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX)
- **SPIE-AAPM LUNGx:** TCIA DOI [`10.7937/K9/TCIA.2015.UZLSU3FL`](https://doi.org/10.7937/K9/TCIA.2015.UZLSU3FL)
- **NSCLC-Radiomics-Interobserver1:** TCIA DOI [`10.7937/tcia.2019.cwvlpd26`](https://doi.org/10.7937/tcia.2019.cwvlpd26)

---

## License

This project is released under the [MIT License](LICENSE).
