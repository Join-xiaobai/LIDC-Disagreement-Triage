# Uncertainty-Calibrated Modeling of Multi-Radiologist Disagreement for Selective Second-Read Triage in Thoracic CT

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](https://pytorch.org/)
[![TRIPOD+AI](https://img.shields.io/badge/Reporting-TRIPOD%2BAI-059669.svg)](https://www.tripod-statement.org/)

Official reproducible codebase, patient-disjoint split manifests, master evaluation tables, and 600 DPI publication figures for:

> **Uncertainty-Calibrated Modeling of Multi-Radiologist Disagreement for Selective Second-Read Triage in Thoracic CT**  
> Wanjun Ma<sup>1,\*</sup>, Xiwei Tang<sup>1</sup>, Yiting Zhou<sup>2</sup>, Wenjun Li<sup>2,\*</sup>  
> <sup>1</sup>School of Computer Science, Hunan First Normal University, Changsha, China  
> <sup>2</sup>School of Computer Science and Technology, Changsha University of Science and Technology, Changsha, China  
> <sup>\*</sup>Corresponding authors: `wanjun@hnfnu.edu.cn`, `2451040831@qq.com`

*(Note: An earlier prototype release is archived under git tag [`v1-archive`](../../tree/v1-archive). The `main` branch hosts the complete leakage-free, multi-cohort dual-track benchmark.)*

---

## Graphical Abstract

![Graphical Abstract](figures/graphical_abstract.png)

---

## Key Methodological & Clinical Informatics Findings

1. **Leakage-Free Cohort Audit (`N = 2,651` nodules, `1,010` patients in LIDC-IDRI):**
   - Strictly separates single-reader detection-only nodules (`R = 1`, `n = 771`, `29.1%`) from multi-reader malignancy characterization (`R >= 2`, `n = 1,880` nodules across `803` CT series and `796` patients; strict patient-disjoint 70/10/20 split).
   - Quantifies a **9.8-fold mechanical inflation** in unadjusted nodule-level conflict (`3.7%` at `R = 2` to `36.2%` at `R = 4`) versus a stable unbiased pairwise major-disagreement rate (`19.6%`, range `14.3%–23.3%`).
2. **Uncertainty Decomposition & Unconstrained *Ordinal-Var-KL*:**
   - Standard evidential epistemic vacuity (`K/S`) performs at chance for inter-radiologist disagreement (`AUROC 0.4536` in B1 / `0.4999` in B2), confirming that expert disagreement is **aleatoric ordinal dispersion** rather than out-of-distribution input.
   - Enforcing the standard Dirichlet floor ($\alpha_k \ge 1$) degrades pure-CT Radiomics-38 discrimination by `-0.0873` AUROC (`0.6470` vs. `0.7343`). Removing this floor via unconstrained ***Ordinal-Var-KL*** achieves `0.7383` AUROC (`Deep-Ensemble`, `P < 0.001` vs. Det-CE `0.5719`; `P = 0.014` vs. LightGBM `0.6874`) with tight calibration (`Soft-ECE 0.0172–0.0453`).
3. **Dual-Level Selective Second-Read Triage (Zero Ground-Truth Replacement):**
   - **Instance-Level Active Second-Read Loop (Track 2, `n = 1,213` test episodes):** Deferring the top `20%` highest ordinal-variance reports to an **actual held-out second LIDC radiologist** captures **`49.0%`** of major disagreements (**`3.45×`** the conventional rule of double-reading indeterminate score-3 reports, `14.2%`). At `30%` budget, capture reaches **`63.9%`** and lowers strictly unseen remaining-panel (`R >= 3`) MSE from `1.1577` to **`0.9117`**.
   - **Profile-Level Interpretable CART Audit:** A depth-3 decision tree (fit strictly on Train+Cal) stratifies held-out Test major-disagreement risk across a **`+50.7 pp`** spread (`95% CI [36.7, 63.6]`, `P < 0.001`): non-spiculated suspicious nodules (`score 5, spic <= 3`: **`76.8%`**; `score 4, spic <= 3`: **`58.3%`**) vs. subtle score-3 nodules (**`26.1%`**, `0.0%` direct cross-camp conflict).
4. **Cross-Vendor Generalization, Official Pathology, & Deployment Safety Guardrails:**
   - **4-Vendor Zero-Shot LOMO (Pure CT):** Consistently beats Det-CE by `+0.130` to `+0.293` AUROC across GE (`0.6814`), Siemens (`0.6685`), Philips (`0.6736`), and Toshiba (`0.7754`).
   - **Official LIDC Biopsy/Surgery Pathology (`n = 112` patients):** Pure CT malignancy AUROC (`0.7602`) matches 4-radiologist consensus (`0.7481`). Crucially, visual disagreement uncertainty does **not** detect unanimous radiologist pathology errors (`AUROC 0.311–0.406`), establishing a governance boundary: peer-review triage only, never standalone biopsy exemption.
   - **Zero-Shot External Cohorts:** On SPIE-AAPM LUNGx (`n = 73` Philips CT pathology nodules), 3D ResNetLite (`Soft-KL`) generalizes strongest (`AUROC 0.7177` vs. 2.5D `0.6824` and Radiomics-38 `0.5811`). On NSCLC-Radiomics-Interobserver1 (`n = 21` Stage III tumors, `157×` larger median volume), tumor-scale shift inverts spatial Dice correlation (`rho = -0.6961, P = 0.0005`), motivating an automated `3–30 mm` Fleischner size gate.

---

## Study Overview (Figure 1)

![Figure 1: End-to-End Leakage-Free Study Framework](figures/fig1_study_framework.png)

---

## Summary of Main Benchmark Results

### Track 1 (Pure Pre-Read CT, Zero Radiologist Input; `N = 1,880` `R >= 2` Nodules, `374` Test)

| Model Family | Uncertainty Head | Gap>=2 AUROC | Conflict AUROC | Soft-ECE | EMD | MSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Radiomics-38 | Det-CE (Entropy) | 0.5719 ± 0.0147 | 0.5607 | 0.1843 | 0.5072 | 0.2467 |
| Radiomics-38 | Hetero-Gauss | 0.5756 ± 0.0188 | 0.4976 | 0.2450 | **0.4859** | **0.2235** |
| Radiomics-38 | Dirichlet ($\alpha \ge 1$ floor) | 0.6470 ± 0.0092 | 0.5684 | 0.0395 | 0.5194 | 0.2587 |
| Radiomics-38 | LightGBM | 0.6874 ± 0.0069 | 0.6691 | 0.0509 | 0.5163 | 0.2337 |
| Radiomics-38 | Soft-KL | 0.7129 ± 0.0151 | 0.6509 | 0.0482 | 0.4977 | 0.2414 |
| 2.5D ResNet34d | Soft-KL (3-seed Ens) | 0.6764 | 0.6430 | **0.0172** | 0.5478 | 0.2696 |
| 3D ResNetLite | Soft-KL (3-seed Ens) | 0.6961 | 0.6622 | 0.0212 | 0.5219 | 0.2525 |
| **Radiomics-38 (Ours)** | **Ordinal-Var-KL** | 0.7343 ± 0.0220 | 0.6813 | 0.0439 | 0.4946 | 0.2400 |
| **Radiomics-38 (Ours)** | **Deep-Ensemble (OrdVar-KL)** | **0.7383 ± 0.0066** | 0.6843 | 0.0453 | 0.4903 | 0.2337 |
| **Pure CT Late-Ens (Ours)** | **Cal-Weighted (`0.80/0.14/0.06`)** | 0.7362 | **0.6882** | 0.0301 | 0.4966 | 0.2297 |

### Track 2 (Single-Reader-to-Second-Read & Clean Multimodal Fusion; `1,213` Test Episodes)

| Setting | Best Model | Gap>=2 AUROC | Conflict AUROC | Soft-ECE | MSE / AURC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **B1 (R1 Morph Only, 13 feat)** | **Ordinal-Var-KL / Deep-Ensemble (Ours)** | **0.7236** / 0.7221 | 0.7122 / **0.7127** | 0.0361 / 0.0372 | R1 AURC 0.7175 / **0.7165** |
| **B2 (R1 Full Report, 14 feat)** | Evidential-Dirichlet / **Deep-Ensemble (OrdVar-KL, Ours)** | **0.7911** / 0.7865 | 0.7258 / **0.7548** | 0.0399 / **0.0343** | R1 AURC 0.5751 / **0.5659** |
| **MM-B1 Clean (CT + R1 Morph, 51 feat)** | **Deep-Ensemble (OrdVar-KL, Ours)** | **0.7392 ± 0.0030** | **0.7127** | **0.0233** | MSE **0.2971** |
| **MM-B2 Clean (CT + R1 Full, 52 feat)** | LightGBM / **Deep-Ensemble (OrdVar-KL, Ours)** | **0.7899** / 0.7570 | **0.7181** / 0.7148 | 0.0440 / **0.0284** | MSE 0.3237 / **0.3003** |

---

## Repository Structure

```text
LIDC-Disagreement-Triage/
├── code/
│   ├── v2_phase1_leakage_free_audit.py              # Track 2 single-reader benchmark, uncertainty decomposition & real 2nd-read simulation
│   ├── v2_phase1_add_ordvarkl.py                    # Track 2 single-reader evaluation of unconstrained Ordinal-Var-KL & 5-member Deep-Ensemble (Ours)
│   ├── v2_phase2a_stream_extract.py                 # NCI IDC S3 streaming extraction of 803 LIDC CT series (64^3 1mm isotropic + Radiomics-38)
│   ├── v2_phase2a_external_extract.py               # Matching extraction for SPIE-AAPM LUNGx (n=73) & NSCLC-Interobserver1 (n=21)
│   ├── v2_phase2b_full_gpu_pipeline.py              # Track 1 & 2 full GPU training (Radiomics-38, 2.5D ResNet34d, 3D ResNetLite, 4-vendor LOMO, pathology)
│   ├── v2_phase2c_clean_polish.py                   # Unconstrained Ordinal-Var-KL, 3-seed Soft-KL CNNs, clean multimodal fusion, external validation & Grad-CAM
│   ├── v2_profile_tree_and_table1.py                # Table 1 baseline cohort stats & depth-3 CART profile tree auditing
│   ├── v2_generate_fig1_framework.py                # 600 DPI Figure 1 (study framework) & Graphical Abstract
│   ├── v2_generate_figures_and_tables.py            # 600 DPI Figures 2, 4, 5, 6 & single-source LaTeX macros
│   └── v2_generate_fig6_and_graphical_abstract.py   # 600 DPI Figure 3 (profile decision tree)
├── data/
│   ├── patient_splits.json                          # Exact patient-disjoint 70/10/20 split manifest (1,010 patients, seed=20260921)
│   └── nodules_metadata.csv                         # Full 2,651-nodule LIDC-IDRI metadata table
├── results/
│   ├── PHASE1_LEAKAGE_FREE_RESULTS.json             # Track 2 decomposition, bootstrap CIs & real second-read triage metrics
│   ├── PHASE2B_MASTER_RESULTS.json                  # Full GPU Track 1, LOMO & pathology metrics
│   ├── PHASE2C_POLISH_RESULTS.json                  # Unconstrained Ordinal-Var-KL, clean multimodal, LUNGx/NSCLC & Grad-CAM metrics
│   ├── TABLE1_AND_PROFILE_TREE.json                 # Table 1 cohort characteristics & 7-profile CART tree audit
│   ├── results_master.json                          # Consolidated single-source master metrics JSON
│   └── fig5_real_gradcam_softkl.npz                 # Real 2.5D Soft-KL ResNet34d Grad-CAM inference arrays
├── figures/                                         # All 600 DPI manuscript figures (fig1–fig6 + graphical_abstract)
├── requirements.txt
└── LICENSE
```

---

## Reproduction Workflow

### 1. Environment Setup

```bash
pip install -r requirements.txt
```

### 2. Public Imaging Datasets (TCIA / NCI IDC)

All imaging cohorts are publicly accessible without institutional restrictions:
- **LIDC-IDRI**: DOI [`10.7937/K9/TCIA.2015.LO9QL9SX`](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX) (streamed via NCI IDC S3)
- **SPIE-AAPM LUNGx**: DOI [`10.7937/K9/TCIA.2015.UZLSU3FL`](https://doi.org/10.7937/K9/TCIA.2015.UZLSU3FL)
- **NSCLC-Radiomics-Interobserver1**: DOI [`10.7937/tcia.2019.cwvlpd26`](https://doi.org/10.7937/tcia.2019.cwvlpd26)

### 3. Running the Pipelines & Regenerating Figures

```bash
# Phase 1: Zero-leakage cohort audit, Track 2 decomposition, and real second-read simulation
python code/v2_phase1_leakage_free_audit.py

# Phase 2A: Stream LIDC-IDRI (803 R>=2 CT series) and external cohorts into 64^3 1mm isotropic crops + Radiomics-38
python code/v2_phase2a_stream_extract.py
python code/v2_phase2a_external_extract.py

# Phase 2B–2C: Full Track 1 / Track 2 GPU benchmarks, Ordinal-Var-KL, 4-vendor LOMO, official pathology & external validation
python code/v2_phase2b_full_gpu_pipeline.py
python code/v2_phase2c_clean_polish.py

# Table 1 cohort audit & depth-3 CART profile decision tree
python code/v2_profile_tree_and_table1.py

# Regenerate all 600 DPI manuscript figures from results/
python code/v2_generate_fig1_framework.py --results_dir results --out_dir figures
python code/v2_generate_figures_and_tables.py --results_dir results --writing_dir figures --figures_only
```

---

## Publication Figures (600 DPI)

| Figure | Description | File |
| :--- | :--- | :--- |
| **Graphical Abstract** | Visual summary of leakage-free audit, *Ordinal-Var-KL*, dual-level triage, and guardrails | [`figures/graphical_abstract.png`](figures/graphical_abstract.png) |
| **Figure 1** | End-to-end leakage-free dual-track study framework | [`figures/fig1_study_framework.png`](figures/fig1_study_framework.png) |
| **Figure 2** | Cohort confounding audit (`a–b`), uncertainty decomposition (`c`), and real 2nd-read triage (`d–e`) | [`figures/fig2_audit_decomp_triage.png`](figures/fig2_audit_decomp_triage.png) |
| **Figure 3** | Track 2 profile-level interpretable CART decision tree & held-out test risk stratification | [`figures/fig3_profile_decision_tree.png`](figures/fig3_profile_decision_tree.png) |
| **Figure 4** | Full-cohort Track 1 pure pre-read CT & Track 2 clean multimodal benchmarks | [`figures/fig4_purect_and_multimodal_benchmark.png`](figures/fig4_purect_and_multimodal_benchmark.png) |
| **Figure 5** | 4-vendor LOMO generalization, acquisition subgroups, official pathology, and external LUNGx | [`figures/fig5_generalization_lomo_pathology_external.png`](figures/fig5_generalization_lomo_pathology_external.png) |
| **Figure 6** | Cross-vendor real-inference 2.5D Soft-KL ResNet34d Grad-CAM case studies | [`figures/fig6_real_gradcam_cases.png`](figures/fig6_real_gradcam_cases.png) |

---

## License

This project is released under the [MIT License](LICENSE). All imaging datasets remain governed by their respective TCIA/NCI IDC open data use agreements.
