#!/usr/bin/env python3
"""
Generate publication-grade 600 DPI Figure 1 (Full Study Overview & Dual-Track
Leakage-Free Clinical Informatics Framework) and upgraded Graphical Abstract.

100% grounded in verified v2 results and real LIDC-IDRI CT slices
(fig5_real_gradcam_softkl.npz).
"""

import os
import gc
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "figure.dpi": 150,
    "savefig.dpi": 600,
})


def box(ax, x, y, w, h, fc="#FFFFFF", ec="#334155", lw=0.85, r=0.008, zorder=3, alpha=1.0):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder, alpha=alpha
    )
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.2, ms=10.5, zorder=5):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=0.52,head_width=0.30",
        mutation_scale=ms, color=color, linewidth=lw, zorder=zorder
    )
    ax.add_patch(a)
    return a


def band_header(ax, x, y, w, h, title, bg, edge, title_color):
    box(ax, x, y, w, h, fc=bg, ec=edge, lw=1.1, r=0.010, zorder=1)
    ax.text(
        x + 0.012, y + h - 0.014, title,
        ha="left", va="top", fontsize=7.9, fontweight="bold",
        color=title_color, zorder=4
    )


def generate_fig1_framework(results_dir, out_dir):
    npz = np.load(os.path.join(results_dir, "fig5_real_gradcam_softkl.npz"), allow_pickle=True)
    ct_slice = npz["direct_conflict_1_slice"]
    ct_cam = npz["direct_conflict_1_cam"]

    fig = plt.figure(figsize=(10.6, 7.6))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # =========================================================================
    # PANEL A: Multi-Cohort Audit & Zero-Leakage Patient-Disjoint Split
    # =========================================================================
    yA, hA = 0.810, 0.178
    band_header(
        ax, 0.012, yA, 0.976, hA,
        "A.  Multi-Cohort Audit, Confounding Removal & Patient-Disjoint Partitioning (LIDC-IDRI)",
        bg="#EFF6FF", edge="#2563EB", title_color="#1E3A8A"
    )

    box(ax, 0.024, yA + 0.016, 0.162, 0.125, fc="#FFFFFF", ec="#3B82F6", lw=0.85)
    ax.text(0.105, yA + 0.129, "TCIA / IDC LIDC-IDRI", ha="center", va="top", fontsize=6.7, fontweight="bold", color="#1E3A8A")
    ax.text(0.105, yA + 0.101, "1,010 pts | 1,018 CT scans\n2,651 nodules (≥ 3 mm)\n4 vendors: GE, Siemens,\nPhilips, Toshiba",
            ha="center", va="top", fontsize=5.8, color="#1F2937", linespacing=1.34)

    arrow(ax, 0.188, yA + 0.078, 0.210, yA + 0.078, color="#1D4ED8")

    box(ax, 0.213, yA + 0.016, 0.222, 0.125, fc="#FFFFFF", ec="#3B82F6", lw=0.85)
    ax.text(0.324, yA + 0.129, "1. Separate Detection vs. Rating", ha="center", va="top", fontsize=6.6, fontweight="bold", color="#1E3A8A")
    box(ax, 0.222, yA + 0.068, 0.204, 0.036, fc="#F3F4F6", ec="#9CA3AF", lw=0.6, r=0.004, zorder=4)
    ax.text(0.324, yA + 0.086, "R=1: 771 (29.1%) — Excluded (no disagreement)",
            ha="center", va="center", fontsize=5.35, color="#374151", zorder=5)
    box(ax, 0.222, yA + 0.025, 0.204, 0.036, fc="#DBEAFE", ec="#2563EB", lw=0.7, r=0.004, zorder=4)
    ax.text(0.324, yA + 0.043, "R≥2: 1,880 (803 series, 796 pts) — Benchmark",
            ha="center", va="center", fontsize=5.4, fontweight="bold", color="#1E3A8A", zorder=5)

    arrow(ax, 0.437, yA + 0.078, 0.459, yA + 0.078, color="#1D4ED8")

    box(ax, 0.462, yA + 0.016, 0.244, 0.125, fc="#FFFFFF", ec="#3B82F6", lw=0.85)
    ax.text(0.584, yA + 0.129, "2. Remove Reader-Count Confounding", ha="center", va="top", fontsize=6.6, fontweight="bold", color="#1E3A8A")
    ax.text(0.584, yA + 0.101,
            "Unadjusted conflict inflates 9.8× (3.7% → 36.2%)\n"
            "Unbiased pairwise major gap (|rᵢ − rⱼ| ≥ 2):\n"
            "stable 19.6% (14.3%–23.3% across R = 2..4)\n"
            "Targets: 5-class dist. pᵢ & pairwise var. vᵢ",
            ha="center", va="top", fontsize=5.6, color="#1F2937", linespacing=1.34)

    arrow(ax, 0.708, yA + 0.078, 0.730, yA + 0.078, color="#1D4ED8")

    box(ax, 0.733, yA + 0.016, 0.243, 0.125, fc="#FFFFFF", ec="#1D4ED8", lw=0.95)
    ax.text(0.8545, yA + 0.129, "3. Patient-Disjoint Split (Zero Overlap)", ha="center", va="top", fontsize=6.6, fontweight="bold", color="#1E3A8A")
    splits = [
        ("Train (70%): 557 pts | 1,313 nodules", "#DBEAFE", "#1E40AF", yA + 0.086),
        ("Cal (10%): 80 pts | 193 nodules (T* only)", "#E0F2FE", "#0369A1", yA + 0.056),
        ("Test (20%): 159 pts | 374 nod. | 1,213 ep.", "#FEF3C7", "#92400E", yA + 0.026),
    ]
    for txt, sfc, stc, sy in splits:
        box(ax, 0.742, sy - 0.005, 0.225, 0.025, fc=sfc, ec=stc, lw=0.55, r=0.004, zorder=4)
        ax.text(0.8545, sy + 0.0075, txt, ha="center", va="center", fontsize=5.45, fontweight="bold", color=stc, zorder=5)

    # =========================================================================
    # PANEL B: Dual-Track Zero-Leakage Clinical Feature & Model Pipelines
    # =========================================================================
    yB, hB = 0.590, 0.205
    band_header(
        ax, 0.012, yB, 0.976, hB,
        "B.  Dual-Track Leakage-Free Clinical Pipelines: Pre-Read CT (Track 1) vs. Post-Initial-Read Report (Track 2)",
        bg="#F5F3FF", edge="#7C3AED", title_color="#4C1D95"
    )

    # Sub-track 1
    box(ax, 0.024, yB + 0.095, 0.952, 0.074, fc="#FFFFFF", ec="#8B5CF6", lw=0.85)
    box(ax, 0.031, yB + 0.105, 0.145, 0.054, fc="#EDE9FE", ec="#7C3AED", lw=0.7, r=0.005, zorder=4)
    ax.text(0.1035, yB + 0.132, "TRACK 1 (PACS Pre-Read)\nZero Radiologist Input\nN = 1,880 R ≥ 2 Nodules",
            ha="center", va="center", fontsize=5.7, fontweight="bold", color="#4C1D95", linespacing=1.28, zorder=5)

    ax_ct = fig.add_axes([0.193, yB + 0.114, 0.042, 0.046])
    ax_ct.imshow(ct_slice, cmap="gray")
    ax_ct.set_xticks([])
    ax_ct.set_yticks([])
    for sp in ax_ct.spines.values():
        sp.set_edgecolor("#7C3AED")
        sp.set_linewidth(0.8)
    ax.text(0.214, yB + 0.109, "1mm³ HU[-1000,400]", ha="center", va="top", fontsize=4.4, color="#4B5563")

    arrow(ax, 0.177, yB + 0.132, 0.189, yB + 0.132, color="#6D28D9", lw=1.0, ms=7)
    arrow(ax, 0.238, yB + 0.132, 0.258, yB + 0.132, color="#6D28D9", lw=1.1, ms=8)

    t1_models = [
        ("Radiomics-38 (Objective 3D)", "Shape, intensity, GLCM, shell/margin\nOrdVar-KL Deep-Ens (AUROC 0.738)", 0.261, 0.216),
        ("2.5D Tri-Planar ResNet34d", "Axial/coronal/sagittal 128×128×3\n3-seed Soft-KL (AUROC 0.676, ECE 0.017)", 0.493, 0.222),
        ("3D Volumetric ResNetLite", "Isotropic 64×64×64 HU+mask (scratch)\n3-seed Soft-KL (AUROC 0.696, ECE 0.021)", 0.731, 0.236),
    ]
    for title, desc, mx, mw in t1_models:
        box(ax, mx, yB + 0.103, mw, 0.058, fc="#FAF5FF", ec="#A78BFA", lw=0.75, r=0.004, zorder=4)
        ax.text(mx + mw/2, yB + 0.153, title, ha="center", va="top", fontsize=5.9, fontweight="bold", color="#5B21B6", zorder=5)
        ax.text(mx + mw/2, yB + 0.133, desc, ha="center", va="top", fontsize=5.35, color="#374151", linespacing=1.30, zorder=5)

    ax.text(0.485, yB + 0.132, "+", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#6D28D9", zorder=5)
    ax.text(0.723, yB + 0.132, "+", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#6D28D9", zorder=5)

    # Sub-track 2
    box(ax, 0.024, yB + 0.014, 0.952, 0.072, fc="#FFFFFF", ec="#8B5CF6", lw=0.85)
    box(ax, 0.031, yB + 0.023, 0.145, 0.054, fc="#FCE7F3", ec="#BE185D", lw=0.7, r=0.005, zorder=4)
    ax.text(0.1035, yB + 0.050, "TRACK 2 (RIS Post-Read)\nZero Unseen-Reader Leak\n6,088 Episodes (1,213 Test)",
            ha="center", va="center", fontsize=5.65, fontweight="bold", color="#831843", linespacing=1.28, zorder=5)

    arrow(ax, 0.178, yB + 0.050, 0.197, yB + 0.050, color="#BE185D", lw=1.1, ms=8)

    box(ax, 0.200, yB + 0.022, 0.246, 0.056, fc="#FFF1F2", ec="#F43F5E", lw=0.7, r=0.004, zorder=4)
    ax.text(0.323, yB + 0.071, "Single Initial Radiologist (R₁)", ha="center", va="top", fontsize=5.9, fontweight="bold", color="#9F1239", zorder=5)
    ax.text(0.323, yB + 0.051, "B1: 8 R₁ morphology features + volume\nB2: B1 + initial malignancy score r₁",
            ha="center", va="top", fontsize=5.4, color="#374151", linespacing=1.30, zorder=5)

    arrow(ax, 0.448, yB + 0.050, 0.468, yB + 0.050, color="#BE185D", lw=1.1, ms=8)

    box(ax, 0.471, yB + 0.022, 0.254, 0.056, fc="#FFF1F2", ec="#F43F5E", lw=0.7, r=0.004, zorder=4)
    ax.text(0.598, yB + 0.071, "Clean Multimodal Fusion (MM-B1 / B2)", ha="center", va="top", fontsize=5.9, fontweight="bold", color="#9F1239", zorder=5)
    ax.text(0.598, yB + 0.051, "Radiomics-38 + R₁ (no CNN-embed overfit)\nDeep-Ens / LightGBM (AUROC 0.739–0.790)",
            ha="center", va="top", fontsize=5.35, color="#374151", linespacing=1.30, zorder=5)

    arrow(ax, 0.727, yB + 0.050, 0.747, yB + 0.050, color="#BE185D", lw=1.1, ms=8)

    box(ax, 0.750, yB + 0.022, 0.217, 0.056, fc="#FDF2F8", ec="#BE185D", lw=0.75, r=0.004, zorder=4)
    ax.text(0.8585, yB + 0.071, "Target: Unseen Readers R \\ {R₁}", ha="center", va="top", fontsize=5.9, fontweight="bold", color="#831843", zorder=5)
    ax.text(0.8585, yB + 0.051, "Predicts remaining radiologists' rating\ndistribution & major gap |r₁ − r₂| ≥ 2",
            ha="center", va="top", fontsize=5.35, color="#374151", linespacing=1.30, zorder=5)

    # =========================================================================
    # PANEL C: Unconstrained Ordinal-Var-KL vs. Evidential Floor Failure
    # =========================================================================
    yC, hC = 0.398, 0.177
    band_header(
        ax, 0.012, yC, 0.976, hC,
        "C.  Uncertainty Decomposition & Unconstrained Ordinal-Var-KL Modeling (Removing Dirichlet α ≥ 1 Floor)",
        bg="#FFFBEB", edge="#D97706", title_color="#92400E"
    )

    box(ax, 0.024, yC + 0.016, 0.272, 0.125, fc="#FEF2F2", ec="#DC2626", lw=0.85)
    ax.text(0.160, yC + 0.130, "Audited Pitfall: Evidential Dirichlet", ha="center", va="top", fontsize=6.5, fontweight="bold", color="#991B1B")
    ax.text(0.160, yC + 0.104,
            "• Epistemic vacuity K/S fails at chance\n"
            "  (AUROC 0.454 B1 / 0.500 B2) — disagreement\n"
            "  is intrinsic aleatoric dispersion, not OOD.\n"
            "• Enforcing αₖ = softplus(eₖ)+1 ≥ 1 smears\n"
            "  pure-CT mass (−0.087 AUROC drop).",
            ha="center", va="top", fontsize=5.5, color="#374151", linespacing=1.30)

    arrow(ax, 0.298, yC + 0.078, 0.320, yC + 0.078, color="#B45309")

    box(ax, 0.323, yC + 0.016, 0.344, 0.125, fc="#FFFFFF", ec="#D97706", lw=0.95)
    ax.text(0.495, yC + 0.130, "Unconstrained Ordinal-Var-KL Objective", ha="center", va="top", fontsize=6.6, fontweight="bold", color="#92400E")
    box(ax, 0.333, yC + 0.068, 0.324, 0.040, fc="#FEF3C7", ec="#F59E0B", lw=0.65, r=0.004, zorder=4)
    ax.text(0.495, yC + 0.088,
            r"$\mathcal{L} = D_{\mathrm{KL}}(p\|\hat{p}) + \lambda_\mu(\hat{\mu}-\bar{y})^2 + \lambda_\sigma\mathrm{SmoothL1}(\hat{v}, v_{\mathrm{target}})$",
            ha="center", va="center", fontsize=5.8, color="#78350F", zorder=5)
    ax.text(0.495, yC + 0.056,
            r"Unconstrained $\hat{p}_{i,k} = \mathrm{softmax}(z_i/T^*)_k$ ($T^*$ fit on Cal only)" + "\n"
            r"$\hat{\mu}_i = \sum_k k\hat{p}_{i,k}$;   Ordinal var $\hat{v}_i = \sum_k (k-\hat{\mu}_i)^2\hat{p}_{i,k}$",
            ha="center", va="top", fontsize=5.55, color="#1F2937", linespacing=1.38)

    arrow(ax, 0.669, yC + 0.078, 0.691, yC + 0.078, color="#B45309")

    box(ax, 0.694, yC + 0.016, 0.282, 0.125, fc="#FFFFFF", ec="#D97706", lw=0.85)
    ax.text(0.835, yC + 0.130, "Calibrated Aleatoric Uncertainty Output", ha="center", va="top", fontsize=6.5, fontweight="bold", color="#92400E")

    ax_p = fig.add_axes([0.706, yC + 0.036, 0.132, 0.069])
    ks = np.arange(1, 6)
    ax_p.bar(ks - 0.18, [0.05, 0.80, 0.12, 0.02, 0.01], width=0.34, color="#0072B2", label="Agreed (low v̂)")
    ax_p.bar(ks + 0.18, [0.16, 0.28, 0.12, 0.24, 0.20], width=0.34, color="#D55E00", label="Conflict (high v̂)")
    ax_p.set_xticks(ks)
    ax_p.set_xticklabels(["1", "2", "3", "4", "5"], fontsize=5.2)
    ax_p.set_yticks([])
    ax_p.set_ylim(0, 1.20)
    ax_p.set_xlabel("Malignancy Score", fontsize=5.0, labelpad=1)
    ax_p.spines["top"].set_visible(False)
    ax_p.spines["right"].set_visible(False)
    ax_p.legend(frameon=False, fontsize=4.6, loc="upper right", handlelength=0.9, borderpad=0.1)

    ax.text(0.909, yC + 0.107,
            "• Track 1 Pure CT:\n  AUROC 0.738\n  Soft-ECE 0.017–0.045\n"
            "• Track 2 B2:\n  AUROC 0.791\n  (vs Det-CE 0.571)",
            ha="center", va="top", fontsize=5.45, color="#1F2937", linespacing=1.34)

    # =========================================================================
    # PANEL D: Dual-Level Clinical Triage (Individual + Profile Tree)
    # =========================================================================
    yD, hD = 0.202, 0.181
    band_header(
        ax, 0.012, yD, 0.976, hD,
        "D.  Dual-Level Selective Second-Read Triage in PACS / RIS (Zero Ground-Truth Replacement)",
        bg="#ECFDF5", edge="#059669", title_color="#065F46"
    )

    box(ax, 0.024, yD + 0.016, 0.466, 0.129, fc="#FFFFFF", ec="#10B981", lw=0.85)
    ax.text(0.257, yD + 0.135, "Level 1: Individual-Level Active Second-Read Loop", ha="center", va="top", fontsize=6.6, fontweight="bold", color="#065F46")

    ax_t = fig.add_axes([0.056, yD + 0.039, 0.158, 0.072])
    qs = [0, 10, 20, 30, 40, 50]
    ax_t.plot(qs, [0, 29.4, 49.0, 63.9, 74.1, 80.7], "o-", color="#D55E00", lw=1.3, ms=2.6, label="OrdVar (49.0%@20%)")
    ax_t.plot(qs, [0, 7.2, 14.2, 20.6, 28.4, 39.2], "x--", color="#009E73", lw=1.0, ms=2.8, label="Score-3 (14.2%)")
    ax_t.plot(qs, qs, ":", color="#6B7280", lw=0.8, label="Random")
    ax_t.set_xlim(0, 52)
    ax_t.set_ylim(0, 92)
    ax_t.set_xlabel("2nd-Read Budget (%)", fontsize=4.9, labelpad=1)
    ax_t.set_ylabel("Capture (%)", fontsize=4.9, labelpad=1)
    ax_t.tick_params(labelsize=4.8, pad=1)
    ax_t.spines["top"].set_visible(False)
    ax_t.spines["right"].set_visible(False)
    ax_t.legend(frameon=False, fontsize=4.5, loc="upper left", handlelength=1.1, borderpad=0.1)

    ax.text(0.354, yD + 0.114,
            "• Rank reports by calibrated ordinal var. v̂ᵢ\n"
            "• Defer top 20% to real held-out 2nd LIDC\n"
            "  radiologist (never ground-truth oracle)\n"
            "• Captures 49.0% major disagreements\n"
            "  (3.45× score-3 rule: 14.2%)\n"
            "• Reduces unseen-panel MSE: 1.158 → 0.912",
            ha="center", va="top", fontsize=5.55, color="#1F2937", linespacing=1.32)

    arrow(ax, 0.492, yD + 0.080, 0.511, yD + 0.080, color="#047857", lw=1.15)

    box(ax, 0.514, yD + 0.016, 0.462, 0.129, fc="#FFFFFF", ec="#10B981", lw=0.85)
    ax.text(0.745, yD + 0.135, "Level 2: Profile-Level Interpretable CART Audit (Test n = 1,213)", ha="center", va="top", fontsize=6.6, fontweight="bold", color="#065F46")

    ax_b = fig.add_axes([0.595, yD + 0.039, 0.155, 0.073])
    profs = ["P7 Subtle s3", "P4 Spic s4-5", "P2 NonSpic s4", "P3 Obv+Lob", "P1 NonSpic s5"]
    rates = [26.1, 31.7, 58.3, 61.7, 76.8]
    pcols = ["#009E73", "#E69F00", "#DC2626", "#DC2626", "#991B1B"]
    y_pos = np.arange(len(profs))
    ax_b.barh(y_pos, rates, color=pcols, height=0.65, edgecolor="#1F2937", lw=0.35)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(profs, fontsize=4.7)
    ax_b.set_xlim(0, 98)
    ax_b.set_xticks([0, 40, 80])
    ax_b.tick_params(axis="x", labelsize=4.7, pad=1)
    ax_b.set_xlabel("Test Gap≥2 Rate (%)", fontsize=4.9, labelpad=1)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    for yp, rt in zip(y_pos, rates):
        ax_b.text(rt + 2.0, yp, f"{rt:.1f}%", va="center", fontsize=4.5, fontweight="bold")

    ax.text(0.866, yD + 0.114,
            "• Depth-3 tree fit on Train+Cal\n"
            "  only; audited on held-out Test\n"
            "• P1 vs. P7 spread: +50.7 pp\n"
            "  (95% CI [36.7, 63.6], P < 0.001)\n"
            "• Actionable RIS rule: prioritize\n"
            "  non-spiculated score 4–5 reads",
            ha="center", va="top", fontsize=5.5, color="#1F2937", linespacing=1.32)

    # =========================================================================
    # PANEL E: Generalization, Official Pathology & Clinical Safety Guardrails
    # =========================================================================
    yE, hE = 0.014, 0.173
    band_header(
        ax, 0.012, yE, 0.976, hE,
        "E.  Cross-Vendor Generalization, Official Biopsy Pathology & Empirical Deployment Safety Boundaries",
        bg="#FFF1F2", edge="#E11D48", title_color="#9F1239"
    )

    box(ax, 0.024, yE + 0.015, 0.312, 0.122, fc="#FFFFFF", ec="#FB7185", lw=0.85)
    ax.text(0.180, yE + 0.128, "1. Zero-Shot 4-Vendor LOMO & Grad-CAM", ha="center", va="top", fontsize=6.4, fontweight="bold", color="#9F1239")

    ax_gc = fig.add_axes([0.034, yE + 0.032, 0.056, 0.070])
    ax_gc.imshow(ct_slice, cmap="gray")
    ax_gc.imshow(ct_cam, cmap="jet", alpha=0.45)
    ax_gc.set_xticks([])
    ax_gc.set_yticks([])
    for sp in ax_gc.spines.values():
        sp.set_edgecolor("#E11D48")
        sp.set_linewidth(0.75)
    ax.text(0.062, yE + 0.029, "3.4–3.9× v̂", ha="center", va="top", fontsize=4.8, fontweight="bold", color="#9F1239")

    ax.text(0.214, yE + 0.106,
            "Pure CT beats Det-CE on all 4 vendors:\n"
            "GE 0.681 | Siemens 0.669\n"
            "Philips 0.674 | Toshiba 0.775\n"
            "Robust across slice thickness (≤1.5 / >1.5 mm)\n"
            "and sharp/standard kernels (0.682–0.777)",
            ha="center", va="top", fontsize=5.4, color="#1F2937", linespacing=1.32)

    box(ax, 0.351, yE + 0.015, 0.309, 0.122, fc="#FFFFFF", ec="#FB7185", lw=0.85)
    ax.text(0.5055, yE + 0.128, "2. Official LIDC Pathology (n = 112)", ha="center", va="top", fontsize=6.4, fontweight="bold", color="#9F1239")
    ax.text(0.5055, yE + 0.105,
            "• Malignancy AUROC: Pure CT 0.760\n"
            "  matches 4-radiologist consensus 0.748\n"
            "• Critical Safety Guardrail: visual variance\n"
            "  does NOT flag unanimous pathology errors\n"
            "  (AUROC 0.311–0.406) → peer-review triage\n"
            "  only, never standalone biopsy exemption.",
            ha="center", va="top", fontsize=5.4, color="#1F2937", linespacing=1.30)

    box(ax, 0.675, yE + 0.015, 0.301, 0.122, fc="#FFFFFF", ec="#FB7185", lw=0.85)
    ax.text(0.8255, yE + 0.128, "3. External Zero-Shot & Scale Guardrail", ha="center", va="top", fontsize=6.4, fontweight="bold", color="#9F1239")
    ax.text(0.8255, yE + 0.105,
            "• SPIE-AAPM LUNGx (n = 73 pathology):\n"
            "  3D CNN 0.718 > 2.5D 0.682 > Rad 0.581\n"
            "• NSCLC-Interobserver1 (n = 21 Stage III):\n"
            "  157× volume shift inverts Dice correlation\n"
            "  (ρ = −0.696, P = 0.0005)\n"
            "• Guardrail: enforce 3–30 mm Fleischner gate.",
            ha="center", va="top", fontsize=5.4, color="#1F2937", linespacing=1.30)

    for y_top, y_bot, col in [
        (yA, yB + hB, "#2563EB"),
        (yB, yC + hC, "#7C3AED"),
        (yC, yD + hD, "#D97706"),
        (yD, yE + hE, "#059669"),
    ]:
        arrow(ax, 0.50, y_top + 0.002, 0.50, y_bot - 0.002, color=col, lw=1.4, ms=10, zorder=6)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "fig1_study_framework.png")
    fig.savefig(out_path, dpi=600, facecolor="white")
    plt.close(fig)
    gc.collect()
    print(f"  [Saved] {out_path} (600 DPI)")


def generate_graphical_abstract(results_dir, out_dir):
    npz = np.load(os.path.join(results_dir, "fig5_real_gradcam_softkl.npz"), allow_pickle=True)
    ct_slice = npz["direct_conflict_1_slice"]
    ct_cam = npz["direct_conflict_1_cam"]

    fig = plt.figure(figsize=(10.6, 4.7))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box(ax, 0.012, 0.855, 0.976, 0.130, fc="#0F172A", ec="#0F172A", lw=0.7, r=0.012, zorder=1)
    ax.text(0.50, 0.943, "Uncertainty-Calibrated Modeling of Multi-Radiologist Disagreement for Selective Second-Read CT Triage",
            ha="center", va="center", fontsize=9.1, fontweight="bold", color="#FFFFFF", zorder=3)
    ax.text(0.50, 0.888, "Leakage-Free Dual-Track Framework Audited Across 1,880 LIDC-IDRI Nodules, 4 Scanner Vendors, Biopsy Pathology (n=112) & 2 External Cohorts",
            ha="center", va="center", fontsize=6.6, color="#CBD5E1", zorder=3)

    cards = [
        (0.015, "#EFF6FF", "#2563EB", "1. Leakage-Free Audit"),
        (0.262, "#FFFBEB", "#D97706", "2. Dual-Track & OrdVar-KL"),
        (0.509, "#ECFDF5", "#059669", "3. Dual-Level 2nd-Read Triage"),
        (0.756, "#FFF1F2", "#E11D48", "4. Generalization & Guardrails"),
    ]
    cw, cy, ch = 0.228, 0.155, 0.675
    for cx, bg, ec, title in cards:
        box(ax, cx, cy, cw, ch, fc=bg, ec=ec, lw=1.1, r=0.012, zorder=1)
        box(ax, cx + 0.008, cy + ch - 0.088, cw - 0.016, 0.078, fc=ec, ec=ec, lw=0.5, r=0.008, zorder=2)
        ax.text(cx + cw/2, cy + ch - 0.049, title, ha="center", va="center", fontsize=7.2, fontweight="bold", color="#FFFFFF", zorder=3)

    for ax_x in [0.244, 0.491, 0.738]:
        arrow(ax, ax_x, 0.49, ax_x + 0.017, 0.49, color="#334155", lw=1.4, ms=10)

    ax.text(0.129, 0.715,
            "LIDC-IDRI Complete Cohort\n2,651 nodules (1,010 pts)\n\n"
            "• Separate R=1 (771) detection\n"
            "  from R≥2 (1,880) rating\n"
            "• Unadjusted conflict inflates\n"
            "  9.8× (3.7% → 36.2%)\n"
            "• Unbiased pairwise target\n"
            "  (19.6%) & patient-disjoint split",
            ha="center", va="top", fontsize=6.1, color="#1F2937", linespacing=1.35)
    ax_c1 = fig.add_axes([0.074, 0.182, 0.110, 0.165])
    ax_c1.imshow(ct_slice, cmap="gray")
    ax_c1.imshow(ct_cam, cmap="jet", alpha=0.45)
    ax_c1.set_xticks([])
    ax_c1.set_yticks([])
    ax_c1.set_title("Conflict CT + Grad-CAM (3.9× v̂)", fontsize=5.1, fontweight="bold", color="#1E3A8A", pad=2)

    ax.text(0.376, 0.715,
            "Track 1: Pure Pre-Read CT\n(Zero reader input: Rad-38,\n2.5D & 3D CNN, Late-Ens)\n"
            "Track 2: Single-Reader Triage\n(Zero unseen-reader leakage)\n\n"
            "• Vacuity K/S fails (0.45–0.50)\n"
            "• Remove α≥1 floor (+0.087)\n"
            "• Calibrated Soft-ECE 0.017–0.045",
            ha="center", va="top", fontsize=6.05, color="#1F2937", linespacing=1.34)
    ax_c2 = fig.add_axes([0.289, 0.195, 0.175, 0.145])
    ax_c2.bar([0, 1, 2, 3], [0.572, 0.647, 0.738, 0.791],
              color=["#6B7280", "#CC79A7", "#D97706", "#0072B2"], width=0.58, edgecolor="#1F2937", lw=0.4)
    ax_c2.set_xticks([0, 1, 2, 3])
    ax_c2.set_xticklabels(["Det-CE", "Dir(α≥1)", "T1 CT", "T2 B2"], fontsize=5.0)
    ax_c2.set_ylim(0.45, 0.90)
    ax_c2.set_yticks([0.5, 0.7])
    ax_c2.tick_params(axis="y", labelsize=4.8, pad=1)
    ax_c2.set_title("Disagreement AUROC", fontsize=5.3, fontweight="bold", color="#92400E", pad=2)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(False)
    for xi, v in enumerate([0.572, 0.647, 0.738, 0.791]):
        ax_c2.text(xi, v + 0.02, f"{v:.3f}", ha="center", fontsize=4.8, fontweight="bold")

    ax.text(0.623, 0.715,
            "Level 1: Active 2nd-Read Loop\n• Real held-out LIDC 2nd reader\n• 20% budget → 49.0% capture\n  (3.45× score-3 rule: 14.2%)\n• Unseen-panel MSE ↓ to 0.912\n\n"
            "Level 2: Profile CART Tree\n• Score-5 non-spic.: 76.8%\n• Subtle score-3: 26.1% (P<0.001)",
            ha="center", va="top", fontsize=6.05, color="#1F2937", linespacing=1.34)
    ax_c3 = fig.add_axes([0.540, 0.195, 0.172, 0.145])
    qs = [0, 10, 20, 30, 40, 50]
    ax_c3.plot(qs, [0, 29.4, 49.0, 63.9, 74.1, 80.7], "o-", color="#D55E00", lw=1.3, ms=2.4, label="OrdVar")
    ax_c3.plot(qs, [0, 7.2, 14.2, 20.6, 28.4, 39.2], "x--", color="#009E73", lw=1.0, ms=2.6, label="Score-3")
    ax_c3.set_xlim(0, 52)
    ax_c3.set_ylim(0, 92)
    ax_c3.tick_params(labelsize=4.8, pad=1)
    ax_c3.set_title("2nd-Read Capture (%) vs Budget", fontsize=5.1, fontweight="bold", color="#065F46", pad=2)
    ax_c3.spines["top"].set_visible(False)
    ax_c3.spines["right"].set_visible(False)
    ax_c3.legend(frameon=False, fontsize=4.6, loc="upper left")

    ax.text(0.870, 0.715,
            "Zero-Shot 4-Vendor LOMO\nGE 0.681 | Siemens 0.669\nPhilips 0.674 | Toshiba 0.775\n\n"
            "LIDC Pathology (n=112)\n• Pure CT 0.760 vs 4-Rdr 0.748\n• Does NOT flag unanimous errors\n\n"
            "External Zero-Shot Cohorts\n• LUNGx (n=73): 3D CNN 0.718\n• NSCLC (n=21): 3–30mm gate",
            ha="center", va="top", fontsize=6.0, color="#1F2937", linespacing=1.32)
    ax_c4 = fig.add_axes([0.788, 0.195, 0.172, 0.145])
    ax_c4.bar([0, 1, 2, 3], [0.681, 0.669, 0.674, 0.775],
              color=["#0072B2", "#56B4E9", "#009E73", "#D55E00"], width=0.58, edgecolor="#1F2937", lw=0.4)
    ax_c4.set_xticks([0, 1, 2, 3])
    ax_c4.set_xticklabels(["GE", "Siem.", "Phil.", "Tosh."], fontsize=5.0)
    ax_c4.set_ylim(0.45, 0.88)
    ax_c4.set_yticks([0.5, 0.7])
    ax_c4.tick_params(axis="y", labelsize=4.8, pad=1)
    ax_c4.set_title("Pure CT 4-Vendor LOMO AUROC", fontsize=5.1, fontweight="bold", color="#9F1239", pad=2)
    ax_c4.spines["top"].set_visible(False)
    ax_c4.spines["right"].set_visible(False)
    for xi, v in enumerate([0.681, 0.669, 0.674, 0.775]):
        ax_c4.text(xi, v + 0.018, f"{v:.2f}", ha="center", fontsize=4.8, fontweight="bold")

    box(ax, 0.015, 0.025, 0.969, 0.105, fc="#F1F5F9", ec="#64748B", lw=0.85, r=0.010, zorder=2)
    ax.text(0.50, 0.077,
            "Clinical Informatics Takeaway: Unconstrained Ordinal-Var-KL enables calibrated, cross-vendor second-read triage from pre-read CT or single-reader reports,\n"
            "pairing active second-reader deferral with interpretable risk profiles while enforcing automated 3–30 mm scale and biopsy-pathology governance guardrails.",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color="#0F172A", linespacing=1.35, zorder=3)

    out_path = os.path.join(out_dir, "graphical_abstract.png")
    fig.savefig(out_path, dpi=600, facecolor="white")
    plt.close(fig)
    gc.collect()
    print(f"  [Saved] {out_path} (600 DPI)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="me/lidc-reader-disagreement/07-engineering/results")
    parser.add_argument("--out_dir", default="me/lidc-reader-disagreement/06-writing/en")
    args = parser.parse_args()
    generate_fig1_framework(args.results_dir, args.out_dir)
    generate_graphical_abstract(args.results_dir, args.out_dir)


if __name__ == "__main__":
    main()
