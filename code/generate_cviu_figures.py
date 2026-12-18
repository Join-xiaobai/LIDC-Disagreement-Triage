"""Generate all 6 publication-quality 600 DPI PNG figures from verified results.

Reads exclusively from JSON/NPZ outputs in `--results-dir` (default: `results/`)
and writes 600 DPI PNG figures into `--out-dir` (default: `figures/`).
"""
from __future__ import annotations

import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

RES_DIR = "results"
OUT_DIR = "figures"

# Cohesive Elsevier/CVIU publication style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

# Colorblind-safe scientific palette
C_OURS = "#C0392B"      # Deep Crimson (DispKL / MGA-Net)
C_SOFT = "#2471A3"      # Steel Blue (Soft-KL)
C_ORD  = "#1E8449"      # Emerald Green (CORAL/CORN)
C_EDL  = "#7D3C98"      # Royal Purple (EDL / R-EDL)
C_FEDL = "#D68910"      # Amber Gold (F-EDL / MPU-EDL)
C_PLL  = "#A04000"      # Rust Brown (ED-PLL)
C_GRAY = "#566573"      # Slate Gray (Hard-CE / Baselines)
C_TEAL = "#138D75"      # Teal (Visual / Ring / Ensemble)
C_BG1  = "#F4F6F9"
C_BG2  = "#EBF5FB"
C_BG3  = "#FDEDEC"
C_BG4  = "#EAFAF1"


def save_both(fig, filename: str) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, filename)
    fig.savefig(out_path, dpi=600)
    plt.close(fig)
    print(f"Saved 600 DPI: {out_path} ({os.path.getsize(out_path)/1024:.0f} KB)")


def draw_box(ax, x, y, w, h, text, fc="#FFFFFF", ec="#2C3E50", lw=1.1, fontsize=7.6, bold=False, text_color="#1C2833"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.006,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=text_color, zorder=4, linespacing=1.24
    )


def draw_arrow(ax, x1, y1, x2, y2, color="#34495E", lw=1.35):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color, linewidth=lw, zorder=6
    )
    ax.add_patch(arr)


# =============================================================================
# FIGURE 1: Unified Cross-Domain Framework & MGA-Net Architecture
# =============================================================================
def make_fig1():
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Background zones
    ax.add_patch(FancyBboxPatch((0.01, 0.62), 0.72, 0.35, boxstyle="round,pad=0.01,rounding_size=0.02",
                                facecolor=C_BG2, edgecolor="#AED6F1", linewidth=1.2, zorder=0))
    ax.text(0.025, 0.945, "Track A: 2D Natural-Image Multi-Annotator Ambiguity (Nominal Soft Labels)",
            fontsize=8.6, fontweight="bold", color="#1B4F72", va="center")

    ax.add_patch(FancyBboxPatch((0.01, 0.04), 0.72, 0.54, boxstyle="round,pad=0.01,rounding_size=0.02",
                                facecolor=C_BG4, edgecolor="#A9DFBF", linewidth=1.2, zorder=0))
    ax.text(0.025, 0.555, "Track B: 3D Volumetric Medical Vision — MGA-Net (Ordinal Multi-Radiologist Scales)",
            fontsize=8.6, fontweight="bold", color="#145A32", va="center")

    ax.add_patch(FancyBboxPatch((0.75, 0.04), 0.24, 0.93, boxstyle="round,pad=0.01,rounding_size=0.02",
                                facecolor=C_BG3, edgecolor="#F5B7B1", linewidth=1.2, zorder=0))
    ax.text(0.87, 0.945, "Unified DispKL Theory\n& Downstream Audit",
            fontsize=8.6, fontweight="bold", color="#78281F", ha="center", va="center")

    # Track A blocks
    draw_box(ax, 0.022, 0.67, 0.145, 0.22,
             "Natural-Image\nMulti-Annotator\nBenchmarks\n\nCIFAR-10H (10k, ~50r)\nFER+ (35.9k, 10r)",
             fc="#FFFFFF", ec="#2980B9", fontsize=7.2)
    draw_box(ax, 0.200, 0.67, 0.165, 0.22,
             "Pretrained 2D Backbones\n\nDINOv3-ConvNeXt-Tiny\nConvNeXtV2-Tiny (FCMAE)\nResNet34d (Cross-Arch)",
             fc="#FFFFFF", ec="#2980B9", fontsize=7.2)
    draw_box(ax, 0.398, 0.67, 0.148, 0.22,
             "Unconstrained\nDual Head\n\nSoftmax Logits " + r"$\mathbf{z}$" + "\n+ Aux Dispersion\nResidual Head " + r"$d_{\mathrm{aux}}$",
             fc="#FFFFFF", ec="#1F618D", fontsize=7.2)
    draw_box(ax, 0.578, 0.67, 0.138, 0.22,
             "Nominal DispKL\n(Zero Floor)\n\n" + r"$\mathcal{L}_{\mathrm{KL}} + 0.6\,\mathcal{L}_{H,\mathrm{Gini}}$" + "\n" + r"$+ 0.25\,\mathcal{L}_{\mathrm{aux}}$" + "\n+ Post-hoc TS",
             fc="#FADBD8", ec=C_OURS, lw=1.4, bold=True, fontsize=7.1, text_color="#641E16")
    draw_arrow(ax, 0.173, 0.78, 0.194, 0.78, "#2980B9")
    draw_arrow(ax, 0.371, 0.78, 0.392, 0.78, "#2980B9")
    draw_arrow(ax, 0.552, 0.78, 0.572, 0.78, C_OURS)

    # Track B blocks (4 parallel branches -> Gated Cross-Modal Attention -> Ordinal DispKL)
    draw_box(ax, 0.022, 0.11, 0.125, 0.38,
             "Volumetric CT\nCohorts\n\nLIDC-IDRI\n(1,880 " + r"$R\!\geq\!2$;" + "\n1..5 Malignancy)\n\nLUNGx (n=73)\nNSCLC (n=21)\n4-Vendor LOMO",
             fc="#FFFFFF", ec="#1E8449", fontsize=7.0)

    branches = [
        (0.415, "2.5D Tri-Planar Swin-Tiny\n(Axial / Coronal / Sagittal\n3-Window HU, View Attn)", "#D4EFDF"),
        (0.305, "Perilesional Ring Encoder\n(GPU Morphological Rim:\nCore + 3mm Shell + Mask)", "#D4EFDF"),
        (0.195, "3D Volumetric CNN\n(" + r"$32^3$" + " Multi-Scale HU +\nConsensus Mask Context)", "#D4EFDF"),
        (0.085, "Standardized 38-D\nRadiomics Encoder\n(Decoupled Reg + Drop)", "#FEF9E7"),
    ]
    for by, btxt, bfc in branches:
        draw_box(ax, 0.180, by, 0.185, 0.088, btxt, fc=bfc, ec="#1E8449", fontsize=6.6)
        draw_arrow(ax, 0.153, 0.30, 0.174, by + 0.044, "#1E8449", lw=1.05)
        draw_arrow(ax, 0.371, by + 0.044, 0.394, 0.29, "#1E8449", lw=1.05)

    draw_box(ax, 0.400, 0.13, 0.148, 0.32,
             "Gated Cross-Modal\nAttention Fusion\n\nModality Dropout\n(p = 0.15)\n4-Head Self-Attn\nSigmoid Gate " + r"$\mathbf{g}$" + "\nLearned Modality\nAttn Pooling",
             fc="#FFFFFF", ec="#117864", lw=1.3, bold=True, fontsize=6.9, text_color="#0E6251")
    draw_box(ax, 0.578, 0.13, 0.138, 0.32,
             "Ordinal DispKL\n(Zero Floor)\n\n" + r"$\mathcal{L}_{\mathrm{KL}}$" + "\n" + r"$+ 0.35\,\mathcal{L}_{\mathrm{Var}}$" + "\n" + r"$+ 0.25\,\mathcal{L}_{\mathrm{EMD}}$" + "\n" + r"$+ 0.15\,\mathcal{L}_{\mathrm{Mean}}$" + "\n" + r"$+ 0.20\,\mathcal{L}_{\mathrm{aux}}$" + "\n+ Post-hoc TS",
             fc="#FADBD8", ec=C_OURS, lw=1.4, bold=True, fontsize=7.0, text_color="#641E16")
    draw_arrow(ax, 0.554, 0.29, 0.572, 0.29, C_OURS)

    # Right panel callouts
    draw_box(ax, 0.768, 0.67, 0.205, 0.22,
             "Theorem 1 Diagnosis\n\nDirichlet floor (" + r"$\alpha_k \geq 1$" + ")\ninduces vacuity " + r"$u = K/S$:" + "\n" + r"$\mathrm{Var}_C - \mathrm{Var}_U = 4(1-u)^2$" + "\nQuadratically collapses\nordinal separation & calib.",
             fc="#FFFFFF", ec=C_OURS, lw=1.1, fontsize=6.8)
    draw_box(ax, 0.768, 0.37, 0.205, 0.25,
             "Calibration & Ranking\n\n1. Unconstrained Softmax\n   eliminates " + r"$u=K/S$" + " bias\n2. Explicit Dispersion Loss\n   aligns Entropy / Variance\n3. Native Cal-Loss Early\n   Stopping (5 Seeds)",
             fc="#FFFFFF", ec="#922B21", lw=1.1, fontsize=6.8)
    draw_box(ax, 0.768, 0.08, 0.205, 0.24,
             "Downstream Vision Outputs\n\n- Selective Second-Read\n  Triage (AURC / Risk-Cov)\n- Cross-Scanner LOMO\n- Zero-Shot External Shift\n- Spatial-Semantic Audit &\n  Dual-Head Grad-CAM",
             fc="#FFFFFF", ec="#78281F", lw=1.1, fontsize=6.8)

    draw_arrow(ax, 0.722, 0.78, 0.762, 0.78, C_OURS, lw=1.35)
    draw_arrow(ax, 0.722, 0.29, 0.762, 0.49, C_OURS, lw=1.35)
    draw_arrow(ax, 0.87, 0.664, 0.87, 0.626, "#922B21", lw=1.2)
    draw_arrow(ax, 0.87, 0.364, 0.87, 0.326, "#922B21", lw=1.2)

    save_both(fig, "fig1_framework.png")


# =============================================================================
# FIGURE 2: Theorem 1 Analytical Distortion & Controlled SNR Sweep
# =============================================================================
def make_fig2():
    e1 = json.load(open(os.path.join(RES_DIR, "exp1_theory_snr.json")))
    th = e1["theorem1"]
    sw_ord = e1["snr_sweep"]["ordinal"]
    sw_nom = e1["snr_sweep"]["nominal"]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))

    # (a) Theorem 1 analytical curves
    ax = axes[0]
    u = np.array(th["u_grid"])
    ax.plot(u, th["ordinal_conflict_var"], color=C_OURS, lw=2.2, label=r"Conflict $\mathrm{Var}_C = 4 - 2u$")
    ax.plot(u, th["ordinal_unanimous_var"], color=C_SOFT, lw=2.2, ls="--", label=r"Unanimous $\mathrm{Var}_U = 6u - 4u^2$")
    ax.fill_between(u, th["ordinal_unanimous_var"], th["ordinal_conflict_var"], color=C_OURS, alpha=0.12,
                    label=r"Separation Margin $4(1-u)^2$")
    ax.axhline(4.0, color=C_ORD, lw=1.3, ls=":", label=r"Floor-Free Margin ($=4.0$)")
    ax.set_xlabel(r"Dirichlet Vacuity $u = K / S$")
    ax.set_ylabel("Predictive Ordinal Variance")
    ax.set_title("(a) Theorem 1: Dirichlet Floor Compression")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.1, 4.4)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.7)
    ax.text(0.46, 3.62, f"Max ID err: {th['max_ordinal_identity_abs_error']:.1e}",
            fontsize=6.8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#BDC3C7"))

    # (b) & (c) SNR sweeps
    snrs = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    snr_keys = [str(s) for s in snrs]
    plot_methods = [
        ("DispKL",  C_OURS, "-o", 2.3, "DispKL (Ours)"),
        ("Soft-KL", C_SOFT, "--s", 1.7, "Soft-KL"),
        ("R-EDL",   C_EDL,  "-.^", 1.6, "R-EDL"),
        ("F-EDL",   C_FEDL, ":D",  1.6, "F-EDL"),
        ("ED-PLL",  C_PLL,  ":v",  1.5, "ED-PLL"),
        ("EDL",     "#8E44AD", "--x", 1.5, "EDL"),
        ("Hard-CE", C_GRAY, "-.",  1.4, "Hard-CE"),
    ]

    for idx, (sw, title) in enumerate([(sw_ord, "(b) Controlled Ordinal SNR Sweep"),
                                       (sw_nom, "(c) Controlled Nominal SNR Sweep")]):
        ax = axes[idx + 1]
        for m, col, fmt, lw, lbl in plot_methods:
            if m not in sw[snr_keys[0]]:
                continue
            means = np.array([sw[k][m]["disagree_auroc"]["mean"] for k in snr_keys])
            stds  = np.array([sw[k][m]["disagree_auroc"]["std"]  for k in snr_keys])
            ax.plot(snrs, means, fmt, color=col, lw=lw, markersize=4.5, label=lbl, zorder=5 if m == "DispKL" else 3)
            if m in ("DispKL", "EDL"):
                ax.fill_between(snrs, means - stds, means + stds, color=col, alpha=0.12)
        ax.set_xscale("log", base=2)
        ax.set_xticks(snrs)
        ax.set_xticklabels([str(s) for s in snrs])
        ax.set_xlabel("Signal-to-Noise Ratio (SNR)")
        ax.set_ylabel("Disagreement AUROC (5 seeds)")
        ax.set_title(title)
        ax.set_ylim(0.48, 1.00)
        if idx == 0:
            ax.legend(loc="lower right", frameon=True, framealpha=0.92, ncol=2, fontsize=6.6)
            ax.annotate("+8.9% vs EDL", xy=(4.0, sw_ord["4.0"]["DispKL"]["disagree_auroc"]["mean"]),
                        xytext=(1.1, 0.935), fontsize=7.2, fontweight="bold", color=C_OURS,
                        arrowprops=dict(arrowstyle="->", color=C_OURS, lw=1.0))

    fig.tight_layout()
    save_both(fig, "fig2_theory_snr.png")


# =============================================================================
# FIGURE 3: Natural-Image Benchmarks (CIFAR-10H Dual Backbones & FER+)
# =============================================================================
def make_fig3():
    c_cn = json.load(open(os.path.join(RES_DIR, "exp2_cifar10h_convnext_tiny.json")))
    c_rn = json.load(open(os.path.join(RES_DIR, "exp2_cifar10h_resnet34d.json")))
    f_v2 = json.load(open(os.path.join(RES_DIR, "exp2_ferplus_convnextv2_tiny.json")))

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.85))

    def method_color(m):
        if m == "DispKL": return C_OURS
        if m == "Soft-KL": return C_SOFT
        if m in ("EDL", "R-EDL"): return C_EDL
        if m in ("F-EDL", "MPU-EDL"): return C_FEDL
        if m == "ED-PLL": return C_PLL
        if m in ("CrowdLayer-CM", "Deep-Ensemble"): return C_TEAL
        return C_GRAY

    # (a) CIFAR-10H DINOv3-ConvNeXt-Tiny Pareto: KL (lower better) vs DisAUROC (higher better)
    ax = axes[0]
    m_all = [m for m in c_cn if isinstance(c_cn[m], dict) and "disagree_auroc" in c_cn[m]]
    offsets_a = {
        "DispKL": (0.009, 0.004), "R-EDL": (0.010, -0.004), "Soft-KL": (0.010, -0.004),
        "MPU-EDL": (0.008, 0.004), "F-EDL": (0.009, -0.005), "Deep-Ensemble": (-0.012, -0.014),
        "CrowdLayer-CM": (-0.004, 0.020), "ED-PLL": (0.009, -0.003), "EDL": (-0.030, 0.009),
        "Hard-CE+TS": (-0.062, -0.012), "Hard-CE": (0.009, 0.005), "MC-Dropout": (0.009, -0.011),
        "Label-Smoothing": (-0.072, 0.009),
    }
    for m in m_all:
        kl = c_cn[m]["kl_div"]["mean"]
        au = c_cn[m]["disagree_auroc"]["mean"]
        sd = c_cn[m]["disagree_auroc"]["std"]
        is_ours = (m == "DispKL")
        ax.errorbar(kl, au, yerr=sd, fmt="*" if is_ours else "o",
                    markersize=10.5 if is_ours else 5.5,
                    color=method_color(m), capsize=2.5, lw=1.2, zorder=6 if is_ours else 4)
        dx, dy = offsets_a.get(m, (0.008, 0.002))
        ax.text(kl + dx, au + dy, m, fontsize=6.5, fontweight="bold" if is_ours else "normal",
                color=C_OURS if is_ours else "#2C3E50")
    ax.set_xlabel("KL Divergence to Human Distribution (↓ better)")
    ax.set_ylabel("Disagreement AUROC (↑ better)")
    ax.set_title("(a) CIFAR-10H (DINOv3-ConvNeXt-Tiny)")
    ax.set_xlim(0.19, 0.53)
    ax.set_ylim(0.655, 0.865)
    ax.annotate("Optimal Corner\n(Best AUROC, KL, ECE)", xy=(0.2149, 0.8470), xytext=(0.275, 0.850),
                fontsize=6.6, fontweight="bold", color=C_OURS,
                arrowprops=dict(arrowstyle="->", color=C_OURS, lw=1.0))

    # (b) Cross-Backbone Reproducibility on CIFAR-10H
    ax = axes[1]
    key_ms = ["Label-Smoothing", "Hard-CE", "EDL", "ED-PLL", "CrowdLayer-CM", "Deep-Ensemble",
              "F-EDL", "MPU-EDL", "Soft-KL", "R-EDL", "DispKL"]
    y = np.arange(len(key_ms))
    h = 0.37
    v_cn = [c_cn[m]["disagree_auroc"]["mean"] for m in key_ms]
    s_cn = [c_cn[m]["disagree_auroc"]["std"]  for m in key_ms]
    v_rn = [c_rn[m]["disagree_auroc"]["mean"] for m in key_ms]
    s_rn = [c_rn[m]["disagree_auroc"]["std"]  for m in key_ms]
    ax.barh(y + h/2, v_cn, h, xerr=s_cn, color=[C_OURS if m=="DispKL" else C_SOFT for m in key_ms],
            alpha=0.88, capsize=2, label="DINOv3-ConvNeXt-Tiny")
    ax.barh(y - h/2, v_rn, h, xerr=s_rn, color=["#E74C3C" if m=="DispKL" else "#85C1E9" for m in key_ms],
            alpha=0.88, capsize=2, label="ResNet34d")
    ax.set_yticks(y)
    ax.set_yticklabels(key_ms, fontsize=7.0)
    ax.set_xlabel("Disagreement AUROC (5 seeds)")
    ax.set_title("(b) CIFAR-10H Cross-Backbone Consistency")
    ax.set_xlim(0.62, 0.88)
    ax.legend(loc="lower right", frameon=True, fontsize=6.8)

    # (c) FER+ ConvNeXtV2-Tiny Pareto: KL vs DisAUROC
    ax = axes[2]
    m_fer = [m for m in f_v2 if isinstance(f_v2[m], dict) and "disagree_auroc" in f_v2[m]]
    offsets_c = {
        "DispKL": (-0.016, 0.007), "F-EDL": (0.009, 0.002), "MPU-EDL": (0.010, -0.001),
        "CrowdLayer-CM": (0.010, -0.003), "R-EDL": (0.011, -0.007), "Soft-KL": (-0.014, -0.012),
        "EDL": (-0.030, 0.006), "ED-PLL": (0.010, -0.004), "Deep-Ensemble": (-0.058, -0.010),
        "Hard-CE": (-0.055, 0.007), "MC-Dropout": (-0.082, -0.011), "Hard-CE+TS": (0.010, -0.003),
        "Label-Smoothing": (0.010, -0.003),
    }
    for m in m_fer:
        kl = f_v2[m]["kl_div"]["mean"]
        au = f_v2[m]["disagree_auroc"]["mean"]
        sd = f_v2[m]["disagree_auroc"]["std"]
        is_ours = (m == "DispKL")
        ax.errorbar(kl, au, yerr=sd, fmt="*" if is_ours else "o",
                    markersize=10.5 if is_ours else 5.5,
                    color=method_color(m), capsize=2.5, lw=1.2, zorder=6 if is_ours else 4)
        dx, dy = offsets_c.get(m, (0.01, 0.0))
        ax.text(kl + dx, au + dy, m, fontsize=6.5, fontweight="bold" if is_ours else "normal",
                color=C_OURS if is_ours else "#2C3E50")
    ax.set_xlabel("KL Divergence to Human Distribution (↓ better)")
    ax.set_ylabel("Disagreement AUROC (↑ better)")
    ax.set_title("(c) FER+ (ConvNeXtV2-Tiny, 5 seeds)")
    ax.set_xlim(0.28, 0.61)
    ax.set_ylim(0.765, 0.870)
    ax.annotate("Best KL (0.3049)", xy=(0.3049, 0.8483), xytext=(0.355, 0.818),
                fontsize=6.6, fontweight="bold", color=C_OURS,
                arrowprops=dict(arrowstyle="->", color=C_OURS, lw=1.0))

    fig.tight_layout()
    save_both(fig, "fig3_natural_benchmarks.png")


# =============================================================================
# FIGURE 4: LIDC-IDRI Architecture Ablation, 14-Method SOTA & Bootstrap CIs
# =============================================================================
def make_fig4():
    d3 = json.load(open(os.path.join(RES_DIR, "exp3_lidc_master.json")))
    pa = d3["part_a_arch_upgrade"]
    pb = d3["part_b_sota_objectives"]
    bt = d3["bootstrap_tests"]

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.1))

    # (a) Part A Architecture Upgrade
    ax = axes[0]
    arch_order = [
        ("25d_dinov3", "2.5D DINOv3"),
        ("25d_resnet34d", "2.5D ResNet34d"),
        ("25d_convnextv2", "2.5D ConvNeXtV2"),
        ("3d_resnetlite", "3D ResNetLite"),
        ("mga_visual_ring", "MGA (2.5D+Ring)"),
        ("25d_swin_tiny", "2.5D Swin-Tiny"),
        ("radiomics_38", "Radiomics-38"),
        ("mga_visual_3d", "MGA-Visual-3D"),
        ("mga_full", "MGA-Net (Full)"),
    ]
    y = np.arange(len(arch_order))
    h = 0.27
    dis = [pa[k]["disagree_auroc"]["mean"] for k, _ in arch_order]
    cnf = [pa[k]["conflict_auroc"]["mean"] for k, _ in arch_order]
    cns = [pa[k]["consensus_auc"]["mean"]  for k, _ in arch_order]
    ax.barh(y + h, cns, h, color=C_TEAL, alpha=0.80, label="Consensus AUC")
    ax.barh(y,     dis, h, color=[C_OURS if k in ("mga_full","mga_visual_3d") else C_SOFT for k,_ in arch_order], alpha=0.90, label="Disagreement AUROC")
    ax.barh(y - h, cnf, h, color=C_FEDL, alpha=0.82, label="Direct-Conflict AUROC")
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in arch_order], fontsize=7.2)
    ax.set_xlabel("AUROC (5 seeds)")
    ax.set_title("(a) Visual Backbone & MGA-Net Ablation")
    ax.set_xlim(0.50, 0.90)
    ax.legend(loc="lower right", frameon=True, fontsize=6.6)

    # (b) Part B 14 SOTA Objectives sorted by DisAUROC
    ax = axes[1]
    m_sorted = sorted(pb.keys(), key=lambda k: pb[k]["disagree_auroc"]["mean"])
    y2 = np.arange(len(m_sorted))
    vals = [pb[m]["disagree_auroc"]["mean"] for m in m_sorted]
    stds = [pb[m]["disagree_auroc"]["std"]  for m in m_sorted]
    confs = [pb[m]["conflict_auroc"]["mean"] for m in m_sorted]
    cols = []
    for m in m_sorted:
        if m == "DispKL": cols.append(C_OURS)
        elif m in ("CORAL", "CORN"): cols.append(C_ORD)
        elif m == "Soft-KL": cols.append(C_SOFT)
        elif m in ("EDL", "R-EDL", "F-EDL", "MPU-EDL", "ED-PLL"): cols.append(C_EDL)
        else: cols.append(C_GRAY)
    ax.barh(y2, vals, 0.62, xerr=stds, color=cols, alpha=0.88, capsize=2)
    ax.scatter(confs, y2, color="#1C2833", s=16, zorder=6, marker="D", label="Conflict AUROC")
    for yi, v, s in zip(y2, vals, stds):
        ax.text(v + s + 0.005, yi, f"{v:.3f}", va="center", fontsize=6.4,
                fontweight="bold" if yi == len(m_sorted)-1 else "normal")
    ax.set_yticks(y2)
    ax.set_yticklabels(m_sorted, fontsize=7.0)
    ax.set_xlabel("AUROC on Swin-Tiny MGA-Net (5 seeds)")
    ax.set_title("(b) 14 SOTA Objectives (LIDC-IDRI)")
    ax.set_xlim(0.50, 0.795)
    legend_handles = [
        mpatches.Patch(color=C_OURS, alpha=0.88, label="DispKL (Ours)"),
        mpatches.Patch(color=C_ORD, alpha=0.88, label="Ordinal (CORAL/CORN)"),
        mpatches.Patch(color=C_EDL, alpha=0.88, label="Evidential / PLL"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#1C2833", markersize=5.0, label="Conflict AUROC"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=6.2)

    # (c) Patient-Clustered Bootstrap Forest Plot
    ax = axes[2]
    b_keys = [
        ("DispKL_vs_ED-PLL", "vs ED-PLL"),
        ("DispKL_vs_MPU-EDL", "vs MPU-EDL"),
        ("DispKL_vs_F-EDL", "vs F-EDL"),
        ("DispKL_vs_EDL", "vs EDL"),
        ("DispKL_vs_Deep-Ensemble", "vs Deep-Ens"),
        ("DispKL_vs_Hard-CE", "vs Hard-CE"),
        ("DispKL_vs_R-EDL", "vs R-EDL"),
        ("DispKL_vs_Soft-KL", "vs Soft-KL"),
        ("DispKL_vs_CORAL", "vs CORAL"),
    ]
    y3 = np.arange(len(b_keys))
    ax.axvline(0.0, color="#2C3E50", ls="--", lw=1.1)
    for yi, (bk, lbl) in enumerate(b_keys):
        b = bt[bk]
        diff, lo, hi, p = b["diff"], b["ci_lo"], b["ci_hi"], b["p_two_sided"]
        sig = p < 0.05
        col = C_OURS if sig else C_GRAY
        ax.errorbar(diff, yi, xerr=[[diff - lo], [hi - diff]], fmt="o",
                    color=col, ecolor=col, capsize=3, lw=1.6, markersize=5.2)
        pstr = "p<0.001" if p < 0.001 else f"p={p:.3f}"
        ax.text(hi + 0.005, yi, f"{diff:+.3f} ({pstr})", va="center", fontsize=6.4,
                color=col, fontweight="bold" if sig else "normal")
    ax.set_yticks(y3)
    ax.set_yticklabels([lbl for _, lbl in b_keys], fontsize=7.2)
    ax.set_xlabel(r"$\Delta$ Disagreement AUROC (95% Patient-Clustered CI)")
    ax.set_title("(c) Paired Significance (DispKL vs Baselines)")
    ax.set_xlim(-0.035, 0.275)

    fig.tight_layout()
    save_both(fig, "fig4_lidc_sota_ablation.png")


# =============================================================================
# FIGURE 5: 4-Vendor LOMO, External LUNGx & Cross-Domain Divergence
# =============================================================================
def make_fig5():
    d3 = json.load(open(os.path.join(RES_DIR, "exp3_lidc_master.json")))
    c_cn = json.load(open(os.path.join(RES_DIR, "exp2_cifar10h_convnext_tiny.json")))
    f_v2 = json.load(open(os.path.join(RES_DIR, "exp2_ferplus_convnextv2_tiny.json")))

    lomo = d3["part_c_lomo"]
    ext = d3["part_c_external"]
    pb = d3["part_b_sota_objectives"]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.7))

    # (a) 4-Vendor LOMO + Macro/Weighted
    ax = axes[0]
    v_list = ["GE MEDICAL SYSTEMS", "Philips", "SIEMENS", "TOSHIBA"]
    v_labels = ["GE\n(n=1105)", "Philips\n(n=191)", "Siemens\n(n=440)", "Toshiba\n(n=144)", "Macro\nAvg", "Weighted\nAvg"]
    counts = [1105, 191, 440, 144]
    methods_lomo = [("Hard-CE", C_GRAY), ("EDL", C_EDL), ("F-EDL", C_FEDL), ("DispKL", C_OURS)]
    x = np.arange(len(v_labels))
    w = 0.19
    for mi, (m, col) in enumerate(methods_lomo):
        vals = [lomo[v][m]["disagree_auroc"]["mean"] for v in v_list]
        stds = [lomo[v][m]["disagree_auroc"]["std"]  for v in v_list]
        macro = float(np.mean(vals))
        wavg  = float(sum(v*n for v, n in zip(vals, counts)) / sum(counts))
        all_v = vals + [macro, wavg]
        all_s = stds + [0.0, 0.0]
        ax.bar(x + (mi - 1.5) * w, all_v, w, yerr=all_s, color=col, alpha=0.90, capsize=1.8, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(v_labels, fontsize=6.9)
    ax.set_ylabel("Disagreement AUROC (5 seeds)")
    ax.set_title("(a) 4-Vendor Leave-One-Manufacturer-Out")
    ax.set_ylim(0.54, 0.77)
    ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=6.6)

    # (b) External Zero-Shot LUNGx Pathology AUC
    ax = axes[1]
    ext_m = ["Soft-KL", "ED-PLL", "Hard-CE", "EDL", "F-EDL", "DispKL"]
    ext_v = [ext[m]["lungx_pathology_auc"] for m in ext_m]
    ext_c = [C_OURS if m=="DispKL" else (C_FEDL if m=="F-EDL" else (C_EDL if m=="EDL" else (C_SOFT if m=="Soft-KL" else C_GRAY))) for m in ext_m]
    bars = ax.barh(np.arange(len(ext_m)), ext_v, 0.58, color=ext_c, alpha=0.90)
    for i, v in enumerate(ext_v):
        ax.text(v + 0.004, i, f"{v:.4f}", va="center", fontsize=7.0,
                fontweight="bold" if ext_m[i]=="DispKL" else "normal")
    ax.set_yticks(np.arange(len(ext_m)))
    ax.set_yticklabels(ext_m, fontsize=7.4)
    ax.set_xlabel("Zero-Shot Pathology Malignancy AUC")
    ax.set_title("(b) External LUNGx Shift (n = 73)")
    ax.set_xlim(0.55, 0.69)

    # (c) Cross-Domain Structural Divergence (Nominal vs Ordinal)
    ax = axes[2]
    doms = ["CIFAR-10H\n(Nominal)", "FER+\n(Nominal)", "LIDC-IDRI\n(Ordinal CT)"]
    dx = np.arange(len(doms))
    comp_ms = [
        ("DispKL",  C_OURS, "-o", 2.3),
        ("Soft-KL", C_SOFT, "--s", 1.7),
        ("R-EDL",   C_EDL,  "-.^", 1.6),
        ("F-EDL",   C_FEDL, ":D",  1.8),
        ("MPU-EDL", C_PLL,  ":v",  1.6),
        ("EDL",     C_GRAY, "--x", 1.5),
    ]
    for m, col, fmt, lw in comp_ms:
        ys = [
            c_cn[m]["disagree_auroc"]["mean"],
            f_v2[m]["disagree_auroc"]["mean"],
            pb[m]["disagree_auroc"]["mean"],
        ]
        ax.plot(dx, ys, fmt, color=col, lw=lw, markersize=5.5, label=m, zorder=6 if m=="DispKL" else 3)
    ax.set_xticks(dx)
    ax.set_xticklabels(doms, fontsize=7.4)
    ax.set_ylabel("Disagreement AUROC (5 seeds)")
    ax.set_title("(c) Nominal-to-Ordinal Structural Shift")
    ax.set_ylim(0.58, 0.88)
    ax.legend(loc="lower left", ncol=2, frameon=True, fontsize=6.6)
    ax.annotate("Dirichlet collapse\n(-10.2% to -12.2%)", xy=(2, 0.6296), xytext=(1.05, 0.645),
                fontsize=6.7, fontweight="bold", color=C_FEDL,
                arrowprops=dict(arrowstyle="->", color=C_FEDL, lw=1.0))

    fig.tight_layout()
    save_both(fig, "fig5_generalization_lomo.png")


# =============================================================================
# FIGURE 6: Spatial-Semantic Decoupling & Qualitative Dual-Head Grad-CAM Audit
# =============================================================================
def make_fig6():
    e4 = json.load(open(os.path.join(RES_DIR, "exp4_spatial_semantic_audit.json")))
    z = np.load(os.path.join(RES_DIR, "fig6_attribution_cases.npz"), allow_pickle=True)
    cases = list(z["cases"])

    # Pick 3 instructive cases:
    # 1) Case 5: Direct Conflict (mean=3.25, std=0.96, conf=1, dice=0.813) — high contour agreement yet strong semantic conflict!
    # 2) Case 2: Direct Conflict (mean=3.00, std=0.82, conf=1, dice=0.701)
    # 3) Case 3: Unanimous/Low-Dis Malignant (mean=4.75, std=0.50, conf=0, dice=0.752) or Case 1 Unanimous (mean=3.00, std=0.00, dice=0.966)
    chosen_idxs = [5, 2, 1]
    chosen = [cases[i] for i in chosen_idxs]

    fig = plt.figure(figsize=(12.2, 6.4))
    gs = fig.add_gridspec(3, 5, width_ratios=[1.45, 0.16, 1.0, 1.0, 1.0], wspace=0.14, hspace=0.32)

    # Left column spanning all 3 rows split into 2 quantitative panels (a1: size/texture strata, a2: decoupling correlations)
    gs_left = gs[:, 0].subgridspec(2, 1, hspace=0.45)

    # (a) Size & Texture Strata: Spatial (1-Dice) vs Semantic High-Disagreement Rate
    ax_a = fig.add_subplot(gs_left[0, 0])
    st_tex = e4["spatial_semantic_decoupling"]["stratified_texture"]
    st_sz  = e4["spatial_semantic_decoupling"]["stratified_size"]
    strata = [
        ("Small\n<6mm", st_sz["Small_<6mm"]["mean_1mDice"], st_sz["Small_<6mm"]["high_dis_rate"]),
        ("Med\n6-10mm", st_sz["Medium_6_10mm"]["mean_1mDice"], st_sz["Medium_6_10mm"]["high_dis_rate"]),
        ("Large\n>=10mm", st_sz["Large_>=10mm"]["mean_1mDice"], st_sz["Large_>=10mm"]["high_dis_rate"]),
        ("GGO/\nPart-Sol", st_tex["GGO_PartSolid"]["mean_1mDice"], st_tex["GGO_PartSolid"]["high_dis_rate"]),
        ("Solid\nDom.", st_tex["Solid_Dominant"]["mean_1mDice"], st_tex["Solid_Dominant"]["high_dis_rate"]),
    ]
    sx = np.arange(len(strata))
    w = 0.36
    ax_a.bar(sx - w/2, [s[1] for s in strata], w, color=C_SOFT, alpha=0.88, label="Spatial Dis. (1 - Dice)")
    ax_a.bar(sx + w/2, [s[2] for s in strata], w, color=C_OURS, alpha=0.88, label="Semantic High-Dis. Rate")
    ax_a.set_xticks(sx)
    ax_a.set_xticklabels([s[0] for s in strata], fontsize=6.7)
    ax_a.set_ylabel("Rate / Dissimilarity")
    ax_a.set_title("(a) Spatial vs. Semantic Disagreement\nby Size & Texture (n = 1,880)")
    ax_a.set_ylim(0, 0.78)
    ax_a.legend(loc="upper left", frameon=True, fontsize=6.4)

    # (b) Decoupling Correlation Summary
    ax_b = fig.add_subplot(gs_left[1, 0])
    ov = e4["spatial_semantic_decoupling"]["overall"]
    corr_labels = [
        "1-Dice vs Mal.Std\n(Raw Spearman)",
        "1-Dice vs Mal.Std\n(Partial, ctrl Vol)",
        "Shell Frac vs Mal.Std\n(Partial, ctrl Vol)",
        "Volume CV vs Mal.Std\n(Raw Spearman)",
    ]
    corr_vals = [
        ov["spearman_1mDice_vs_malStd"],
        ov["partial_spearman_1mDice_vs_malStd_ctrlVol"],
        ov["partial_spearman_shellFrac_vs_malStd_ctrlVol"],
        ov["spearman_volCV_vs_malStd"],
    ]
    cy = np.arange(len(corr_labels))
    ax_b.axvline(0.0, color="#2C3E50", lw=1.0)
    ax_b.axvspan(-0.10, 0.10, color="#D5F5E3", alpha=0.45, label="|rho| < 0.10 (Decoupled)")
    ax_b.barh(cy, corr_vals, 0.52, color=[C_SOFT if v < 0 else C_TEAL for v in corr_vals], alpha=0.90)
    for i, v in enumerate(corr_vals):
        ax_b.text(v + (0.008 if v >= 0 else -0.008), i, f"{v:+.3f}",
                  va="center", ha="left" if v >= 0 else "right", fontsize=6.8, fontweight="bold")
    ax_b.set_yticks(cy)
    ax_b.set_yticklabels(corr_labels, fontsize=6.6)
    ax_b.set_xlim(-0.20, 0.20)
    ax_b.set_xlabel("Spearman Correlation (rho)")
    ax_b.set_title("(b) Near-Zero Spatial-Semantic Coupling")
    ax_b.legend(loc="lower right", frameon=True, fontsize=6.3)

    # Right 3x3 Qualitative Dual-Head Swin-Tiny Grad-CAM cases
    col_titles = ["Axial CT + Contours\n(Cyan: Inter., Yellow: Union)",
                  "Consensus-Head\nGrad-CAM",
                  "Dispersion-Head\nGrad-CAM"]
    case_tags = [
        "Case 1: Conflict\nMean=3.25, SD=0.96\nDice=0.81",
        "Case 2: Conflict\nMean=3.00, SD=0.82\nDice=0.70",
        "Case 3: Unanimous\nMean=3.00, SD=0.00\nDice=0.97",
    ]
    for ri, (c, tag) in enumerate(zip(chosen, case_tags)):
        hu = c["hu_ax"].astype(np.float32)
        hu_disp = np.clip((hu + 1000.0) / 1400.0, 0.0, 1.0)
        mu = c["mask_union_ax"].astype(np.float32)
        mi = c["mask_inter_ax"].astype(np.float32)
        cam_c = c["cam_cons"].astype(np.float32)
        cam_d = c["cam_disp"].astype(np.float32)

        for ci in range(3):
            ax = fig.add_subplot(gs[ri, ci + 2])
            ax.imshow(hu_disp, cmap="gray", vmin=0, vmax=1)
            if ci == 0:
                ax.contour(mu, levels=[0.5], colors=["#F4D03F"], linewidths=1.1, linestyles="--")
                ax.contour(mi, levels=[0.5], colors=["#00E5FF"], linewidths=1.1, linestyles="-")
                ax.set_ylabel(tag, fontsize=6.4, fontweight="bold", color=C_OURS if ri < 2 else C_ORD, labelpad=4)
            elif ci == 1:
                ax.imshow(cam_c, cmap="inferno", alpha=0.52, vmin=0, vmax=1)
                ax.contour(mi, levels=[0.5], colors=["#00E5FF"], linewidths=0.8, linestyles="-")
            else:
                ax.imshow(cam_d, cmap="inferno", alpha=0.52, vmin=0, vmax=1)
                ax.contour(mu, levels=[0.5], colors=["#F4D03F"], linewidths=0.8, linestyles="--")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color("#BDC3C7")
                sp.set_linewidth(0.7)
            if ri == 0:
                ax.set_title(col_titles[ci], fontsize=7.8, fontweight="bold")

    fig.suptitle("(c) Representative Swin-Tiny MGA-Net Dual-Head Attribution Cases (Test Set)",
                 x=0.69, y=0.985, fontsize=8.8, fontweight="bold")
    save_both(fig, "fig6_spatial_semantic_audit.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate all 6 600-DPI publication figures.")
    parser.add_argument("--results-dir", default="results", help="Directory containing JSON/NPZ results")
    parser.add_argument("--out-dir", default="figures", help="Output directory for 600-DPI PNG figures")
    args = parser.parse_args()
    RES_DIR = args.results_dir
    OUT_DIR = args.out_dir
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("All 6 figures generated cleanly at 600 DPI.")
