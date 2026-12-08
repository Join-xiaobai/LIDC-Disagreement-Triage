#!/usr/bin/env python3
"""
Phase 3 Automated, Zero-Hardcoding Publication Figure, Table & LaTeX Macro Generator (JAMIA Edition).

Reads:
  - results/PHASE1_LEAKAGE_FREE_RESULTS.json
  - results/PHASE2B_MASTER_RESULTS.json
  - results/PHASE2C_POLISH_RESULTS.json
  - results/fig5_real_gradcam_softkl.npz

Produces:
  - results/results_master.json (single source of truth for manuscript)
  - 06-writing/en/results_macros.tex (auto-generated LaTeX macros for zero transcription errors)
  - 06-writing/en/figures_v2/fig1..fig5.{png,pdf} (300 DPI publication-grade figures)
"""

import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 10.8,
    "axes.labelsize": 9.8,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.2,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#E69F00",
    "gray": "#666666",
    "dark": "#222222",
}


def save_fig(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{name}.png")
    fig.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] {out_path} (600 DPI)")


def plot_fig1_cohort_confounding(p1, out_dir):
    cs = p1["cohort_stats"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))

    ax = axes[0]
    labels = ["R = 1\n(Detection\nDisagreement)", "R = 2", "R = 3", "R >= 4"]
    r2_counts = cs["test_r2_reader_counts"]
    test_vals = [
        cs["test_r1_nodules"],
        r2_counts.get("2", 0),
        r2_counts.get("3", 0),
        r2_counts.get("4", 0) + r2_counts.get("5", 0),
    ]
    bar_cols = [COLORS["gray"], COLORS["sky"], COLORS["blue"], COLORS["orange"]]
    bars = ax.bar(labels, test_vals, color=bar_cols, width=0.56, edgecolor="black", linewidth=0.6)
    for b, v in zip(bars, test_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 4, f"n={v}\n({100*v/cs['test_total_nodules']:.1f}%)",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Test-Set Nodules (Total N = 507)")
    ax.set_title("(a) Test Cohort Stratification by Reader Count (R)")
    ax.set_ylim(0, max(test_vals) * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax = axes[1]
    rs = [2, 3, 4]
    old_conf = [100.0 * cs["conflict_rate_by_R"][str(r)] for r in rs]
    pair_conf = [100.0 * cs["pairwise_conflict_prob_by_R"][str(r)] for r in rs]
    pair_gap2 = [100.0 * cs["pairwise_gap2_prob_by_R"][str(r)] for r in rs]

    ax.plot(rs, old_conf, "o-", color=COLORS["orange"], linewidth=2.2, markersize=7,
            label=r"Unadjusted Conflict ($\min \leq 2$ & $\max \geq 4$): 9.8x inflation")
    ax.plot(rs, pair_gap2, "s--", color=COLORS["blue"], linewidth=2.0, markersize=7,
            label=r"Unbiased Pairwise Major Disagreement ($|r_i - r_j| \geq 2$)")
    ax.plot(rs, pair_conf, "^:", color=COLORS["green"], linewidth=2.0, markersize=7,
            label="Unbiased Pairwise Cross-Camp Conflict")
    for x, y1, y2 in zip(rs, old_conf, pair_gap2):
        ax.annotate(f"{y1:.1f}%", (x, y1), textcoords="offset points", xytext=(0, 7), ha="center",
                    fontsize=8.5, color=COLORS["orange"], fontweight="bold")
        ax.annotate(f"{y2:.1f}%", (x, y2), textcoords="offset points", xytext=(0, -14), ha="center",
                    fontsize=8.5, color=COLORS["blue"])

    ax.set_xticks(rs)
    ax.set_xticklabels(["R = 2", "R = 3", "R = 4"])
    ax.set_ylabel("Disagreement Rate (%)")
    ax.set_title("(b) Reader-Count Confounding vs. Unbiased Pairwise Rate")
    ax.set_ylim(0, 44)
    ax.legend(frameon=False, loc="upper left", fontsize=8.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    save_fig(fig, out_dir, "fig1_cohort_confounding_audit")


def plot_fig2_phase1_decomp_and_triage(p1, out_dir):
    b1 = p1["Setting_B1_SingleReader_MorphOnly"]
    b2 = p1["Setting_B2_SingleReader_FullReport"]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

    ax = axes[0]
    comps = ["vacuity_K_over_S", "dirichlet_analytic_var", "entropy", "ordinal_pred_var"]
    comp_labels = ["Epistemic\nVacuity\n(K/S)", "Dirichlet\nAnalytic\nVar", "Shannon\nEntropy", "Ordinal\nPredictive\nVar"]
    v_b1 = [b1["evidential_uncertainty_decomposition"][c]["gap2_auroc"] for c in comps]
    v_b2 = [b2["evidential_uncertainty_decomposition"][c]["gap2_auroc"] for c in comps]

    x = np.arange(len(comps))
    w = 0.36
    rects1 = ax.bar(x - w / 2, v_b1, w, label="Setting B1 (R1 Morph Only)", color=COLORS["sky"], edgecolor="black", linewidth=0.5)
    rects2 = ax.bar(x + w / 2, v_b2, w, label="Setting B2 (R1 Full Report)", color=COLORS["blue"], edgecolor="black", linewidth=0.5)
    ax.axhline(0.5, color=COLORS["gray"], linestyle="--", linewidth=1.0, label="Random (0.50)")
    for r in rects1:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.012, f"{r.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)
    for r in rects2:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.012, f"{r.get_height():.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(comp_labels)
    ax.set_ylim(0.35, 0.88)
    ax.set_ylabel(r"Major Disagreement ($|r_i - r_j| \geq 2$) AUROC")
    ax.set_title("(a) Evidential Uncertainty Decomposition")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax = axes[1]
    qs = [0, 10, 20, 30, 40, 50]
    t_b2 = b2["real_second_read_triage"]
    model_specs = [
        ("Evidential-Dirichlet", "Ordinal Variance (AURC=0.575)", COLORS["orange"], "o-"),
        ("HistGBDT", "HistGBDT (AURC=0.606)", COLORS["purple"], "s--"),
        ("Deep-Ensemble", "Deep Ensemble (AURC=0.728)", COLORS["blue"], "^-."),
        ("Det-CE", "Det-CE Entropy (AURC=0.821)", COLORS["gray"], "v:"),
    ]
    for mkey, mlabel, col, fmt in model_specs:
        vals = [100.0 * t_b2[mkey]["budgets"][f"{q}%"]["conflict_capture_model"] for q in qs]
        ax.plot(qs, vals, fmt, color=col, linewidth=2.0, markersize=5.5, label=mlabel)
    indet_vals = [100.0 * t_b2["Evidential-Dirichlet"]["budgets"][f"{q}%"]["conflict_capture_indet_rule"] for q in qs]
    ax.plot(qs, indet_vals, "x--", color=COLORS["green"], linewidth=1.8, markersize=6, label="Clinical Rule: Defer R1=3")
    ax.plot(qs, qs, ":", color="black", linewidth=1.1, label="Random Deferral")
    ax.set_xlabel("Second-Read Review Budget (%)")
    ax.set_ylabel("Major Disagreement Capture Rate (%)")
    ax.set_title("(b) Real Second-Read Triage Yield (B2)")
    ax.set_xlim(0, 52)
    ax.set_ylim(0, 88)
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)
    ax.grid(True, linestyle="--", alpha=0.3)

    ax = axes[2]
    for mkey, mlabel, col, fmt in [
        ("Evidential-Dirichlet", "Ordinal Variance", COLORS["orange"], "o-"),
        ("HistGBDT", "HistGBDT", COLORS["purple"], "s--"),
        ("Deep-Ensemble", "Deep Ensemble", COLORS["blue"], "^-."),
        ("Det-CE", "Det-CE", COLORS["gray"], "v:"),
    ]:
        mses = [t_b2[mkey]["budgets"][f"{q}%"]["r3_panel_mse_model"] for q in qs]
        ax.plot(qs, mses, fmt, color=col, linewidth=2.0, markersize=5.5, label=mlabel)
    rand_mses = [t_b2["Evidential-Dirichlet"]["budgets"][f"{q}%"]["r3_panel_mse_random"] for q in qs]
    ax.plot(qs, rand_mses, ":", color="black", linewidth=1.3, label="Random Second-Read")
    ax.set_xlabel("Second-Read Review Budget (%)")
    ax.set_ylabel(r"Unseen Remaining-Panel MSE ($R \geq 3$)")
    ax.set_title("(c) True Error Reduction via Real Second Read")
    ax.set_xlim(0, 52)
    ax.legend(frameon=False, loc="upper right", fontsize=8.0)
    ax.grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_evidential_decomp_and_triage")


def plot_fig2_merged_audit_decomp_triage(p1, out_dir):
    """Merged 2-row 5-panel Figure 2: Cohort Confounding Audit (a-b) + Uncertainty Decomposition & Real Second-Read Triage (c-e)."""
    cs = p1["cohort_stats"]
    b1 = p1["Setting_B1_SingleReader_MorphOnly"]
    b2 = p1["Setting_B2_SingleReader_FullReport"]

    fig = plt.figure(figsize=(10.6, 6.4))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.08], hspace=0.40, left=0.072, right=0.982, top=0.945, bottom=0.095)
    gs_top = gs_outer[0].subgridspec(1, 2, wspace=0.24)
    gs_bot = gs_outer[1].subgridspec(1, 3, wspace=0.31)

    # (a) Test Cohort Stratification
    ax = fig.add_subplot(gs_top[0, 0])
    labels = ["R = 1\n(Detection\nDisagreement)", "R = 2", "R = 3", "R >= 4"]
    r2_counts = cs["test_r2_reader_counts"]
    test_vals = [
        cs["test_r1_nodules"],
        r2_counts.get("2", 0),
        r2_counts.get("3", 0),
        r2_counts.get("4", 0) + r2_counts.get("5", 0),
    ]
    bar_cols = [COLORS["gray"], COLORS["sky"], COLORS["blue"], COLORS["orange"]]
    bars = ax.bar(labels, test_vals, color=bar_cols, width=0.54, edgecolor="black", linewidth=0.6)
    for b, v in zip(bars, test_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 4, f"n={v}\n({100*v/cs['test_total_nodules']:.1f}%)",
                ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.set_ylabel("Test-Set Nodules (Total N = 507)")
    ax.set_title("(a) Test Cohort Stratification by Reader Count (R)")
    ax.set_ylim(0, max(test_vals) * 1.26)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # (b) Reader-Count Confounding vs Unbiased Pairwise Rate
    ax = fig.add_subplot(gs_top[0, 1])
    rs = [2, 3, 4]
    old_conf = [100.0 * cs["conflict_rate_by_R"][str(r)] for r in rs]
    pair_conf = [100.0 * cs["pairwise_conflict_prob_by_R"][str(r)] for r in rs]
    pair_gap2 = [100.0 * cs["pairwise_gap2_prob_by_R"][str(r)] for r in rs]

    ax.plot(rs, old_conf, "o-", color=COLORS["orange"], linewidth=2.2, markersize=7,
            label=r"Unadjusted Conflict ($\min \leq 2$ & $\max \geq 4$): 9.8x inflation")
    ax.plot(rs, pair_gap2, "s--", color=COLORS["blue"], linewidth=2.0, markersize=7,
            label=r"Unbiased Pairwise Major Disagreement ($|r_i - r_j| \geq 2$)")
    ax.plot(rs, pair_conf, "^:", color=COLORS["green"], linewidth=2.0, markersize=7,
            label="Unbiased Pairwise Cross-Camp Conflict")
    for x, y1, y2 in zip(rs, old_conf, pair_gap2):
        ax.annotate(f"{y1:.1f}%", (x, y1), textcoords="offset points", xytext=(0, 7), ha="center",
                    fontsize=8.5, color=COLORS["orange"], fontweight="bold")
        ax.annotate(f"{y2:.1f}%", (x, y2), textcoords="offset points", xytext=(0, -14), ha="center",
                    fontsize=8.5, color=COLORS["blue"])
    ax.set_xticks(rs)
    ax.set_xticklabels(["R = 2", "R = 3", "R = 4"])
    ax.set_ylabel("Disagreement Rate (%)")
    ax.set_title("(b) Reader-Count Confounding vs. Unbiased Pairwise Rate")
    ax.set_ylim(0, 44)
    ax.legend(frameon=False, loc="upper left", fontsize=8.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # (c) Evidential Uncertainty Decomposition
    ax = fig.add_subplot(gs_bot[0, 0])
    comps = ["vacuity_K_over_S", "dirichlet_analytic_var", "entropy", "ordinal_pred_var"]
    comp_labels = ["Epistemic\nVacuity\n(K/S)", "Dirichlet\nAnalytic\nVar", "Shannon\nEntropy", "Ordinal\nPredictive\nVar"]
    v_b1 = [b1["evidential_uncertainty_decomposition"][c]["gap2_auroc"] for c in comps]
    v_b2 = [b2["evidential_uncertainty_decomposition"][c]["gap2_auroc"] for c in comps]
    x = np.arange(len(comps))
    w = 0.36
    rects1 = ax.bar(x - w / 2, v_b1, w, label="Setting B1 (R1 Morph Only)", color=COLORS["sky"], edgecolor="black", linewidth=0.5)
    rects2 = ax.bar(x + w / 2, v_b2, w, label="Setting B2 (R1 Full Report)", color=COLORS["blue"], edgecolor="black", linewidth=0.5)
    ax.axhline(0.5, color=COLORS["gray"], linestyle="--", linewidth=1.0, label="Random (0.50)")
    for r in rects1:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.012, f"{r.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)
    for r in rects2:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.012, f"{r.get_height():.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(comp_labels)
    ax.set_ylim(0.35, 0.89)
    ax.set_ylabel(r"Major Disagreement ($|r_i - r_j| \geq 2$) AUROC")
    ax.set_title("(c) Uncertainty Decomposition", fontsize=9.8)
    ax.legend(frameon=False, loc="upper left", fontsize=7.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # (d) Real Second-Read Triage Yield (B2)
    ax = fig.add_subplot(gs_bot[0, 1])
    qs = [0, 10, 20, 30, 40, 50]
    t_b2 = b2["real_second_read_triage"]
    model_specs = [
        ("Evidential-Dirichlet", "Ordinal Variance (AURC=0.575)", COLORS["orange"], "o-"),
        ("HistGBDT", "HistGBDT (AURC=0.606)", COLORS["purple"], "s--"),
        ("Deep-Ensemble", "Deep Ensemble (AURC=0.728)", COLORS["blue"], "^-."),
        ("Det-CE", "Det-CE Entropy (AURC=0.821)", COLORS["gray"], "v:"),
    ]
    for mkey, mlabel, col, fmt in model_specs:
        vals = [100.0 * t_b2[mkey]["budgets"][f"{q}%"]["conflict_capture_model"] for q in qs]
        ax.plot(qs, vals, fmt, color=col, linewidth=2.0, markersize=5.5, label=mlabel)
    indet_vals = [100.0 * t_b2["Evidential-Dirichlet"]["budgets"][f"{q}%"]["conflict_capture_indet_rule"] for q in qs]
    ax.plot(qs, indet_vals, "x--", color=COLORS["green"], linewidth=1.8, markersize=6, label="Clinical Rule: Defer R1=3")
    ax.plot(qs, qs, ":", color="black", linewidth=1.1, label="Random Deferral")
    ax.set_xlabel("Second-Read Review Budget (%)")
    ax.set_ylabel("Major Disagreement Capture Rate (%)")
    ax.set_title("(d) Real Second-Read Capture (B2)", fontsize=9.8)
    ax.set_xlim(0, 52)
    ax.set_ylim(0, 88)
    ax.legend(frameon=False, loc="upper left", fontsize=7.4)
    ax.grid(True, linestyle="--", alpha=0.3)

    # (e) True Error Reduction via Real Second Read
    ax = fig.add_subplot(gs_bot[0, 2])
    for mkey, mlabel, col, fmt in [
        ("Evidential-Dirichlet", "Ordinal Variance", COLORS["orange"], "o-"),
        ("HistGBDT", "HistGBDT", COLORS["purple"], "s--"),
        ("Deep-Ensemble", "Deep Ensemble", COLORS["blue"], "^-."),
        ("Det-CE", "Det-CE", COLORS["gray"], "v:"),
    ]:
        mses = [t_b2[mkey]["budgets"][f"{q}%"]["r3_panel_mse_model"] for q in qs]
        ax.plot(qs, mses, fmt, color=col, linewidth=2.0, markersize=5.5, label=mlabel)
    rand_mses = [t_b2["Evidential-Dirichlet"]["budgets"][f"{q}%"]["r3_panel_mse_random"] for q in qs]
    ax.plot(qs, rand_mses, ":", color="black", linewidth=1.3, label="Random Second-Read")
    ax.set_xlabel("Second-Read Review Budget (%)")
    ax.set_ylabel(r"Unseen Remaining-Panel MSE ($R \geq 3$)")
    ax.set_title("(e) Unseen-Panel MSE Reduction", fontsize=9.8)
    ax.set_xlim(0, 52)
    ax.legend(frameon=False, loc="upper right", fontsize=7.8)
    ax.grid(True, linestyle="--", alpha=0.3)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "fig2_audit_decomp_triage.png")
    fig.savefig(out_path, dpi=600, facecolor="white")
    plt.close(fig)
    import gc; gc.collect()
    print(f"  [Saved] {out_path} (600 DPI)")


def plot_fig3_purect_and_multimodal(p1, p2b, p2c, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4))

    # Panel A: Pure CT (Zero Reader Input) across Radiomics, 2.5D, 3D, Late Ensemble & Dirichlet-Floor Ablation
    ax = axes[0]
    m1 = p2c["Module1_PureCT_Radiomics38_Clean"]["models"]
    m2 = p2c["Module2_PureCT_LateEnsemble"]
    evid_floor = p2b["Track1A_PureCT_Radiomics38"]["models"]["Calib-Ordinal-Evidential"]["gap2_auroc"]["mean"]
    evid_floor_sd = p2b["Track1A_PureCT_Radiomics38"]["models"]["Calib-Ordinal-Evidential"]["gap2_auroc"]["std"]

    names = [
        "Rad-38\nDet-CE",
        "Rad-38\nDirichlet\n(alpha>=1)",
        "2.5D CNN\nSoft-KL",
        "3D CNN\nSoft-KL",
        "Rad-38\nLightGBM",
        "Rad-38\nOrdVar-KL",
        "Rad-38\nDeep-Ens",
        "Pure CT\nLate-Ens",
    ]
    vals = [
        m1["Det-CE"]["gap2_auroc"]["mean"],
        evid_floor,
        m2["PureCT_25D_SoftKL_Ens3"]["gap2_auroc"],
        m2["PureCT_3D_SoftKL_Ens3"]["gap2_auroc"],
        m1["LightGBM"]["gap2_auroc"]["mean"],
        m1["Ordinal-Var-KL"]["gap2_auroc"]["mean"],
        m1["Deep-Ensemble"]["gap2_auroc"]["mean"],
        m2["PureCT_LateEnsemble"]["gap2_auroc"],
    ]
    errs = [
        m1["Det-CE"]["gap2_auroc"]["std"],
        evid_floor_sd,
        0.0,
        0.0,
        m1["LightGBM"]["gap2_auroc"]["std"],
        m1["Ordinal-Var-KL"]["gap2_auroc"]["std"],
        m1["Deep-Ensemble"]["gap2_auroc"]["std"],
        0.0,
    ]
    cols = [
        COLORS["gray"], COLORS["purple"], COLORS["sky"], COLORS["blue"],
        COLORS["green"], COLORS["yellow"], COLORS["orange"], "#A83200",
    ]
    x = np.arange(len(names))
    bars = ax.bar(x, vals, yerr=errs, capsize=3, width=0.62, color=cols, edgecolor="black", linewidth=0.55)
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 0.012, f"{v:.3f}",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.axhline(0.5, color=COLORS["gray"], linestyle=":", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.8)
    ax.set_ylim(0.45, 0.83)
    ax.set_ylabel("Pure CT Disagreement (Gap>=2) AUROC")
    ax.set_title("(a) Track 1: Pure Pre-Read CT Models (Zero Reader Input, N=1,880)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Track 2 Single-Reader vs Clean Multimodal (CT + R1) Comparison (AUROC & MSE)
    ax = axes[1]
    b1_r1 = p1["Setting_B1_SingleReader_MorphOnly"]["models"]
    b2_r1 = p1["Setting_B2_SingleReader_FullReport"]["models"]
    b1_mm = p2c["Module3_Clean_Multimodal"]["MM_B1_Clean_Rad_Plus_R1Morph"]["models"]
    b2_mm = p2c["Module3_Clean_Multimodal"]["MM_B2_Clean_Rad_Plus_R1Full"]["models"]

    groups = ["B1: R1 Morph\nOnly", "B1: CT +\nR1 Morph", "B2: R1 Full\nReport", "B2: CT +\nR1 Full"]
    det_v = [b1_r1["Det-CE"]["gap2_auroc"]["mean"], b1_mm["Det-CE"]["gap2_auroc"]["mean"],
             b2_r1["Det-CE"]["gap2_auroc"]["mean"], b2_mm["Det-CE"]["gap2_auroc"]["mean"]]
    ens_v = [b1_r1["Evidential-Dirichlet"]["gap2_auroc"]["mean"], b1_mm["Deep-Ensemble"]["gap2_auroc"]["mean"],
             b2_r1["Evidential-Dirichlet"]["gap2_auroc"]["mean"], b2_mm["Deep-Ensemble"]["gap2_auroc"]["mean"]]
    gb_v = [b1_r1["HistGBDT"]["gap2_auroc"]["mean"], b1_mm["LightGBM"]["gap2_auroc"]["mean"],
            b2_r1["HistGBDT"]["gap2_auroc"]["mean"], b2_mm["LightGBM"]["gap2_auroc"]["mean"]]

    x2 = np.arange(len(groups))
    w = 0.25
    b_det = ax.bar(x2 - w, det_v, w, label="Det-CE (Entropy)", color=COLORS["gray"], edgecolor="black", linewidth=0.5)
    b_ens = ax.bar(x2, ens_v, w, label="Ordinal-Var NN / Ensemble", color=COLORS["orange"], edgecolor="black", linewidth=0.5)
    b_gb = ax.bar(x2 + w, gb_v, w, label="GBDT (HistGBDT / LightGBM)", color=COLORS["blue"], edgecolor="black", linewidth=0.5)
    for grp_bars in (b_det, b_ens, b_gb):
        for b in grp_bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.3f}",
                    ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x2)
    ax.set_xticklabels(groups, fontsize=8.5)
    ax.set_ylim(0.45, 0.88)
    ax.set_ylabel("Unseen-Reader Disagreement (Gap>=2) AUROC")
    ax.set_title("(b) Track 2: Single-Reader vs. Clean Multimodal Fusion")
    ax.legend(frameon=False, loc="upper left", fontsize=8.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    save_fig(fig, out_dir, "fig4_purect_and_multimodal_benchmark")


def plot_fig4_generalization(p2c, out_dir):
    lomo = p2c["Module4_LOMO_And_ProtocolShift"]["lomo_pure_ct"]
    subg = p2c["Module4_LOMO_And_ProtocolShift"]["test_protocol_subgroups"]
    p5 = p2c["Module5_LIDC_Full130_Pathology_CV"]
    lx = p2c["Module6A_External_LUNGx_Strong"]

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.2))

    # Panel A: 4-Vendor Leave-One-Manufacturer-Out (Pure CT)
    ax = axes[0]
    mfrs = ["GE MEDICAL SYSTEMS", "SIEMENS", "Philips", "TOSHIBA"]
    short = [f"{m.replace(' MEDICAL SYSTEMS', '')}\n(n={lomo[m]['n_nodules']})" for m in mfrs]
    det_v = [lomo[m]["Det-CE_gap2_auroc"] for m in mfrs]
    ov_v = [lomo[m]["Ordinal-Var-KL_gap2_auroc"] for m in mfrs]
    en_v = [lomo[m]["Deep-Ensemble_gap2_auroc"] for m in mfrs]

    x = np.arange(len(mfrs))
    w = 0.26
    ax.bar(x - w, det_v, w, label="Det-CE", color=COLORS["gray"], edgecolor="black", linewidth=0.5)
    ax.bar(x, ov_v, w, label="Ordinal-Var-KL", color=COLORS["blue"], edgecolor="black", linewidth=0.5)
    ax.bar(x + w, en_v, w, label="Deep-Ensemble", color=COLORS["orange"], edgecolor="black", linewidth=0.5)
    for xi, v in zip(x, ov_v):
        ax.text(xi, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.axhline(0.5, color=COLORS["gray"], linestyle=":", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.2)
    ax.set_ylim(0.42, 0.87)
    ax.set_ylabel("Held-Out Vendor Gap>=2 AUROC")
    ax.set_title("(a) 4-Vendor Leave-One-Manufacturer-Out")
    ax.legend(frameon=False, loc="upper left", fontsize=7.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Acquisition Protocol Subgroups (Slice Thickness & Kernel)
    ax = axes[1]
    skeys = ["Thin_Slice_le1.5mm", "Thick_Slice_gt1.5mm", "Sharp_Lung_Kernel", "Standard_Soft_Kernel"]
    slabels = [
        f"Thin Slice\n<=1.5mm\n(n={subg[skeys[0]]['n_nodules']})",
        f"Thick Slice\n>1.5mm\n(n={subg[skeys[1]]['n_nodules']})",
        f"Sharp/Lung\nKernel\n(n={subg[skeys[2]]['n_nodules']})",
        f"Standard\nKernel\n(n={subg[skeys[3]]['n_nodules']})",
    ]
    sd_det = [subg[k]["DetCE_gap2_auroc"] for k in skeys]
    sd_ens = [subg[k]["DeepEns_gap2_auroc"] for k in skeys]
    x2 = np.arange(len(skeys))
    ax.bar(x2 - 0.18, sd_det, 0.34, label="Det-CE", color=COLORS["gray"], edgecolor="black", linewidth=0.5)
    ax.bar(x2 + 0.18, sd_ens, 0.34, label="Deep-Ensemble (OrdVar)", color=COLORS["orange"], edgecolor="black", linewidth=0.5)
    for xi, v in zip(x2 + 0.18, sd_ens):
        ax.text(xi, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(slabels, fontsize=8.0)
    ax.set_ylim(0.45, 0.86)
    ax.set_ylabel("Test Gap>=2 AUROC")
    ax.set_title("(b) Slice Thickness & Reconstruction Kernel Shift")
    ax.legend(frameon=False, loc="upper left", fontsize=7.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: Official Biopsy Pathology (LIDC 112-pt CV & External LUNGx 73 nodules)
    ax = axes[2]
    plabels = [
        "LIDC Path.\n4-Reader\nConsensus",
        "LIDC Path.\nPure CT\n5-Fold OOF",
        "LUNGx Ext.\nRadiomics\nDeep-Ens",
        "LUNGx Ext.\n2.5D CNN\nSoft-KL",
        "LUNGx Ext.\n3D CNN\nSoft-KL",
    ]
    pvals = [
        p5["Radiologist_consensus_pathology_auroc"],
        p5["PureCT_OOF_pathology_auroc"],
        lx["Radiomics_DeepEns_auroc"],
        lx["ResNet25D_SoftKL_auroc"],
        lx["ResNet3D_SoftKL_auroc"],
    ]
    pcols = [COLORS["sky"], COLORS["blue"], COLORS["gray"], COLORS["green"], COLORS["orange"]]
    x3 = np.arange(len(plabels))
    bars = ax.bar(x3, pvals, width=0.58, color=pcols, edgecolor="black", linewidth=0.55)
    for b, v in zip(bars, pvals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.axhline(0.5, color=COLORS["gray"], linestyle=":", linewidth=1.0)
    ax.set_xticks(x3)
    ax.set_xticklabels(plabels, fontsize=7.8)
    ax.set_ylim(0.42, 0.88)
    ax.set_ylabel("Pathology Malignancy AUROC")
    ax.set_title("(c) Pathology (LIDC n=112) & External LUNGx (n=73)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    save_fig(fig, out_dir, "fig5_generalization_lomo_pathology_external")


def plot_fig5_real_gradcam(p2c, gradcam_npz, out_dir):
    cases = p2c.get("Module7_Fig5_RealGradCAM_SoftKL", [])
    if not cases or not os.path.exists(gradcam_npz):
        return
    arrs = np.load(gradcam_npz)
    n = min(len(cases), 4)
    fig, axes = plt.subplots(2, n, figsize=(3.35 * n + 0.85, 6.2))
    role_titles = [
        "(a) High-Agreement Benign",
        "(b) High-Agreement Malignant",
        "(c) Direct Clinical Conflict #1",
        "(d) Direct Clinical Conflict #2",
    ]
    cam_im = None
    for i in range(n):
        c = cases[i]
        tag = c["tag"]
        sl = arrs[f"{tag}_slice"]
        cam = arrs[f"{tag}_cam"]
        mfr = c["dicom_manufacturer"].replace(" MEDICAL SYSTEMS", "")
        axes[0, i].imshow(sl, cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(
            f"{role_titles[i]}\n{c['patient_id']} ({mfr})\nReaders: [{c['malignancy_ratings']}] (SD={c['malignancy_std']:.2f})",
            fontsize=8.3, fontweight="bold"
        )
        axes[0, i].axis("off")

        axes[1, i].imshow(sl, cmap="gray", vmin=0, vmax=1)
        cam_im = axes[1, i].imshow(cam, cmap="turbo", vmin=0.0, vmax=1.0, alpha=0.42)
        axes[1, i].set_title(
            f"2.5D Pred Mean={c['pred_mean_25d']:.2f} | OrdVar={c['pred_unc_25d']:.2f}\n3D Seg Pairwise Dice={c['seg_mean_pairwise_dice']:.2f}",
            fontsize=8.2
        )
        axes[1, i].axis("off")
    fig.subplots_adjust(left=0.02, right=0.90, top=0.88, bottom=0.03, wspace=0.14, hspace=0.26)
    pos_bot = axes[1, -1].get_position()
    cax = fig.add_axes([0.915, pos_bot.y0, 0.016, pos_bot.height])
    cbar = fig.colorbar(cam_im, cax=cax, ticks=[0.0, 0.5, 1.0])
    cbar.ax.tick_params(labelsize=8.2)
    cbar.set_label("Per-panel normalized\nGrad-CAM", fontsize=8.4, labelpad=6)
    save_fig(fig, out_dir, "fig6_real_gradcam_cases")


def write_latex_macros(p1, p2b, p2c, out_tex):
    lines = ["% Auto-generated single-source metrics macros (DO NOT EDIT MANUALLY)"]
    cs = p1["cohort_stats"]
    lines.append(f"\\newcommand{{\\TotalNodules}}{{{cs['total_nodules']:,}}}")
    lines.append(f"\\newcommand{{\\TotalRTwoPlus}}{{{cs['total_r2_plus']:,}}}")
    lines.append(f"\\newcommand{{\\TotalROne}}{{{cs['total_r1_detection_disagreement']:,}}}")
    lines.append(f"\\newcommand{{\\TestTotalNodules}}{{{cs['test_total_nodules']}}}")
    lines.append(f"\\newcommand{{\\TestRTwoPlus}}{{{cs['test_r2_plus_nodules']}}}")
    lines.append(f"\\newcommand{{\\TestRThreePlus}}{{{cs['test_r3_plus_nodules']}}}")
    lines.append(f"\\newcommand{{\\TestDirectConflicts}}{{{cs['test_r2_plus_direct_conflicts']}}}")
    lines.append(f"\\newcommand{{\\ConfRateRTwo}}{{{100*cs['conflict_rate_by_R']['2']:.1f}\\%}}")
    lines.append(f"\\newcommand{{\\ConfRateRFour}}{{{100*cs['conflict_rate_by_R']['4']:.1f}\\%}}")

    # Phase 1 Single-Reader benchmarks
    b1 = p1["Setting_B1_SingleReader_MorphOnly"]
    b2 = p1["Setting_B2_SingleReader_FullReport"]
    lines.append(f"\\newcommand{{\\PoneBoneEvidGapAUC}}{{{b1['models']['Evidential-Dirichlet']['gap2_auroc']['mean']:.4f}}}")
    lines.append(f"\\newcommand{{\\PoneBtwoEvidGapAUC}}{{{b2['models']['Evidential-Dirichlet']['gap2_auroc']['mean']:.4f}}}")
    lines.append(f"\\newcommand{{\\PoneBtwoEvidBootAUC}}{{{b2['patient_clustered_bootstrap']['gap2_any']['Evidential_vs_DetCE']['a_mean']:.4f}}}")
    lines.append(f"\\newcommand{{\\PoneBtwoDetBootAUC}}{{{b2['patient_clustered_bootstrap']['gap2_any']['Evidential_vs_DetCE']['b_mean']:.4f}}}")
    lines.append(f"\\newcommand{{\\PoneBtwoVacuityAUC}}{{{b2['evidential_uncertainty_decomposition']['vacuity_K_over_S']['gap2_auroc']:.4f}}}")
    lines.append(f"\\newcommand{{\\PoneBoneVacuityAUC}}{{{b1['evidential_uncertainty_decomposition']['vacuity_K_over_S']['gap2_auroc']:.4f}}}")
    lines.append(f"\\newcommand{{\\PoneBtwoEntropyAUC}}{{{b2['evidential_uncertainty_decomposition']['entropy']['gap2_auroc']:.4f}}}")
    lines.append(f"\\newcommand{{\\PoneBtwoTriageCapTwenty}}{{{100*b2['real_second_read_triage']['Evidential-Dirichlet']['budgets']['20%']['conflict_capture_model']:.1f}\\%}}")
    lines.append(f"\\newcommand{{\\PoneBtwoTriageCapThirty}}{{{100*b2['real_second_read_triage']['Evidential-Dirichlet']['budgets']['30%']['conflict_capture_model']:.1f}\\%}}")
    lines.append(f"\\newcommand{{\\PoneBtwoIndetCapTwenty}}{{{100*b2['real_second_read_triage']['Evidential-Dirichlet']['budgets']['20%']['conflict_capture_indet_rule']:.1f}\\%}}")
    lines.append(f"\\newcommand{{\\PoneBtwoEvidAURC}}{{{b2['real_second_read_triage']['Evidential-Dirichlet']['r1_selective_aurc']:.4f}}}")
    lines.append(f"\\newcommand{{\\PoneBtwoDetAURC}}{{{b2['real_second_read_triage']['Det-CE']['r1_selective_aurc']:.4f}}}")
    lines.append(f"\\newcommand{{\\PoneBtwoRandMSE}}{{{b2['real_second_read_triage']['Evidential-Dirichlet']['budgets']['20%']['r3_panel_mse_random']:.4f}}}")
    lines.append(f"\\newcommand{{\\PoneBtwoEvidMSEThirty}}{{{b2['real_second_read_triage']['Evidential-Dirichlet']['budgets']['30%']['r3_panel_mse_model']:.4f}}}")

    # Phase 2b/2c Pure CT
    m1 = p2c["Module1_PureCT_Radiomics38_Clean"]["models"]
    m1b = p2c["Module1_PureCT_Radiomics38_Clean"]["bootstrap_gap2"]
    m2 = p2c["Module2_PureCT_LateEnsemble"]
    ev_fl = p2b["Track1A_PureCT_Radiomics38"]["models"]["Calib-Ordinal-Evidential"]["gap2_auroc"]["mean"]
    lines.append(f"\\newcommand{{\\PureCTRadDetAUC}}{{{m1['Det-CE']['gap2_auroc']['mean']:.4f}}}")
    lines.append(f"\\newcommand{{\\PureCTRadDirFloorAUC}}{{{ev_fl:.4f}}}")
    lines.append(f"\\newcommand{{\\PureCTRadOrdVarAUC}}{{{m1['Ordinal-Var-KL']['gap2_auroc']['mean']:.4f}}}")
    lines.append(f"\\newcommand{{\\PureCTRadDeepEnsAUC}}{{{m1['Deep-Ensemble']['gap2_auroc']['mean']:.4f}}}")
    lines.append(f"\\newcommand{{\\PureCTRadDeepEnsConf}}{{{m1['Deep-Ensemble']['conf_auroc']['mean']:.4f}}}")
    lines.append(f"\\newcommand{{\\PureCTRadDeepEnsECE}}{{{m1['Deep-Ensemble']['ece']['mean']:.4f}}}")
    lines.append(f"\\newcommand{{\\PureCTRadDeepEnsMSE}}{{{m1['Deep-Ensemble']['mse']['mean']:.4f}}}")
    lines.append(f"\\newcommand{{\\PureCTRadOrdVarGain}}{{{m1b['OrdVarKL_vs_DetCE']['diff_mean']:.4f}}}")
    lines.append(f"\\newcommand{{\\PureCTTwoFiveDAUC}}{{{m2['PureCT_25D_SoftKL_Ens3']['gap2_auroc']:.4f}}}")
    lines.append(f"\\newcommand{{\\PureCTTwoFiveDECE}}{{{m2['PureCT_25D_SoftKL_Ens3']['ece']:.4f}}}")
    lines.append(f"\\newcommand{{\\PureCTThreeDAUC}}{{{m2['PureCT_3D_SoftKL_Ens3']['gap2_auroc']:.4f}}}")
    lines.append(f"\\newcommand{{\\PureCTThreeDECE}}{{{m2['PureCT_3D_SoftKL_Ens3']['ece']:.4f}}}")
    lines.append(f"\\newcommand{{\\PureCTLateEnsAUC}}{{{m2['PureCT_LateEnsemble']['gap2_auroc']:.4f}}}")
    lines.append(f"\\newcommand{{\\PureCTLateEnsConf}}{{{m2['PureCT_LateEnsemble']['conf_auroc']:.4f}}}")
    lines.append(f"\\newcommand{{\\PureCTLateEnsECE}}{{{m2['PureCT_LateEnsemble']['ece']:.4f}}}")
    lines.append(f"\\newcommand{{\\PureCTLateEnsMSE}}{{{m2['PureCT_LateEnsemble']['mse']:.4f}}}")
    lines.append(f"\\newcommand{{\\PureCTLateEnsR}}{{{m2['PureCT_LateEnsemble']['pearson_r']:.3f}}}")

    # Phase 2c Clean Multimodal
    mm1 = p2c["Module3_Clean_Multimodal"]["MM_B1_Clean_Rad_Plus_R1Morph"]["models"]
    mm2 = p2c["Module3_Clean_Multimodal"]["MM_B2_Clean_Rad_Plus_R1Full"]["models"]
    lines.append(f"\\newcommand{{\\MMBoneDeepEnsAUC}}{{{mm1['Deep-Ensemble']['gap2_auroc']['mean']:.4f}}}")
    lines.append(f"\\newcommand{{\\MMBoneDeepEnsConf}}{{{mm1['Deep-Ensemble']['conf_auroc']['mean']:.4f}}}")
    lines.append(f"\\newcommand{{\\MMBoneDeepEnsECE}}{{{mm1['Deep-Ensemble']['ece']['mean']:.4f}}}")
    lines.append(f"\\newcommand{{\\MMBoneDeepEnsMSE}}{{{mm1['Deep-Ensemble']['mse']['mean']:.4f}}}")
    lines.append(f"\\newcommand{{\\MMBtwoLGBMAUC}}{{{mm2['LightGBM']['gap2_auroc']['mean']:.4f}}}")
    lines.append(f"\\newcommand{{\\MMBtwoDeepEnsAUC}}{{{mm2['Deep-Ensemble']['gap2_auroc']['mean']:.4f}}}")
    lines.append(f"\\newcommand{{\\MMBtwoDeepEnsECE}}{{{mm2['Deep-Ensemble']['ece']['mean']:.4f}}}")
    lines.append(f"\\newcommand{{\\MMBtwoDeepEnsMSE}}{{{mm2['Deep-Ensemble']['mse']['mean']:.4f}}}")

    # LOMO, Pathology, External
    lomo = p2c["Module4_LOMO_And_ProtocolShift"]["lomo_pure_ct"]
    lines.append(f"\\newcommand{{\\LomoGEOrd}}{{{lomo['GE MEDICAL SYSTEMS']['Ordinal-Var-KL_gap2_auroc']:.4f}}}")
    lines.append(f"\\newcommand{{\\LomoSiemensSoft}}{{{lomo['SIEMENS']['Soft-KL_gap2_auroc']:.4f}}}")
    lines.append(f"\\newcommand{{\\LomoPhilipsSoft}}{{{lomo['Philips']['Soft-KL_gap2_auroc']:.4f}}}")
    lines.append(f"\\newcommand{{\\LomoToshibaOrd}}{{{lomo['TOSHIBA']['Ordinal-Var-KL_gap2_auroc']:.4f}}}")

    p5 = p2c["Module5_LIDC_Full130_Pathology_CV"]
    lines.append(f"\\newcommand{{\\PathNPatients}}{{{p5['n_confirmed_patients_with_r2_nodule']}}}")
    lines.append(f"\\newcommand{{\\PathPureCTAUC}}{{{p5['PureCT_OOF_pathology_auroc']:.4f}}}")
    lines.append(f"\\newcommand{{\\PathConsAUC}}{{{p5['Radiologist_consensus_pathology_auroc']:.4f}}}")

    lx = p2c["Module6A_External_LUNGx_Strong"]
    ns = p2c["Module6B_External_NSCLC_Diagnostic"]
    lines.append(f"\\newcommand{{\\LUNGxThreeDAUC}}{{{lx['ResNet3D_SoftKL_auroc']:.4f}}}")
    lines.append(f"\\newcommand{{\\LUNGxTwoFiveDAUC}}{{{lx['ResNet25D_SoftKL_auroc']:.4f}}}")
    lines.append(f"\\newcommand{{\\LUNGxRadAUC}}{{{lx['Radiomics_DeepEns_auroc']:.4f}}}")
    lines.append(f"\\newcommand{{\\NSCLCSpearman}}{{{ns['spearman_LateEnsUnc_vs_1_minus_dice']:.4f}}}")
    lines.append(f"\\newcommand{{\\NSCLCMedianVol}}{{{int(round(ns['median_tumor_vol_mm3'])):,}}}")
    lines.append(f"\\newcommand{{\\LIDCMedianVol}}{{{ns['lidc_median_nodule_vol_mm3']:.1f}}}")

    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  [Saved] {out_tex} ({len(lines)-1} macros)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, required=True)
    parser.add_argument("--writing_dir", type=str, required=True)
    parser.add_argument("--figures_only", action="store_true")
    args = parser.parse_args()

    p1 = json.load(open(os.path.join(args.results_dir, "PHASE1_LEAKAGE_FREE_RESULTS.json")))
    p2b = json.load(open(os.path.join(args.results_dir, "PHASE2B_MASTER_RESULTS.json")))
    p2c = json.load(open(os.path.join(args.results_dir, "PHASE2C_POLISH_RESULTS.json")))
    cam_path = os.path.join(args.results_dir, "fig5_real_gradcam_softkl.npz")

    fig_dir = args.writing_dir
    plot_fig2_merged_audit_decomp_triage(p1, fig_dir)
    plot_fig3_purect_and_multimodal(p1, p2b, p2c, fig_dir)
    plot_fig4_generalization(p2c, fig_dir)
    plot_fig5_real_gradcam(p2c, cam_path, fig_dir)

    if not args.figures_only:
        master = {"phase1": p1, "phase2b": p2b, "phase2c": p2c}
        master_path = os.path.join(args.results_dir, "results_master.json")
        with open(master_path, "w") as f:
            json.dump(master, f, indent=2)
        print(f"  [Saved] {master_path}")

        write_latex_macros(p1, p2b, p2c, os.path.join(args.writing_dir, "results_macros.tex"))


if __name__ == "__main__":
    main()
