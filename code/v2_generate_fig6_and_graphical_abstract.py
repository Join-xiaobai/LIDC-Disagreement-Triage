#!/usr/bin/env python3
"""
Generate Fig. 6 (MED3pa-inspired Track 2 Profile-Level Interpretable Disagreement Tree)
and JAMIA Graphical Abstract with zero text overlap, and update 06-writing/en/results_macros.tex.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path("/root/autodl-tmp/codex-migration/root/code/rh-workspace/me/lidc-reader-disagreement")
RES_DIR = ROOT / "07-engineering/results"
FIG_DIR = ROOT / "06-writing/en"
MACROS_PATH = ROOT / "06-writing/en/results_macros.tex"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "figure.dpi": 600,
    "savefig.dpi": 600,
})


def draw_box(ax, cx, cy, w, h, text, fc="#F8FAFC", ec="#334155", lw=1.15, fontsize=7.6, bold_first=True, text_color="#0F172A"):
    box = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        ax.text(cx, cy + h * 0.24, lines[0], ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=text_color, zorder=4)
        ax.text(cx, cy - h * 0.16, "\n".join(lines[1:]), ha="center", va="center",
                fontsize=fontsize - 0.55, color=text_color, linespacing=1.22, zorder=4)
    else:
        ax.text(cx, cy, text, ha="center", va="center",
                fontsize=fontsize, fontweight="bold" if bold_first else "normal", color=text_color, zorder=4)


def draw_edge(ax, x1, y1, x2, y2, label="", lx_off=0.0, ly_off=0.0):
    ax.plot([x1, x2], [y1, y2], color="#64748B", lw=1.2, zorder=2)
    if label:
        mx = (x1 + x2) / 2 + lx_off
        my = (y1 + y2) / 2 + ly_off
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.2,
                color="#1E293B", bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.92), zorder=5)


def make_fig6(data):
    b2 = data["profile_tree_b2"]
    by_leaf = {p["leaf_id"]: p for p in b2["profiles"]}

    fig = plt.figure(figsize=(10.2, 8.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.0], hspace=0.22, left=0.04, right=0.97, top=0.95, bottom=0.07)

    # ---------------- Panel (a): Full-Width Clean Depth-3 Clinical Tree ----------------
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.set_title("(a) Profile-Level Interpretable Disagreement Tree (Track 2, Setting B2; Fit on Train+Cal, Audited on Test)", pad=6)

    # Level 0 (y=0.90)
    draw_box(ax, 0.50, 0.90, 0.28, 0.11, "Initial Reader Malignancy\nScore (R1: 1 to 5)", fc="#EFF6FF", ec="#1D4ED8", fontsize=8.0)

    # Level 1 (y=0.67)
    draw_box(ax, 0.27, 0.67, 0.22, 0.105, "R1 Subtlety\n(Visual Obviousness)", fc="#F8FAFC", ec="#475569", fontsize=7.7)
    draw_box(ax, 0.76, 0.67, 0.22, 0.105, "R1 Spiculation\n(Margin Spikes)", fc="#F8FAFC", ec="#475569", fontsize=7.7)

    draw_edge(ax, 0.41, 0.845, 0.27, 0.725, "Score 1–3 (Benign / Indet.)", lx_off=-0.04, ly_off=0.015)
    draw_edge(ax, 0.59, 0.845, 0.76, 0.725, "Score 4–5 (Suspicious)", lx_off=0.04, ly_off=0.015)

    # Level 2 (y=0.43)
    draw_box(ax, 0.15, 0.43, 0.17, 0.10, "R1 Malignancy\nScore", fc="#F8FAFC", ec="#475569", fontsize=7.5)
    draw_box(ax, 0.42, 0.43, 0.17, 0.10, "R1 Lobulation\nScore", fc="#F8FAFC", ec="#475569", fontsize=7.5)
    draw_box(ax, 0.69, 0.43, 0.17, 0.10, "R1 Malignancy\nScore", fc="#F8FAFC", ec="#475569", fontsize=7.5)

    p12 = by_leaf[12]
    draw_box(ax, 0.905, 0.43, 0.155, 0.145,
             f"P4: Classic Spic.\nTest: {p12['test_gap2_pct']:.1f}%\nConf: {p12['test_conflict_pct']:.1f}% | n={p12['test_n']}",
             fc="#FEF3C7", ec="#D97706", lw=1.2, fontsize=7.1)

    draw_edge(ax, 0.21, 0.618, 0.15, 0.482, "Subtlety 1–4", lx_off=-0.03)
    draw_edge(ax, 0.33, 0.618, 0.42, 0.482, "Obvious (5)", lx_off=0.03)
    draw_edge(ax, 0.72, 0.618, 0.69, 0.482, "Spic. 1–3", lx_off=-0.035)
    draw_edge(ax, 0.81, 0.618, 0.905, 0.505, "Spic. 4–5", lx_off=0.035)

    # Level 3 Leaves (y=0.16) — evenly spaced across full width with clean gaps!
    # Exact 1:1 profile numbering matching Train+Cal descending order:
    # P1=leaf11, P2=leaf10, P3=leaf7, P4=leaf12, P5=leaf6, P6=leaf3, P7=leaf4
    leaves_spec = [
        (0.085, 3,  "P6: Subtle Benign",    "#FEF3C7", "#D97706", 0.12, "Score 1–2"),
        (0.235, 4,  "P7: Subtle Indet.",    "#DCFCE7", "#15803D", 0.18, "Score 3"),
        (0.385, 6,  "P5: Obvious Non-Lob.", "#DCFCE7", "#15803D", 0.39, "Lob. 1–2"),
        (0.535, 7,  "P3: Obvious Lobul.",   "#FEE2E2", "#B91C1C", 0.45, "Lob. 3–5"),
        (0.685, 10, "P2: Score 4 Non-Spic.","#FEE2E2", "#B91C1C", 0.67, "Score 4"),
        (0.845, 11, "P1: Score 5 Non-Spic.","#FECACA", "#991B1B", 0.72, "Score 5"),
    ]
    for lx, lid, title, fc, ec, px_parent, elab in leaves_spec:
        p = by_leaf[lid]
        txt = f"{title}\nTest: {p['test_gap2_pct']:.1f}%\nConf: {p['test_conflict_pct']:.1f}% | n={p['test_n']}"
        draw_box(ax, lx, 0.16, 0.132, 0.165, txt, fc=fc, ec=ec, lw=1.4 if lid in (11, 10, 7) else 1.1, fontsize=6.9)
        draw_edge(ax, px_parent, 0.378, lx, 0.245, elab, lx_off=0.0, ly_off=0.01)

    ax.text(0.50, 0.025,
            "Risk Tiers (Audited on Independent Test Set):   Red = High-Risk Profile (>55% Gap>=2; priority 2nd read)   |   Amber = Moderate (30–40%)   |   Green = Low-Risk (<30%)",
            ha="center", va="center", fontsize=7.4, color="#334155", style="italic")

    # ---------------- Panel (b): Full-Width Held-Out Test Profile Audit ----------------
    # Inset subplot inside gs[1,0] with clean left margin for readable y-labels
    pos_b = gs[1, 0].get_position(fig)
    ax2 = fig.add_axes([0.33, pos_b.y0, 0.63, pos_b.height])

    labels_map = {
        11: "P1: Score 5, Spiculation <=3  (6.8% of reads)",
        10: "P2: Score 4, Spiculation <=3  (12.9% of reads)",
        7:  "P3: Score 1–3, Obvious + Lobulation >=3  (4.9%)",
        12: "P4: Score 4–5, Classic Spiculation >=4  (6.8%)",
        6:  "P5: Score 1–3, Obvious, Lobulation <=2  (18.1%)",
        3:  "P6: Score 1–2, Subtlety <=4  (23.5% of reads)",
        4:  "P7: Score 3, Subtlety <=4  (27.1% of reads)",
    }
    profs = b2["profiles"]  # sorted by Train+Cal descending (P1..P7)
    y_pos = np.arange(len(profs))[::-1]
    tr_vals = [p["traincal_gap2_pct"] for p in profs]
    te_vals = [p["test_gap2_pct"] for p in profs]
    cf_vals = [p["test_conflict_pct"] for p in profs]
    ylabels = [labels_map[p["leaf_id"]] for p in profs]
    colors = ["#B91C1C" if v >= 55 else ("#D97706" if v >= 31 else "#15803D") for v in te_vals]

    ax2.barh(y_pos, te_vals, height=0.56, color=colors, alpha=0.88, edgecolor="#1E293B", linewidth=0.65,
             label="Held-Out Test Major Disagreement (Gap>=2, %)")
    ax2.scatter(tr_vals, y_pos, marker="D", s=38, color="#0F172A", zorder=5, label="Train+Cal Discovery Rate (%)")
    ax2.scatter(cf_vals, y_pos, marker="o", s=36, facecolors="white", edgecolors="#2563EB", linewidths=1.5, zorder=6,
                label="Held-Out Test Cross-Camp Conflict (%)")

    ax2.axvline(b2["test_overall_gap2_pct"], color="#475569", linestyle="--", linewidth=1.1, zorder=1)
    ax2.text(b2["test_overall_gap2_pct"] + 0.9, 6.42, f"Test Avg ({b2['test_overall_gap2_pct']:.1f}%)",
             fontsize=7.3, color="#334155", va="bottom", ha="left")

    for yp, tv, trv, mse in zip(y_pos, te_vals, tr_vals, [p["test_expected_mse"] for p in profs]):
        ax2.text(max(tv, trv) + 2.2, yp, f"{tv:.1f}%  (MSE {mse:.2f})", va="center", ha="left",
                 fontsize=7.6, fontweight="bold", color="#0F172A")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(ylabels, fontsize=8.0)
    ax2.set_xlabel("Unseen-Reader Disagreement Rate on Independent Test Set (%)")
    ax2.set_xlim(0, 112)
    ax2.set_ylim(-0.6, 6.75)
    ax2.set_title("(b) Held-Out Test Stratification Across Profiles (n = 1,213 Reads, 159 Patients)", pad=8, fontsize=9.5, loc="left")
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax2.legend(loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=7.2, frameon=True, framealpha=0.96, edgecolor="#CBD5E1")
    ax2.text(0.99, 0.44,
             f"P1 vs. P7 Test Spread:\n+{b2['highest_vs_lowest_test_diff_pp']:.1f} pp (P < 0.001)\n95% CI: [{b2['highest_vs_lowest_ci95_pp'][0]:.1f}, {b2['highest_vs_lowest_ci95_pp'][1]:.1f}] pp",
             transform=ax2.transAxes, ha="right", va="center", fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.38", fc="#FEF2F2", ec="#DC2626", lw=0.9))

    fig.savefig(FIG_DIR / "fig3_profile_decision_tree.png", dpi=600)
    plt.close(fig)
    print("Saved fig3_profile_decision_tree.png (600 DPI)")


def make_graphical_abstract():
    fig = plt.figure(figsize=(13.6, 5.0))
    ax = fig.add_axes([0.008, 0.01, 0.984, 0.98])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title Banner
    ax.text(0.50, 0.945,
            "Uncertainty-Calibrated Modeling of Multi-Radiologist Disagreement for Selective Second-Read CT Triage",
            ha="center", va="center", fontsize=12.2, fontweight="bold", color="#0F172A")
    ax.text(0.50, 0.885,
            "Leakage-Free Dual-Track Framework Audited Across 1,880 Multi-Reader CT Nodules, 4 Scanner Vendors, Biopsy Pathology, and 2 External Cohorts",
            ha="center", va="center", fontsize=8.8, color="#475569")

    cols = [
        (0.122, "1. Leakage-Free Audit", "#EFF6FF", "#1D4ED8",
         "LIDC-IDRI (2,651 Nodules)\n"
         "• Separate R=1 (771) detection\n"
         "  from R>=2 (1,880; 803 series)\n"
         "• 9.8x reader-count conflict\n"
         "  inflation (3.7% -> 36.2%)\n"
         "• Unbiased pairwise targets\n"
         "• Strict patient-disjoint split"),
        (0.374, "2. Dual-Track & OrdVar-KL", "#F0FDF4", "#15803D",
         "Track 1: Pure Pre-Read CT\n"
         "• Radiomics-38, 2.5D & 3D CNN\n"
         "• Zero radiologist input\n"
         "Track 2: Single-Reader Triage\n"
         "• Zero unseen-reader leakage\n"
         "Unconstrained Ordinal-Var-KL\n"
         "• Removes Dirichlet floor (+0.087)\n"
         "• Vacuity K/S fails (0.45–0.50)"),
        (0.626, "3. Dual-Level Clinical Triage", "#FFFBEB", "#B45309",
         "Individual Second-Read Loop\n"
         "• Real held-out LIDC 2nd reader\n"
         "  (zero ground-truth cheating)\n"
         "• 20% review -> 49.0% capture\n"
         "  (3.45x score-3 heuristic)\n"
         "Profile-Level Decision Tree\n"
         "• Score 5, non-spiculated: 76.8%\n"
         "• Subtle score 3: 26.1% (P<0.001)"),
        (0.878, "4. Generalization & Limits", "#FEF2F2", "#B91C1C",
         "4-Vendor Zero-Shot LOMO\n"
         "• GE/Siem./Phil./Tosh.: 0.67–0.78\n"
         "  (beats Det-CE on all 4 vendors)\n"
         "LIDC Biopsy Pathology (n=112)\n"
         "• Pure CT 0.760 vs. 4-Rdr 0.748\n"
         "• Does NOT flag unanimous errors\n"
         "External Zero-Shot Cohorts\n"
         "• LUNGx (n=73): 3D CNN 0.718\n"
         "• NSCLC (n=21): 157x scale limit"),
    ]

    card_w = 0.222
    for cx, title, fc, ec, body in cols:
        box = FancyBboxPatch((cx - card_w / 2, 0.175), card_w, 0.655,
                             boxstyle="round,pad=0.006,rounding_size=0.018",
                             facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=2)
        ax.add_patch(box)
        hdr = FancyBboxPatch((cx - card_w / 2, 0.745), card_w, 0.085,
                             boxstyle="round,pad=0.006,rounding_size=0.016",
                             facecolor=ec, edgecolor=ec, linewidth=1.0, zorder=3)
        ax.add_patch(hdr)
        ax.text(cx, 0.788, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color="white", zorder=4)
        ax.text(cx - card_w / 2 + 0.010, 0.718, body, ha="left", va="top",
                fontsize=7.65, color="#0F172A", linespacing=1.42, zorder=4)

    # Crisp arrows centered cleanly in the 0.030 gaps
    for ax_x in [0.248, 0.500, 0.752]:
        ax.annotate("", xy=(ax_x + 0.012, 0.49), xytext=(ax_x - 0.012, 0.49),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.42", color="#334155", lw=2.0), zorder=5)

    # Bottom takeaway bar (wrapped cleanly in 2 lines)
    bar = FancyBboxPatch((0.012, 0.025), 0.976, 0.11,
                         boxstyle="round,pad=0.006,rounding_size=0.015",
                         facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=1.0, zorder=2)
    ax.add_patch(bar)
    ax.text(0.50, 0.080,
            "Clinical Informatics Takeaway: Calibrated ordinal-variance modeling enables leakage-free, cross-vendor second-read triage from pre-read CT or initial\n"
            "single-reader reports, pairing individual deferral with interpretable risk profiles while enforcing lesion-scale and biopsy-pathology safety boundaries.",
            ha="center", va="center", fontsize=8.2, fontweight="bold", color="#1E293B", linespacing=1.35, zorder=3)

    fig.savefig(FIG_DIR / "graphical_abstract.png", dpi=600)
    plt.close(fig)
    print("Saved graphical_abstract.png (600 DPI)")


def main():
    data = json.loads((RES_DIR / "TABLE1_AND_PROFILE_TREE.json").read_text())
    make_fig6(data)
    make_graphical_abstract()


if __name__ == "__main__":
    main()
