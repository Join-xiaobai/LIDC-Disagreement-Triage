"""Generate 600 DPI RGB Supplementary Figure S1 (Calibration Reliability & Selective Risk-Coverage).

Reads verified curves from:
  exp5_curves_data.npz
Outputs:
  figS1_calibration_risk_coverage.png (600 DPI RGB PNG)
  figS1_preview.png (lightweight preview for visual verification)
"""
from __future__ import annotations

import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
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

METHODS = [
    ("Hard-CE", "Hard-CE", "#566573", "--", "x", 1.5, 3),
    ("EDL",     "EDL",     "#7D3C98", "-",  "v", 1.6, 4),
    ("F-EDL",   "F-EDL",   "#D68910", "-",  "D", 1.6, 4),
    ("R-EDL",   "R-EDL",   "#1E8449", "-",  "^", 1.6, 4),
    ("Soft-KL", "Soft-KL", "#2471A3", "-",  "s", 1.8, 5),
    ("DispKL",  "DispKL (Ours)", "#C0392B", "-", "o", 2.3, 6),
]


def compute_reliability_bins(probs: np.ndarray, q_true: np.ndarray, n_bins: int = 10):
    conf = probs.max(axis=-1)
    pred_cls = probs.argmax(axis=-1)
    soft_acc = q_true[np.arange(len(q_true)), pred_cls]
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    xs, ys, counts = [], [], []
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mean_c = float(np.mean(conf[mask]))
            mean_a = float(np.mean(soft_acc[mask]))
            ece += (cnt / len(conf)) * abs(mean_a - mean_c)
            xs.append(mean_c)
            ys.append(mean_a)
            counts.append(cnt)
    return np.array(xs), np.array(ys), np.array(counts), float(ece)


def compute_rc_curve(risks: np.ndarray, unc: np.ndarray):
    order = np.argsort(unc)
    sorted_r = np.asarray(risks, dtype=np.float64)[order]
    n = len(sorted_r)
    covs = np.arange(1, n + 1, dtype=np.float64) / n
    cum_risk = np.cumsum(sorted_r) / np.arange(1, n + 1, dtype=np.float64)
    aurc = float(np.trapezoid(cum_risk, covs) if hasattr(np, "trapezoid") else np.trapz(cum_risk, covs))
    return covs, cum_risk, aurc


def plot_reliability(ax, data, prefix: str, title: str, min_bin_count: int = 5, ylim=(0.15, 1.02), xlim=(0.15, 1.02)):
    q_true = data[f"{prefix}_q_true"]
    ax.plot([0, 1], [0, 1], color="#1C2833", linestyle=":", linewidth=1.2, label="Perfect calibration", zorder=2)
    for key, label, color, ls, marker, lw, zo in METHODS:
        probs = data[f"{prefix}_{key}_probs"]
        xs, ys, counts, ece = compute_reliability_bins(probs, q_true, n_bins=10)
        keep = counts >= min_bin_count
        if np.sum(keep) < 2:
            keep = np.ones_like(counts, dtype=bool)
        ax.plot(
            xs[keep], ys[keep],
            color=color, linestyle=ls, marker=marker,
            markersize=4.8 if key == "DispKL" else 3.8,
            linewidth=lw, alpha=0.95 if key == "DispKL" else 0.85,
            label=f"{label} (ECE={ece:.3f})",
            zorder=zo,
        )
    ax.set_title(title, pad=6)
    ax.set_xlabel("Mean Top-1 Predicted Confidence")
    ax.set_ylabel("Mean Empirical Soft Agreement")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D5D8DC")


def plot_risk_coverage(ax, data, prefix: str, title: str, ylabel: str, is_lidc: bool = False):
    q_true = data[f"{prefix}_q_true"]
    if is_lidc:
        base_risk = data["lidc_y_dis"].astype(np.float64)
        # Oracle sorts by true disagreement
        cov_o, risk_o, aurc_o = compute_rc_curve(base_risk, base_risk)
    else:
        # Reference oracle using DispKL predictions' soft error
        p_ref = data[f"{prefix}_DispKL_probs"]
        r_ref = 1.0 - q_true[np.arange(len(q_true)), p_ref.argmax(axis=-1)]
        cov_o, risk_o, aurc_o = compute_rc_curve(r_ref, r_ref)

    mask_o = cov_o >= 0.10
    ax.plot(
        cov_o[mask_o] * 100.0, risk_o[mask_o],
        color="#1C2833", linestyle=":", linewidth=1.2,
        label=f"Oracle lower bound ({aurc_o:.3f})", zorder=2,
    )

    for key, label, color, ls, marker, lw, zo in METHODS:
        probs = data[f"{prefix}_{key}_probs"]
        unc = data[f"{prefix}_{key}_unc"]
        if is_lidc:
            risk = base_risk
        else:
            pred_cls = probs.argmax(axis=-1)
            risk = 1.0 - q_true[np.arange(len(q_true)), pred_cls]
        cov, cr, aurc = compute_rc_curve(risk, unc)
        mask = cov >= 0.10
        ax.plot(
            cov[mask] * 100.0, cr[mask],
            color=color, linestyle=ls, linewidth=lw,
            alpha=0.96 if key == "DispKL" else 0.85,
            label=f"{label} (AURC={aurc:.4f})",
            zorder=zo,
        )

    ax.axvline(80.0, color="#7F8C8D", linestyle="-.", linewidth=0.9, alpha=0.65, zorder=1)
    ymin, ymax = ax.get_ylim()
    ax.text(80.8, ymin + 0.04 * (ymax - ymin), "80% Cov.", fontsize=7.0, color="#566573", va="bottom")

    ax.set_title(title, pad=6)
    ax.set_xlabel("Automated Coverage (%) — Low to High Uncertainty")
    ax.set_ylabel(ylabel)
    ax.set_xlim(10, 100)
    if is_lidc:
        ax.set_ylim(-0.02, 0.54)
        ax.legend(loc="upper left", ncol=2, columnspacing=0.9, handlelength=1.6, fontsize=6.7, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D5D8DC")
    else:
        ax.set_ylim(-0.005, 0.132)
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D5D8DC")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--preview", default="")
    args = parser.parse_args()

    data = np.load(args.npz, allow_pickle=True)
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.6))
    fig.subplots_adjust(wspace=0.28, hspace=0.36)

    plot_reliability(
        axes[0, 0], data, "cifar",
        "(a) CIFAR-10H Reliability (DINOv3, n = 2,003)",
        min_bin_count=8, xlim=(0.25, 1.02), ylim=(0.25, 1.02),
    )
    plot_risk_coverage(
        axes[0, 1], data, "cifar",
        "(b) CIFAR-10H Selective Risk–Coverage (Soft Error)",
        ylabel="Cumulative Soft Error Risk ↓",
        is_lidc=False,
    )
    plot_reliability(
        axes[1, 0], data, "lidc",
        "(c) LIDC-IDRI Reliability (MGA-Net, n = 374)",
        min_bin_count=4, xlim=(0.25, 1.02), ylim=(0.25, 1.02),
    )
    plot_risk_coverage(
        axes[1, 1], data, "lidc",
        "(d) LIDC-IDRI Selective Risk–Coverage (Disagreement)",
        ylabel="Cumulative High-Disagreement Rate ↓",
        is_lidc=True,
    )

    tmp_rgba = args.out + ".rgba.png"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(tmp_rgba, dpi=600)
    plt.close(fig)

    # Convert RGBA -> 8-bit RGB losslessly while preserving exact 600 DPI metadata
    with Image.open(tmp_rgba) as im:
        rgb = im.convert("RGB")
        rgb.save(args.out, format="PNG", dpi=(600, 600), optimize=True)
        w, h = rgb.size
        if args.preview:
            scale = 1600.0 / max(w, h)
            prev = rgb.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
            prev.save(args.preview, format="PNG")
    os.remove(tmp_rgba)
    print(f"Saved 600 DPI RGB: {args.out} ({w}x{h}, {os.path.getsize(args.out)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
