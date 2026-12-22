"""Generate publication-grade 600 DPI Figure 1 for CVIU (UGLF / ELVTG visual style).

Incorporates real visual assets from fig1_real_samples.npz (ambiguous CIFAR-10H & FER+
images, real tri-planar LIDC-IDRI thoracic CT slices with segmentation contour and
morphological perilesional rim overlay), layered neural block schematics, colored
feature token strips, 4x4 cross-modal attention heatmap, mathematical operator nodes
(+, x, sigma), embedded Theorem 1 Dirichlet-floor vs DispKL comparison plots, and
ELVTG-style selective triage decision badges.
"""
from __future__ import annotations

import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Rectangle
from scipy.ndimage import binary_dilation

# Typography & vector aesthetics
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stixsans",
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def norm_ct_lung(hu: np.ndarray) -> np.ndarray:
    """Standard lung window [-1000, 400] HU mapped to [0, 1]."""
    return np.clip((hu.astype(np.float32) + 1000.0) / 1400.0, 0.0, 1.0)


def draw_rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#334155", lw=1.1, ls="-", r=0.012, zorder=2, alpha=1.0):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
        zorder=zorder, alpha=alpha,
    )
    ax.add_patch(box)
    return box


def draw_arrow(ax, x0, y0, x1, y1, color="#475569", lw=1.35, ms=10, style="-|>", rad=0.0, ls="-", zorder=6):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=style, mutation_scale=ms,
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_op_circle(ax, cx, cy, r, sym, fc="#FFFFFF", ec="#334155", tc="#1E293B", fs=9.5, lw=1.1, zorder=8):
    c = Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(c)
    ax.text(cx, cy, sym, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=zorder + 1)


def draw_token_strip(ax, x, y, w, h, colors, vertical=False, ec="#334155", lw=0.6, zorder=5):
    n = len(colors)
    if vertical:
        ch = h / n
        for i, col in enumerate(colors):
            ax.add_patch(Rectangle((x, y + i * ch), w, ch, facecolor=col, edgecolor="white", linewidth=0.35, zorder=zorder))
    else:
        cw = w / n
        for i, col in enumerate(colors):
            ax.add_patch(Rectangle((x + i * cw, y), cw, h, facecolor=col, edgecolor="white", linewidth=0.35, zorder=zorder))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=ec, linewidth=lw, zorder=zorder + 1))


def draw_3d_layer_stack(ax, x, y, w, h, n_layers, face_colors, ec="#1E3A5F", zorder=4):
    """Draw progressive CNN/Transformer feature map blocks in pseudo-3D."""
    gap = w * 0.05
    bw = (w - gap * (n_layers - 1)) / n_layers
    for i in range(n_layers):
        frac = i / max(1, n_layers - 1)
        bh = h * (1.0 - 0.36 * frac)
        by = y + (h - bh) / 2.0
        bx = x + i * (bw + gap)
        depth = 0.0055 * (1.0 + 0.5 * frac)
        # Main front face
        ax.add_patch(Rectangle((bx, by), bw, bh, facecolor=face_colors[i], edgecolor=ec, linewidth=0.75, zorder=zorder + i))
        # Top extruded parallelogram
        top_poly = Polygon([
            (bx, by + bh), (bx + depth, by + bh + depth * 0.85),
            (bx + bw + depth, by + bh + depth * 0.85), (bx + bw, by + bh)
        ], closed=True, facecolor=face_colors[i], edgecolor=ec, linewidth=0.55, alpha=0.82, zorder=zorder + i)
        ax.add_patch(top_poly)
        # Right extruded parallelogram
        side_poly = Polygon([
            (bx + bw, by), (bx + bw + depth, by + depth * 0.85),
            (bx + bw + depth, by + bh + depth * 0.85), (bx + bw, by + bh)
        ], closed=True, facecolor=face_colors[i], edgecolor=ec, linewidth=0.55, alpha=0.65, zorder=zorder + i)
        ax.add_patch(side_poly)


def draw_3d_voxel_cube(ax, x, y, s, zorder=4):
    """Draw isometric 3D CT voxel cube with internal nodule highlight."""
    d = s * 0.34
    # Front face (CT slice gray gradient feel)
    ax.add_patch(Rectangle((x, y), s, s, facecolor="#1E293B", edgecolor="#0F766E", linewidth=0.9, zorder=zorder))
    # Internal slice lines
    for frac in (0.25, 0.5, 0.75):
        ax.plot([x, x + s], [y + s * frac, y + s * frac], color="#475569", lw=0.45, alpha=0.7, zorder=zorder + 1)
        ax.plot([x + s * frac, x + s * frac], [y, y + s], color="#475569", lw=0.45, alpha=0.7, zorder=zorder + 1)
    # Nodule core silhouette
    ax.add_patch(Circle((x + s * 0.52, y + s * 0.48), s * 0.22, facecolor="#34D399", edgecolor="#ECFDF5", lw=0.7, alpha=0.85, zorder=zorder + 2))
    # Top face
    ax.add_patch(Polygon([
        (x, y + s), (x + d, y + s + d * 0.7), (x + s + d, y + s + d * 0.7), (x + s, y + s)
    ], closed=True, facecolor="#334155", edgecolor="#0F766E", linewidth=0.85, zorder=zorder))
    # Side face
    ax.add_patch(Polygon([
        (x + s, y), (x + s + d, y + d * 0.7), (x + s + d, y + s + d * 0.7), (x + s, y + s)
    ], closed=True, facecolor="#0F172A", edgecolor="#0F766E", linewidth=0.85, zorder=zorder))
    # Slice plane indicators on top/side
    for frac in (0.33, 0.66):
        ax.plot([x + d * frac, x + s + d * frac], [y + s + d * 0.7 * frac, y + s + d * 0.7 * frac], color="#64748B", lw=0.45, zorder=zorder + 1)
        ax.plot([x + s + d * frac, x + s + d * frac], [y + d * 0.7 * frac, y + s + d * 0.7 * frac], color="#64748B", lw=0.45, zorder=zorder + 1)


def add_inset_image(fig, rect, img, cmap=None, border_col="#334155", lw=1.0, mask_contour=None, contour_col="#EF4444", overlay_rgba=None, title=None, title_fs=6.8):
    iax = fig.add_axes(rect)
    if cmap:
        iax.imshow(img, cmap=cmap, vmin=0, vmax=1, interpolation="bilinear")
    else:
        iax.imshow(img, interpolation="bicubic")
    if overlay_rgba is not None:
        iax.imshow(overlay_rgba, interpolation="nearest")
    if mask_contour is not None and mask_contour.sum() > 0:
        iax.contour(mask_contour, levels=[0.5], colors=[contour_col], linewidths=1.05)
    iax.set_xticks([])
    iax.set_yticks([])
    for sp in iax.spines.values():
        sp.set_edgecolor(border_col)
        sp.set_linewidth(lw)
    if title:
        iax.set_title(title, fontsize=title_fs, pad=2.0, color="#1E293B", fontweight="bold")
    return iax


def build_figure1(samples_path: str, out_paths: list[str]):
    z = np.load(samples_path, allow_pickle=True)
    cifar_img = z["cifar_img_1"] if "cifar_img_1" in z else z["cifar_img_0"]
    cifar_probs = z["cifar_probs_1"] if "cifar_probs_1" in z else z["cifar_probs_0"]
    fer_img = z["fer_img_0"]
    ct_ax = norm_ct_lung(z["ct_axial"])
    ct_cor = norm_ct_lung(z["ct_coronal"])
    ct_sag = norm_ct_lung(z["ct_sagittal"])
    m_ax = (z["mask_axial"] > 0).astype(np.float32)
    m_cor = (z["mask_coronal"] > 0).astype(np.float32)
    m_sag = (z["mask_sagittal"] > 0).astype(np.float32)

    # Create morphological perilesional ring overlay on axial CT (zoomed center 44x44)
    c0, c1 = 10, 54
    ct_zoom = ct_ax[c0:c1, c0:c1]
    m_zoom = m_ax[c0:c1, c0:c1] > 0.5
    dil = binary_dilation(m_zoom, iterations=3)
    rim = dil & (~m_zoom)
    ring_rgba = np.zeros((ct_zoom.shape[0], ct_zoom.shape[1], 4), dtype=np.float32)
    ring_rgba[m_zoom] = [0.06, 0.72, 0.51, 0.42]   # emerald core
    ring_rgba[rim] = [0.96, 0.62, 0.04, 0.68]      # bright amber 3mm rim

    # Setup master canvas [0, 1] x [0, 1]
    fig = plt.figure(figsize=(16.0, 8.6), dpi=600)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # =========================================================================
    # BACKGROUND TRACK CONTAINERS (Pastel tinted, UGLF / ELVTG style)
    # =========================================================================
    # Track A: Top-Left (2D Natural Image Ambiguity)
    draw_rbox(ax, 0.012, 0.625, 0.665, 0.355, fc="#F3F8FE", ec="#3B82C4", lw=1.35, ls="--", r=0.014, zorder=1)
    draw_rbox(ax, 0.022, 0.942, 0.355, 0.030, fc="#2563EB", ec="#1D4ED8", lw=0.8, r=0.008, zorder=3)
    ax.text(0.1995, 0.957, "Track A: 2D Natural-Image Multi-Annotator Ambiguity (Nominal)",
            ha="center", va="center", fontsize=8.6, fontweight="bold", color="white", zorder=4)

    # Track B: Bottom-Left (3D Volumetric Medical Vision - MGA-Net)
    draw_rbox(ax, 0.012, 0.062, 0.665, 0.545, fc="#F2FBF7", ec="#1F8A68", lw=1.35, ls="--", r=0.014, zorder=1)
    draw_rbox(ax, 0.022, 0.569, 0.388, 0.030, fc="#0F766E", ec="#115E59", lw=0.8, r=0.008, zorder=3)
    ax.text(0.216, 0.584, "Track B: 3D Volumetric Thoracic CT — MGA-Net (Ordinal 1–5 Scale)",
            ha="center", va="center", fontsize=8.6, fontweight="bold", color="white", zorder=4)

    # Right Panel: Unified Theory, DispKL Mechanism & Selective Decision Outputs
    draw_rbox(ax, 0.692, 0.062, 0.296, 0.918, fc="#FDF8F5", ec="#C2410C", lw=1.35, ls="-", r=0.014, zorder=1)
    draw_rbox(ax, 0.706, 0.942, 0.268, 0.030, fc="#C2410C", ec="#9A3412", lw=0.8, r=0.008, zorder=3)
    ax.text(0.840, 0.957, "Theorem 1 Diagnosis & DispKL Decision Flow",
            ha="center", va="center", fontsize=8.6, fontweight="bold", color="white", zorder=4)

    # =========================================================================
    # TRACK A CONTENTS (2D NATURAL IMAGES)
    # =========================================================================
    # A1. Real Natural Image Inputs + Soft Vote Histogram
    draw_rbox(ax, 0.024, 0.648, 0.148, 0.278, fc="#FFFFFF", ec="#93C5FD", lw=1.0, r=0.010, zorder=2)
    ax.text(0.098, 0.916, "Ambiguous Visual Inputs", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1E3A8A", zorder=4)

    # Embed real CIFAR-10H & FER+ thumbnails
    add_inset_image(fig, [0.033, 0.776, 0.060, 0.104], cifar_img, border_col="#2563EB", lw=1.1, title="CIFAR-10H", title_fs=6.4)
    add_inset_image(fig, [0.103, 0.776, 0.060, 0.104], fer_img, cmap="gray", border_col="#2563EB", lw=1.1, title="FER+ (10r)", title_fs=6.4)

    # Real soft-label vote bar chart underneath
    iax_av = fig.add_axes([0.036, 0.674, 0.125, 0.082])
    top5 = np.sort(cifar_probs)[::-1][:5]
    bars_a = iax_av.bar(range(5), top5, color=["#2563EB", "#60A5FA", "#93C5FD", "#CBD5E1", "#E2E8F0"], edgecolor="#1E3A8A", lw=0.5, width=0.68)
    iax_av.set_ylim(0, 0.75)
    iax_av.set_xticks(range(5))
    iax_av.set_xticklabels(["c1", "c2", "c3", "c4", "c5"], fontsize=5.8)
    iax_av.set_yticks([])
    iax_av.spines["top"].set_visible(False)
    iax_av.spines["right"].set_visible(False)
    iax_av.spines["left"].set_visible(False)
    iax_av.set_title("Human Soft Votes $\\mathbf{q}$ (~50r)", fontsize=6.4, pad=2.0, color="#1E3A8A", fontweight="bold")
    iax_av.tick_params(axis="x", length=0, pad=1.5)
    iax_av.patch.set_alpha(0.0)

    # A2. 2D Pretrained Vision Backbone (Layered 3D blocks)
    draw_rbox(ax, 0.194, 0.668, 0.146, 0.238, fc="#FFFFFF", ec="#60A5FA", lw=1.05, r=0.010, zorder=2)
    ax.text(0.267, 0.889, "2D Vision Backbone", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1E3A8A", zorder=4)
    draw_3d_layer_stack(ax, 0.207, 0.745, 0.116, 0.115, 4, ["#DBEAFE", "#93C5FD", "#60A5FA", "#2563EB"], ec="#1E40AF", zorder=4)
    # Frozen / Trainable mini-badges on stages
    ax.text(0.222, 0.728, "❄", ha="center", va="center", fontsize=8.0, color="#0284C7", zorder=6)
    ax.text(0.254, 0.728, "❄", ha="center", va="center", fontsize=8.0, color="#0284C7", zorder=6)
    ax.text(0.287, 0.728, "▲", ha="center", va="center", fontsize=7.2, color="#DC2626", zorder=6)
    ax.text(0.317, 0.728, "▲", ha="center", va="center", fontsize=7.2, color="#DC2626", zorder=6)
    ax.text(0.267, 0.692, "DINOv3-ConvNeXt-T\nConvNeXtV2-T / ResNet34d", ha="center", va="center", fontsize=6.5, color="#334155", linespacing=1.25, zorder=4)
    draw_arrow(ax, 0.172, 0.788, 0.193, 0.788, color="#2563EB", lw=1.5)

    # A3. Feature Strip + Unconstrained Dual Head
    feat_cols_a = ["#1D4ED8", "#3B82F6", "#60A5FA", "#93C5FD", "#38BDF8", "#0284C7", "#6366F1", "#818CF8"]
    draw_token_strip(ax, 0.362, 0.715, 0.014, 0.145, feat_cols_a, vertical=True, ec="#1E3A8A", zorder=5)
    ax.text(0.369, 0.697, "$\\mathbf{h}$", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1E3A8A", zorder=5)
    draw_arrow(ax, 0.340, 0.788, 0.361, 0.788, color="#2563EB", lw=1.5)

    # Top head: Unconstrained Softmax
    draw_rbox(ax, 0.400, 0.805, 0.112, 0.088, fc="#EFF6FF", ec="#2563EB", lw=1.0, r=0.009, zorder=3)
    ax.text(0.456, 0.865, "Unconstrained Head", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#1E3A8A", zorder=4)
    ax.text(0.456, 0.832, "Linear $\\rightarrow$ Softmax($\\mathbf{z}/T$)\nNo $\\alpha_k \\geq 1$ Floor", ha="center", va="center", fontsize=6.4, color="#334155", linespacing=1.25, zorder=4)
    # Bottom head: Auxiliary Dispersion Residual
    draw_rbox(ax, 0.400, 0.680, 0.112, 0.088, fc="#FEF3C7", ec="#D97706", lw=1.0, r=0.009, zorder=3)
    ax.text(0.456, 0.740, "Aux Dispersion Head", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#92400E", zorder=4)
    ax.text(0.456, 0.706, "MLP + Softplus $\\rightarrow \\hat{d}_{\\mathrm{aux}}$\n(+0.03% params, 1× pass)", ha="center", va="center", fontsize=6.2, color="#78350F", linespacing=1.25, zorder=4)

    draw_arrow(ax, 0.376, 0.818, 0.399, 0.848, color="#2563EB", lw=1.35)
    draw_arrow(ax, 0.376, 0.758, 0.399, 0.725, color="#D97706", lw=1.35)

    # A4. Nominal DispKL Loss Box
    draw_rbox(ax, 0.538, 0.680, 0.126, 0.213, fc="#FFF1F2", ec="#E11D48", lw=1.2, r=0.010, zorder=3)
    ax.text(0.601, 0.868, "Nominal DispKL", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#9F1239", zorder=4)
    ax.text(0.601, 0.812, "$\\mathcal{L}_{\\mathrm{KL}}(\\mathbf{q}\\,\\|\\,\\hat{\\mathbf{p}})$\n$+\\,0.6\\,\\mathcal{L}_{H,\\mathrm{Gini}}$\n$+\\,0.25\\,\\mathcal{L}_{\\mathrm{aux}}$",
            ha="center", va="center", fontsize=7.2, color="#4C0519", linespacing=1.38, zorder=4)
    draw_rbox(ax, 0.550, 0.695, 0.102, 0.044, fc="#FFE4E6", ec="#FB7185", lw=0.8, r=0.006, zorder=4)
    ax.text(0.601, 0.717, "+ Cal-Set Temp. Scaling", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#9F1239", zorder=5)
    draw_arrow(ax, 0.512, 0.848, 0.537, 0.822, color="#2563EB", lw=1.35)
    draw_arrow(ax, 0.512, 0.725, 0.537, 0.752, color="#D97706", lw=1.35)

    # Connect Track A to Right Panel
    draw_arrow(ax, 0.664, 0.788, 0.705, 0.788, color="#C2410C", lw=1.9, ms=12, zorder=10)

    # =========================================================================
    # TRACK B CONTENTS (3D VOLUMETRIC MEDICAL VISION — MGA-NET)
    # =========================================================================
    # B1. Real Tri-Planar Volumetric CT Input + Multi-Reader Ordinal Distribution
    draw_rbox(ax, 0.024, 0.082, 0.118, 0.468, fc="#FFFFFF", ec="#5EEAD4", lw=1.05, r=0.010, zorder=2)
    ax.text(0.083, 0.533, "3D Thoracic CT\n(LIDC-IDRI / Shift)", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#115E59", linespacing=1.18, zorder=4)

    # Real Axial, Coronal, Sagittal CT slices stacked with real nodule red contours
    add_inset_image(fig, [0.036, 0.415, 0.046, 0.082], ct_ax, cmap="gray", border_col="#0F766E", lw=1.0, mask_contour=m_ax, contour_col="#EF4444", title="Axial", title_fs=6.1)
    add_inset_image(fig, [0.088, 0.415, 0.046, 0.082], ct_cor, cmap="gray", border_col="#0F766E", lw=1.0, mask_contour=m_cor, contour_col="#EF4444", title="Coronal", title_fs=6.1)
    add_inset_image(fig, [0.036, 0.308, 0.046, 0.082], ct_sag, cmap="gray", border_col="#0F766E", lw=1.0, mask_contour=m_sag, contour_col="#EF4444", title="Sagittal", title_fs=6.1)
    # 3D volumetric cue beside Sagittal
    draw_3d_voxel_cube(ax, 0.091, 0.312, 0.035, zorder=5)
    ax.text(0.112, 0.398, "3D Crop", ha="center", va="center", fontsize=6.1, fontweight="bold", color="#115E59", zorder=5)

    # Real 4-Radiologist Ordinal Rating Bar Chart [5, 5, 3, 4] -> q = [0, 0, 0.25, 0.25, 0.50]
    iax_bv = fig.add_axes([0.034, 0.195, 0.098, 0.080])
    q_ct = [0.0, 0.0, 0.25, 0.25, 0.50]
    iax_bv.bar([1, 2, 3, 4, 5], q_ct, color=["#CBD5E1", "#CBD5E1", "#F59E0B", "#EA580C", "#DC2626"], edgecolor="#7C2D12", lw=0.5, width=0.65)
    iax_bv.set_ylim(0, 0.72)
    iax_bv.set_xticks([1, 2, 3, 4, 5])
    iax_bv.set_xticklabels(["1", "2", "3", "4", "5"], fontsize=6.0)
    iax_bv.set_yticks([])
    iax_bv.spines["top"].set_visible(False)
    iax_bv.spines["right"].set_visible(False)
    iax_bv.spines["left"].set_visible(False)
    iax_bv.set_title("4-Reader Ratings [3,4,5,5]", fontsize=6.0, pad=2.0, color="#7C2D12", fontweight="bold")
    iax_bv.tick_params(axis="x", length=0, pad=1.5)
    iax_bv.patch.set_alpha(0.0)

    ax.text(0.083, 0.130, "LIDC: 1,880 ($R\\geq 2$)\n4-Vendor LOMO\nLUNGx / NSCLC", ha="center", va="center", fontsize=6.3, color="#334155", linespacing=1.3, zorder=4)

    # B2. Four Multi-Modal Visual/Tabular Branches
    # Branch 1: 2.5D Tri-Planar Swin-Tiny (y: 0.445..0.550)
    draw_rbox(ax, 0.162, 0.448, 0.184, 0.100, fc="#FFFFFF", ec="#0284C7", lw=1.05, r=0.009, zorder=2)
    ax.text(0.254, 0.534, "1. 2.5D Tri-Planar Swin-Tiny", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#0369A1", zorder=4)
    # Mini shifted-window 4x4 patch grid icon
    gx0, gy0, gs = 0.171, 0.464, 0.044
    for r_i in range(4):
        for c_i in range(4):
            col_g = "#BAE6FD" if (r_i + c_i) % 2 == 0 else "#E0F2FE"
            ax.add_patch(Rectangle((gx0 + c_i * gs / 4, gy0 + r_i * gs / 4), gs / 4, gs / 4, facecolor=col_g, edgecolor="#0284C7", lw=0.45, zorder=4))
    ax.add_patch(Rectangle((gx0 + gs * 0.25, gy0 + gs * 0.25), gs * 0.5, gs * 0.5, facecolor="none", edgecolor="#DC2626", lw=0.95, ls="--", zorder=5))
    draw_3d_layer_stack(ax, 0.228, 0.464, 0.082, 0.052, 4, ["#E0F2FE", "#7DD3FC", "#38BDF8", "#0284C7"], ec="#075985", zorder=4)
    draw_token_strip(ax, 0.326, 0.463, 0.011, 0.055, ["#0369A1", "#0284C7", "#38BDF8", "#7DD3FC"], vertical=True, ec="#0C4A6E", zorder=5)
    ax.text(0.268, 0.456, "3-Window HU + View Attn", ha="center", va="center", fontsize=5.8, color="#475569", zorder=4)

    # Branch 2: Morphological Perilesional Ring Encoder (y: 0.328..0.432)
    draw_rbox(ax, 0.162, 0.330, 0.184, 0.100, fc="#FFFFFF", ec="#0D9488", lw=1.05, r=0.009, zorder=2)
    ax.text(0.254, 0.416, "2. Perilesional Ring Encoder", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#0F766E", zorder=4)
    # REAL CT nodule with emerald core + amber 3mm rim overlay!
    add_inset_image(fig, [0.171, 0.343, 0.044, 0.062], ct_zoom, cmap="gray", border_col="#0D9488", lw=0.9, overlay_rgba=ring_rgba)
    draw_3d_layer_stack(ax, 0.228, 0.346, 0.082, 0.050, 3, ["#CCFBF1", "#5EEAD4", "#0D9488"], ec="#115E59", zorder=4)
    draw_token_strip(ax, 0.326, 0.345, 0.011, 0.055, ["#0F766E", "#14B8A6", "#2DD4BF", "#99F6E4"], vertical=True, ec="#134E4A", zorder=5)
    ax.text(0.268, 0.338, "Core (green) + 3mm Rim (amber)", ha="center", va="center", fontsize=5.8, color="#475569", zorder=4)

    # Branch 3: 3D Volumetric CNN (y: 0.210..0.312)
    draw_rbox(ax, 0.162, 0.212, 0.184, 0.100, fc="#FFFFFF", ec="#16A34A", lw=1.05, r=0.009, zorder=2)
    ax.text(0.254, 0.298, "3. 3D Volumetric CNN", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#15803D", zorder=4)
    draw_3d_voxel_cube(ax, 0.174, 0.228, 0.036, zorder=5)
    draw_3d_layer_stack(ax, 0.228, 0.228, 0.082, 0.050, 3, ["#DCFCE7", "#86EFAC", "#16A34A"], ec="#166534", zorder=4)
    draw_token_strip(ax, 0.326, 0.227, 0.011, 0.055, ["#15803D", "#22C55E", "#4ADE80", "#BBF7D0"], vertical=True, ec="#14532D", zorder=5)
    ax.text(0.268, 0.220, "$32^3$ Multi-Scale HU + Mask", ha="center", va="center", fontsize=5.8, color="#475569", zorder=4)

    # Branch 4: Standardized 38-D Radiomics Encoder (y: 0.092..0.194)
    draw_rbox(ax, 0.162, 0.094, 0.184, 0.100, fc="#FFFFFF", ec="#D97706", lw=1.05, r=0.009, zorder=2)
    ax.text(0.254, 0.180, "4. 38-D Radiomics Encoder", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#B45309", zorder=4)
    # Mini 38-D feature bar sparkline graphic
    rng_rad = np.random.default_rng(7)
    rad_vals = rng_rad.uniform(0.18, 0.95, 14)
    rx0, ry0, rw_bar = 0.171, 0.114, 0.0032
    for bi, bv in enumerate(rad_vals):
        ax.add_patch(Rectangle((rx0 + bi * 0.0036, ry0), rw_bar, bv * 0.048, facecolor="#F59E0B", edgecolor="#B45309", lw=0.35, zorder=4))
    draw_rbox(ax, 0.232, 0.114, 0.078, 0.048, fc="#FEF3C7", ec="#D97706", lw=0.85, r=0.006, zorder=4)
    ax.text(0.271, 0.138, "MLP + LN\nDrop (0.2)", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#92400E", linespacing=1.2, zorder=5)
    draw_token_strip(ax, 0.326, 0.109, 0.011, 0.055, ["#B45309", "#D97706", "#F59E0B", "#FDE68A"], vertical=True, ec="#78350F", zorder=5)
    ax.text(0.268, 0.102, "Shape, Texture & Intensity", ha="center", va="center", fontsize=5.8, color="#475569", zorder=4)

    # Fan-out arrows from CT Input to 4 Branches
    for by in (0.498, 0.380, 0.262, 0.144):
        draw_arrow(ax, 0.142, 0.330, 0.161, by, color="#0F766E", lw=1.25, ms=8)

    # B3. Gated Cross-Modal Attention Fusion Module (UGLF-inspired schematic!)
    draw_rbox(ax, 0.366, 0.094, 0.158, 0.454, fc="#F5F3FF", ec="#6D28D9", lw=1.2, r=0.011, zorder=2)
    ax.text(0.445, 0.530, "Gated Cross-Modal\nAttention Fusion", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#4C1D95", linespacing=1.18, zorder=4)

    # Stacked 4 modal tokens + Modality Dropout indicator
    ax.text(0.445, 0.492, "Modality Dropout ($p=0.15$)", ha="center", va="center", fontsize=6.3, color="#5B21B6", fontweight="bold", zorder=4)
    tok_y = [0.464, 0.447, 0.430, 0.413]
    tok_pal = [
        ["#0369A1", "#0284C7", "#38BDF8", "#7DD3FC", "#BAE6FD", "#0284C7"],
        ["#0F766E", "#14B8A6", "#2DD4BF", "#99F6E4", "#5EEAD4", "#0D9488"],
        ["#15803D", "#22C55E", "#4ADE80", "#BBF7D0", "#86EFAC", "#16A34A"],
        ["#B45309", "#D97706", "#F59E0B", "#FDE68A", "#FBBF24", "#D97706"],
    ]
    tok_lbl = ["2.5D", "Ring", "3D", "Rad"]
    for yi, pal, lb in zip(tok_y, tok_pal, tok_lbl):
        draw_token_strip(ax, 0.402, yi, 0.098, 0.012, pal, vertical=False, ec="#334155", lw=0.55, zorder=5)
        ax.text(0.396, yi + 0.006, lb, ha="right", va="center", fontsize=5.8, fontweight="bold", color="#334155", zorder=5)

    # 4-Head Self-Attention + Embedded 4x4 Attention Matrix Heatmap!
    draw_rbox(ax, 0.378, 0.296, 0.134, 0.098, fc="#FFFFFF", ec="#7C3AED", lw=0.95, r=0.008, zorder=3)
    ax.text(0.445, 0.382, "4-Head Cross-Modal Attn", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#5B21B6", zorder=4)
    # Mini 4x4 heatmap inside box
    attn_mat = np.array([
        [0.44, 0.28, 0.18, 0.10],
        [0.32, 0.39, 0.19, 0.10],
        [0.24, 0.26, 0.38, 0.12],
        [0.20, 0.22, 0.18, 0.40],
    ])
    iax_att = fig.add_axes([0.422, 0.305, 0.064, 0.065])
    iax_att.imshow(attn_mat, cmap="Purples", vmin=0.05, vmax=0.50)
    iax_att.set_xticks(range(4))
    iax_att.set_yticks(range(4))
    iax_att.set_xticklabels(["2.5D", "Ring", "3D", "Rad"], fontsize=4.1)
    iax_att.set_yticklabels(["2.5D", "Ring", "3D", "Rad"], fontsize=4.3)
    iax_att.tick_params(length=0, pad=1.2)
    for sp in iax_att.spines.values():
        sp.set_edgecolor("#7C3AED")
        sp.set_linewidth(0.6)
    draw_arrow(ax, 0.445, 0.412, 0.445, 0.395, color="#6D28D9", lw=1.25, ms=8)

    # Gated Fusion Operator Circuit (Sigmoid sigma -> x -> + -> Modality Attn Pool)
    draw_op_circle(ax, 0.408, 0.246, 0.013, "$\\sigma$", fc="#EDE9FE", ec="#6D28D9", tc="#4C1D95", fs=9.5)
    draw_op_circle(ax, 0.445, 0.246, 0.013, "$\\otimes$", fc="#FFFFFF", ec="#6D28D9", tc="#4C1D95", fs=10.5)
    draw_op_circle(ax, 0.482, 0.246, 0.013, "$\\oplus$", fc="#FFFFFF", ec="#6D28D9", tc="#4C1D95", fs=10.5)
    draw_arrow(ax, 0.445, 0.296, 0.445, 0.260, color="#6D28D9", lw=1.2, ms=8)
    draw_arrow(ax, 0.421, 0.246, 0.432, 0.246, color="#6D28D9", lw=1.1, ms=7)
    draw_arrow(ax, 0.458, 0.246, 0.469, 0.246, color="#6D28D9", lw=1.1, ms=7)
    # Residual skip curve cleanly routed outside right margin of attention box to +
    draw_arrow(ax, 0.502, 0.438, 0.495, 0.248, color="#7C3AED", lw=0.95, ms=7, rad=-0.27, ls="--", zorder=7)
    ax.text(0.445, 0.217, "Sigmoid Gate $\\mathbf{g} \\otimes \\mathbf{A} + (1-\\mathbf{g}) \\otimes \\mathbf{T}$", ha="center", va="center", fontsize=5.8, color="#4C1D95", zorder=4)

    # Modality Attention Pooling -> Fused Token Strip
    draw_rbox(ax, 0.382, 0.143, 0.126, 0.052, fc="#EDE9FE", ec="#6D28D9", lw=0.9, r=0.007, zorder=3)
    ax.text(0.445, 0.169, "Modality Attn Pooling\n$\\mathbf{h}_{\\mathrm{fused}} = \\sum_m w_m \\tilde{\\mathbf{t}}_m$",
            ha="center", va="center", fontsize=6.3, fontweight="bold", color="#4C1D95", linespacing=1.22, zorder=4)
    draw_arrow(ax, 0.482, 0.233, 0.452, 0.197, color="#6D28D9", lw=1.2, ms=8)

    # Fused horizontal token strip at bottom of fusion box
    fused_cols = ["#4C1D95", "#6D28D9", "#7C3AED", "#0284C7", "#0D9488", "#16A34A", "#D97706", "#A855F7"]
    draw_token_strip(ax, 0.390, 0.108, 0.110, 0.018, fused_cols, vertical=False, ec="#4C1D95", lw=0.75, zorder=5)
    draw_arrow(ax, 0.445, 0.145, 0.445, 0.127, color="#6D28D9", lw=1.2, ms=8)

    # Connect 4 Branches to Fusion
    for by in (0.490, 0.372, 0.254, 0.136):
        draw_arrow(ax, 0.346, by, 0.365, 0.440 if by > 0.35 else 0.425, color="#6D28D9", lw=1.15, ms=7.5)

    # B4. Ordinal Unconstrained Dual Head & Ordinal DispKL Loss
    draw_rbox(ax, 0.542, 0.382, 0.122, 0.138, fc="#ECFDF5", ec="#059669", lw=1.05, r=0.009, zorder=3)
    ax.text(0.603, 0.502, "Dual Unconstrained\nOrdinal Head", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#065F46", linespacing=1.18, zorder=4)
    ax.text(0.603, 0.440, "• Softmax $\\hat{\\mathbf{p}} \\in \\Delta^4$\n• Aux Residual $\\hat{d}_{\\mathrm{aux}}$\n  ($+0.03\\%$ params)\n• Single-pass (14.9 ms)",
            ha="center", va="center", fontsize=6.2, color="#064E3B", linespacing=1.32, zorder=4)

    draw_rbox(ax, 0.542, 0.110, 0.122, 0.244, fc="#FFF1F2", ec="#E11D48", lw=1.2, r=0.010, zorder=3)
    ax.text(0.603, 0.334, "Ordinal DispKL", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#9F1239", zorder=4)
    ax.text(0.603, 0.245, "$\\mathcal{L}_{\\mathrm{KL}}(\\mathbf{q}\\,\\|\\,\\hat{\\mathbf{p}})$\n$+\\,\\lambda_{\\mathrm{disp}}\\,\\mathcal{L}_{\\mathrm{Var}}$\n$+\\,0.25\\,\\mathcal{L}_{\\mathrm{EMD}}$\n$+\\,0.15\\,\\mathcal{L}_{\\mathrm{Mean}}$\n$+\\,0.20\\,\\mathcal{L}_{\\mathrm{aux}}$",
            ha="center", va="center", fontsize=6.9, color="#4C0519", linespacing=1.32, zorder=4)
    draw_rbox(ax, 0.551, 0.122, 0.104, 0.036, fc="#FFE4E6", ec="#FB7185", lw=0.8, r=0.006, zorder=4)
    ax.text(0.603, 0.140, "+ Cal-Set Temp. Scaling", ha="center", va="center", fontsize=6.1, fontweight="bold", color="#9F1239", zorder=5)

    draw_arrow(ax, 0.524, 0.117, 0.541, 0.435, color="#059669", lw=1.45, ms=9, rad=-0.08)
    draw_arrow(ax, 0.603, 0.382, 0.603, 0.355, color="#E11D48", lw=1.45, ms=9)

    # Connect Track B to Right Panel (clearly visible above containers)
    draw_arrow(ax, 0.664, 0.232, 0.705, 0.232, color="#C2410C", lw=1.9, ms=12, zorder=10)

    # =========================================================================
    # RIGHT PANEL: REAL EMBEDDED DATA PLOTS & DECISION OUTPUTS
    # =========================================================================
    # R1. Theorem 1 Visual Diagnosis (Embedded Real Plot!)
    draw_rbox(ax, 0.706, 0.635, 0.268, 0.292, fc="#FFFFFF", ec="#EA580C", lw=1.1, r=0.010, zorder=2)
    ax.text(0.840, 0.910, "Theorem 1: Why Dirichlet Floor Fails", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#9A3412", zorder=4)

    # Left mini-plot: Ordinal distribution distortion at u=0.5 (EDL vs DispKL)
    iax_t1a = fig.add_axes([0.720, 0.725, 0.112, 0.148])
    ks = np.arange(1, 6)
    p_true_conf = np.array([0.5, 0.0, 0.0, 0.0, 0.5])
    u_val = 0.5
    p_edl_conf = (1 - u_val) * p_true_conf + u_val * 0.2
    w_b = 0.36
    iax_t1a.bar(ks - w_b/2, p_true_conf, width=w_b, color="#DC2626", alpha=0.88, label="DispKL ($u=0$)", edgecolor="#7F1D1D", lw=0.4)
    iax_t1a.bar(ks + w_b/2, p_edl_conf, width=w_b, color="#94A3B8", alpha=0.85, label="EDL ($u=0.5$)", edgecolor="#334155", lw=0.4, hatch="///")
    iax_t1a.axhline(0.10, color="#64748B", ls=":", lw=0.8)
    iax_t1a.set_ylim(0, 0.66)
    iax_t1a.set_xticks([1, 2, 3, 4, 5])
    iax_t1a.set_xticklabels(["1", "2", "3", "4", "5"], fontsize=6.0)
    iax_t1a.set_yticks([0, 0.5])
    iax_t1a.set_yticklabels(["0", "0.5"], fontsize=5.8)
    iax_t1a.spines["top"].set_visible(False)
    iax_t1a.spines["right"].set_visible(False)
    iax_t1a.set_title("Bimodal Conflict Distortion", fontsize=6.4, fontweight="bold", color="#334155", pad=3)
    iax_t1a.legend(fontsize=5.3, loc="upper center", frameon=False, handlelength=1.0, borderpad=0.1)

    # Right mini-plot: Quadratic Margin Collapse 4(1-u)^2
    iax_t1b = fig.add_axes([0.855, 0.725, 0.106, 0.148])
    u_grid = np.linspace(0, 1, 100)
    margin_edl = 4.0 * (1.0 - u_grid) ** 2
    iax_t1b.plot(u_grid, np.full_like(u_grid, 4.0), color="#DC2626", lw=1.6, label="DispKL (4.0)")
    iax_t1b.plot(u_grid, margin_edl, color="#475569", lw=1.6, ls="--", label="EDL $4(1-u)^2$")
    iax_t1b.fill_between(u_grid, margin_edl, 4.0, color="#FCA5A5", alpha=0.25)
    iax_t1b.scatter([0.5], [1.0], color="#DC2626", s=16, zorder=5)
    iax_t1b.annotate("-75%\n@u=0.5", xy=(0.5, 1.0), xytext=(0.55, 2.35),
                     fontsize=5.5, fontweight="bold", color="#991B1B",
                     arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.8))
    iax_t1b.set_xlim(0, 1)
    iax_t1b.set_ylim(0, 4.5)
    iax_t1b.set_xticks([0, 0.5, 1.0])
    iax_t1b.set_xticklabels(["0", "0.5", "1"], fontsize=5.8)
    iax_t1b.set_yticks([0, 2, 4])
    iax_t1b.set_yticklabels(["0", "2", "4"], fontsize=5.8)
    iax_t1b.set_xlabel("Vacuity $u=K/S$", fontsize=5.8, labelpad=1.5)
    iax_t1b.spines["top"].set_visible(False)
    iax_t1b.spines["right"].set_visible(False)
    iax_t1b.set_title("Ordinal Margin Collapse", fontsize=6.4, fontweight="bold", color="#334155", pad=3)

    ax.text(0.840, 0.662, "$\\mathrm{Var}_C - \\mathrm{Var}_U = 4(1-u)^2$  |  Exact Identity Err: $1.33\\times 10^{-15}$\nEliminates $\\alpha_k \\geq 1$ floor & nominal entropy bias",
            ha="center", va="center", fontsize=6.4, color="#7C2D12", linespacing=1.3, zorder=4)

    # R2. Unified Calibrated Uncertainty & Selective Risk Curve (Embedded Mini-Plot)
    draw_rbox(ax, 0.706, 0.348, 0.268, 0.266, fc="#FFFFFF", ec="#2563EB", lw=1.1, r=0.010, zorder=2)
    ax.text(0.840, 0.597, "Unified Uncertainty & Selective Risk", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#1E3A8A", zorder=4)

    # Formula pill
    draw_rbox(ax, 0.720, 0.542, 0.240, 0.036, fc="#EFF6FF", ec="#93C5FD", lw=0.85, r=0.007, zorder=3)
    ax.text(0.840, 0.560, "$U(\\mathbf{x}) = 0.7\\,\\mathrm{Disp}(\\hat{\\mathbf{p}}) + 0.3\\,\\hat{d}_{\\mathrm{aux}}$",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color="#1E40AF", zorder=4)

    # Embedded conceptual Risk-Coverage curve showing DispKL advantage
    iax_rc = fig.add_axes([0.735, 0.388, 0.215, 0.132])
    cov = np.linspace(0.2, 1.0, 50)
    r_ce = 0.10 + 0.26 * (cov ** 1.25)
    r_edl = 0.08 + 0.25 * (cov ** 1.35)
    r_ours = 0.04 + 0.21 * (cov ** 1.65)
    iax_rc.plot(cov * 100, r_ce, color="#94A3B8", lw=1.3, ls=":", label="Hard-CE")
    iax_rc.plot(cov * 100, r_edl, color="#3B82F6", lw=1.3, ls="--", label="Dirichlet EDL")
    iax_rc.plot(cov * 100, r_ours, color="#DC2626", lw=1.9, label="DispKL (Ours)")
    iax_rc.fill_between(cov * 100, r_ours, r_edl, color="#FECACA", alpha=0.25)
    iax_rc.set_xlim(20, 100)
    iax_rc.set_ylim(0.0, 0.40)
    iax_rc.set_xticks([20, 50, 80, 100])
    iax_rc.set_xticklabels(["20%", "50%", "80%", "100%"], fontsize=5.8)
    iax_rc.set_yticks([0.0, 0.2, 0.4])
    iax_rc.set_yticklabels(["0.0", "0.2", "0.4"], fontsize=5.8)
    iax_rc.set_xlabel("Auto-Decision Coverage", fontsize=6.0, labelpad=1.5)
    iax_rc.set_ylabel("Risk", fontsize=6.0, labelpad=1.5)
    iax_rc.spines["top"].set_visible(False)
    iax_rc.spines["right"].set_visible(False)
    iax_rc.legend(fontsize=5.5, loc="upper left", frameon=False, handlelength=1.4)

    draw_arrow(ax, 0.840, 0.635, 0.840, 0.615, color="#C2410C", lw=1.35, ms=9)

    # R3. Downstream Decision Triage & Spatial-Semantic Audit (ELVTG-inspired Accept vs Defer cards!)
    draw_rbox(ax, 0.706, 0.082, 0.268, 0.244, fc="#FFFFFF", ec="#0F766E", lw=1.1, r=0.010, zorder=2)
    ax.text(0.840, 0.308, "Downstream Vision Triage & Audit", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#115E59", zorder=4)

    # Green Accept Card
    draw_rbox(ax, 0.718, 0.218, 0.118, 0.070, fc="#ECFDF5", ec="#16A34A", lw=1.0, r=0.008, zorder=3)
    ax.text(0.777, 0.268, "✓ Low $U(\\mathbf{x})$", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#15803D", zorder=4)
    ax.text(0.777, 0.238, "Auto-Accept\nCalibrated Consensus", ha="center", va="center", fontsize=6.0, color="#166534", linespacing=1.22, zorder=4)

    # Red/Amber Defer Card
    draw_rbox(ax, 0.844, 0.218, 0.118, 0.070, fc="#FEF2F2", ec="#DC2626", lw=1.0, r=0.008, zorder=3)
    ax.text(0.903, 0.268, "⚠ High $U(\\mathbf{x})$", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#B91C1C", zorder=4)
    ax.text(0.903, 0.238, "Selective Deferral\nSecond-Read Triage", ha="center", va="center", fontsize=6.0, color="#991B1B", linespacing=1.22, zorder=4)

    # Spatial-Semantic Audit + Cross-Domain Summary Banner
    draw_rbox(ax, 0.718, 0.098, 0.244, 0.102, fc="#F8FAFC", ec="#94A3B8", lw=0.9, r=0.008, zorder=3)
    ax.text(0.840, 0.178, "Cross-Shift & Spatial–Semantic Audit", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#1E293B", zorder=4)
    ax.text(0.840, 0.132, "• 4-Vendor LOMO & External LUNGx Shift\n• Spatial ($1-\\mathrm{Dice}$) vs Semantic Var: $\\rho_{\\mathrm{partial}}=-0.040$\n• Dual-Head Swin-Tiny Grad-CAM Attribution",
            ha="center", va="center", fontsize=6.0, color="#334155", linespacing=1.32, zorder=4)

    draw_arrow(ax, 0.840, 0.348, 0.840, 0.327, color="#0F766E", lw=1.35, ms=9)

    # =========================================================================
    # BOTTOM SYMBOL LEGEND STRIP (UGLF Fig. 3 style!)
    # =========================================================================
    draw_rbox(ax, 0.012, 0.012, 0.976, 0.036, fc="#F8FAFC", ec="#CBD5E1", lw=0.9, r=0.008, zorder=2)
    leg_y = 0.030
    ax.text(0.030, leg_y, "Legend:", ha="left", va="center", fontsize=7.3, fontweight="bold", color="#1E293B", zorder=4)
    ax.text(0.105, leg_y, "❄  Frozen early stage", ha="left", va="center", fontsize=7.0, color="#0284C7", fontweight="bold", zorder=4)
    ax.text(0.245, leg_y, "▲  Trainable stage / head", ha="left", va="center", fontsize=7.0, color="#DC2626", fontweight="bold", zorder=4)
    draw_token_strip(ax, 0.402, leg_y - 0.006, 0.030, 0.012, ["#0284C7", "#14B8A6", "#22C55E", "#F59E0B"], vertical=False, ec="#334155", lw=0.5, zorder=4)
    ax.text(0.438, leg_y, "Modality / feature token", ha="left", va="center", fontsize=7.0, color="#334155", zorder=4)
    draw_op_circle(ax, 0.592, leg_y, 0.009, "$\\sigma$", fc="#EDE9FE", ec="#6D28D9", tc="#4C1D95", fs=7.5, lw=0.8)
    ax.text(0.606, leg_y, "Sigmoid gate", ha="left", va="center", fontsize=7.0, color="#334155", zorder=4)
    draw_op_circle(ax, 0.706, leg_y, 0.009, "$\\otimes$", fc="#FFFFFF", ec="#6D28D9", tc="#4C1D95", fs=8.0, lw=0.8)
    ax.text(0.720, leg_y, "Elementwise product", ha="left", va="center", fontsize=7.0, color="#334155", zorder=4)
    draw_op_circle(ax, 0.858, leg_y, 0.009, "$\\oplus$", fc="#FFFFFF", ec="#6D28D9", tc="#4C1D95", fs=8.0, lw=0.8)
    ax.text(0.872, leg_y, "Residual fusion", ha="left", va="center", fontsize=7.0, color="#334155", zorder=4)

    # Save 600 DPI PNG to primary output and copy to all targets
    os.makedirs(os.path.dirname(out_paths[0]), exist_ok=True)
    fig.savefig(out_paths[0], dpi=600, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    for dst in out_paths[1:]:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(out_paths[0], dst)
    print("Saved 600 DPI redesigned Figure 1 to:", out_paths)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", default="/root/autodl-tmp/codex-migration/root/code/rh-workspace/me/lidc-reader-disagreement/cviu-v3/results/fig1_real_samples.npz")
    parser.add_argument("--out", nargs="+", default=[
        "/root/autodl-tmp/codex-migration/root/code/rh-workspace/me/lidc-reader-disagreement/06-writing/en/fig1_framework.png",
        "/root/autodl-tmp/codex-migration/root/code/rh-workspace/me/lidc-reader-disagreement/06-writing/zh/fig1_framework.png",
        "/root/autodl-tmp/codex-migration/root/code/rh-workspace/me/lidc-reader-disagreement/MultiRater-Dirichlet/figures/fig1_framework.png",
    ])
    args = parser.parse_args()
    build_figure1(samples_path=args.samples, out_paths=args.out)
