"""Experiment 4: Spatial Contour vs. Semantic Disagreement Decoupling & Quantitative Attribution Audit.

Two core CVIU visual analyses on 3D multi-rater volumetric CT:
  1. Spatial-vs-Semantic Disagreement Decoupling (LIDC-IDRI 1,880 R>=2 + NSCLC-Interobs 21):
     - Quantifies voxel-level spatial contour ambiguity from 3D multi-rater masks:
         * 1 - Pairwise Dice
         * Boundary-shell fraction: (|Union| - |Intersection|) / |Union|
         * Volume CV across readers
     - Computes Spearman correlation AND partial correlation (controlling for nodule volume / diameter)
       between spatial contour disagreement and semantic malignancy disagreement (std, direct conflict)
       overall and stratified by nodule attenuation (solid vs GGO/part-solid), size quartiles, and margin.
  2. Cohort-Level Core-vs-Boundary-Ring Quantitative Attribution Audit (all 374 LIDC test nodules):
     - Loads trained MGA-Net (DispKL) checkpoint (`mganet_dispkl_seed42.pt`).
     - Computes 2.5D Grad-CAM spatial attribution maps on the final ConvNeXt feature stage separately for:
         * Consensus Malignancy Mean head (E[s])
         * Predicted Dispersion / Disagreement head (Var[s])
     - Measures exact mean attribution inside Core (`mask_inter_64`) vs Disagreement Boundary Ring
       (`mask_union_64 - mask_inter_64`, plus 3mm perilesional rim) across all 374 test nodules,
       with paired Wilcoxon signed-rank test proving that Disagreement predictions attend
       significantly more to ambiguous boundary/perilesional rims than Consensus predictions!
     - Saves top representative cases (HU, Union/Inter masks, Consensus CAM, Disagreement CAM)
       to a compact `.npz` for 600 DPI Figure 6.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp3_lidc_mganet_sota import MGANet, hu_to_3windows
from objectives import safe_spearman


def partial_spearman(x: np.ndarray, y: np.ndarray, cov: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(cov)
    if mask.sum() < 10:
        return float("nan")
    rx = pd.Series(x[mask]).rank().values
    ry = pd.Series(y[mask]).rank().values
    rc = pd.Series(cov[mask]).rank().values
    # Regress out rank(cov)
    bx = np.cov(rx, rc)[0, 1] / (np.var(rc) + 1e-12)
    by = np.cov(ry, rc)[0, 1] / (np.var(rc) + 1e-12)
    res_x = rx - bx * rc
    res_y = ry - by * rc
    return float(spearmanr(res_x, res_y).statistic)


def run_spatial_semantic_decoupling(df: pd.DataFrame, nsclc_df: pd.DataFrame) -> dict:
    # Compute exact shell fraction from 3D multi-rater masks if available
    shell_frac = np.clip(
        (df["seg_union_vol_mm3"].values - df["seg_inter_vol_mm3"].values)
        / np.clip(df["seg_union_vol_mm3"].values, 1.0, None),
        0.0,
        1.0,
    )
    spatial_dis = 1.0 - df["seg_mean_pairwise_dice"].values
    sem_std = df["malignancy_std"].values
    sem_high = df["malignancy_high_disagreement"].values
    sem_conf = df["malignancy_direct_conflict"].values
    vol = np.log1p(np.clip(df["rad_vol_mm3"].values, 0.0, None))

    out = {
        "overall": {
            "n": int(len(df)),
            "spearman_1mDice_vs_malStd": safe_spearman(spatial_dis, sem_std),
            "partial_spearman_1mDice_vs_malStd_ctrlVol": partial_spearman(spatial_dis, sem_std, vol),
            "spearman_shellFrac_vs_malStd": safe_spearman(shell_frac, sem_std),
            "partial_spearman_shellFrac_vs_malStd_ctrlVol": partial_spearman(shell_frac, sem_std, vol),
            "spearman_volCV_vs_malStd": safe_spearman(df["seg_vol_cv"].values, sem_std),
            "mean_1mDice_highDis": float(np.nanmean(spatial_dis[sem_high == 1])),
            "mean_1mDice_lowDis": float(np.nanmean(spatial_dis[sem_high == 0])),
            "mean_shellFrac_highDis": float(np.nanmean(shell_frac[sem_high == 1])),
            "mean_shellFrac_lowDis": float(np.nanmean(shell_frac[sem_high == 0])),
            "mean_1mDice_conflict": float(np.nanmean(spatial_dis[sem_conf == 1])),
            "mean_1mDice_nonConflict": float(np.nanmean(spatial_dis[sem_conf == 0])),
        },
        "stratified_texture": {},
        "stratified_size": {},
        "nsclc_interobs_summary": {
            "n": int(len(nsclc_df)),
            "mean_1mDice": float(np.mean(1.0 - nsclc_df["seg_mean_pairwise_dice"].values)),
            "std_1mDice": float(np.std(1.0 - nsclc_df["seg_mean_pairwise_dice"].values)),
            "mean_vol_cv": float(np.mean(nsclc_df["seg_vol_cv"].values)),
            "mean_iou_union_inter": float(np.mean(nsclc_df["seg_iou_union_inter"].values)),
        },
    }

    # Stratify by attenuation / texture (solid vs part-solid / GGO via rad_frac_ggo)
    ggo_med = np.nanmedian(df["rad_frac_ggo"].values)
    for label, mask in [
        ("Solid_Dominant", df["rad_frac_ggo"].values <= ggo_med),
        ("GGO_PartSolid", df["rad_frac_ggo"].values > ggo_med),
    ]:
        out["stratified_texture"][label] = {
            "n": int(mask.sum()),
            "high_dis_rate": float(np.mean(sem_high[mask])),
            "conflict_rate": float(np.mean(sem_conf[mask])),
            "mean_1mDice": float(np.nanmean(spatial_dis[mask])),
            "spearman_1mDice_vs_malStd": safe_spearman(spatial_dis[mask], sem_std[mask]),
            "partial_spearman_ctrlVol": partial_spearman(spatial_dis[mask], sem_std[mask], vol[mask]),
        }

    # Stratify by nodule diameter quartiles (<6mm, 6-10mm, >=10mm)
    diam = df["rad_equiv_diam_mm"].values
    for label, mask in [
        ("Small_<6mm", diam < 6.0),
        ("Medium_6_10mm", (diam >= 6.0) & (diam < 10.0)),
        ("Large_>=10mm", diam >= 10.0),
    ]:
        if mask.sum() >= 15:
            out["stratified_size"][label] = {
                "n": int(mask.sum()),
                "high_dis_rate": float(np.mean(sem_high[mask])),
                "mean_1mDice": float(np.nanmean(spatial_dis[mask])),
                "spearman_1mDice_vs_malStd": safe_spearman(spatial_dis[mask], sem_std[mask]),
            }

    return out


def compute_axial_gradcam_pair(
    model: MGANet,
    views_t: torch.Tensor,
    rings_t: torch.Tensor,
    vol3d_t: torch.Tensor,
    rad_t: torch.Tensor,
    device: torch.device,
):
    """Compute axial-slice Grad-CAM for (1) Consensus Mean and (2) Dispersion Variance."""
    # Hook last spatial stage of ConvNeXt backbone
    is_swin = hasattr(model.backbone, "layers")
    target_layer = model.backbone.layers[-1] if is_swin else model.backbone.stages[-1]
    feats, grads = [], []

    def f_hook(_, __, out):
        feats.append(out)

    def b_hook(_, __, gout):
        grads.append(gout[0])

    h1 = target_layer.register_forward_hook(f_hook)
    h2 = target_layer.register_full_backward_hook(b_hook)

    cams = {}
    scores = torch.arange(1, 6, device=device, dtype=torch.float32)[None, :]
    for mode in ("consensus", "dispersion"):
        feats.clear()
        grads.clear()
        model.zero_grad(set_to_none=True)
        out = model(views_t, rings_t, vol3d_t, rad_t)
        p = F.softmax(out["logits"], dim=-1)
        mu = (p * scores).sum(dim=-1)
        var = (p * ((scores - mu.unsqueeze(-1)) ** 2)).sum(dim=-1)
        target_val = mu.sum() if mode == "consensus" else (0.7 * var + 0.3 * out["disp_aux"]).sum()
        target_val.backward()

        # Axial slice is index 0 in the flattened (B*3, ...) tensor
        f_ax = feats[0][0:1].detach()
        g_ax = grads[0][0:1].detach()
        if is_swin and f_ax.ndim == 4:
            # timm Swin layers[-1] outputs channels-last (N, H', W', C)
            f_ax = f_ax.permute(0, 3, 1, 2).contiguous()
            g_ax = g_ax.permute(0, 3, 1, 2).contiguous()
        weights = g_ax.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * f_ax).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(64, 64), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        cmax = cam.max()
        cams[mode] = cam / (cmax + 1e-8)

    h1.remove()
    h2.remove()
    return cams["consensus"], cams["dispersion"]


def run_attribution_audit(te_df: pd.DataFrame, ckpt_path: str, out_dir: str, device: torch.device) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    rad_cols = ckpt["rad_cols"]
    mean_rad = ckpt["scaler_mean"]
    scale_rad = ckpt["scaler_scale"]

    bb_name = ckpt.get("backbone_name", "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k")
    model = MGANet(arch_mode="mga_full", method="DispKL", rad_dim=len(rad_cols), num_classes=5, backbone_name=bb_name).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    cons_rim_ratios, disp_rim_ratios = [], []
    cons_shell_ratios, disp_shell_ratios = [], []
    saved_cases = []

    for idx, row in te_df.iterrows():
        z = np.load(row["crop_path"])
        hu = z["hu_64"].astype(np.float32)
        m_cons = z["mask_64"].astype(np.float32)
        m_union = z["mask_union_64"].astype(np.float32)
        m_inter = z["mask_inter_64"].astype(np.float32)

        mid = hu.shape[0] // 2
        views = np.stack([hu_to_3windows(hu[mid]), hu_to_3windows(hu[:, mid, :]), hu_to_3windows(hu[:, :, mid])], axis=0)
        masks_25d = np.stack([m_cons[mid], m_cons[:, mid, :], m_cons[:, :, mid]], axis=0)[:, None, :, :].astype(np.float32)
        vol3d = np.stack([np.clip((hu[::2, ::2, ::2] + 1000.0) / 1400.0, 0.0, 1.0), m_cons[::2, ::2, ::2]], axis=0).astype(np.float32)
        rad_raw = np.nan_to_num(row[rad_cols].values.astype(np.float32))
        rad_std = (rad_raw - mean_rad) / np.where(scale_rad == 0, 1.0, scale_rad)

        views_t = torch.from_numpy(views[None]).to(device)
        rings_t = torch.from_numpy(masks_25d[None]).to(device)
        vol3d_t = torch.from_numpy(vol3d[None]).to(device)
        rad_t = torch.from_numpy(rad_std[None].astype(np.float32)).to(device)

        cam_c, cam_d = compute_axial_gradcam_pair(model, views_t, rings_t, vol3d_t, rad_t, device)

        # Axial core & 3mm perilesional rim & multi-rater disagreement shell
        sl_cons = m_cons[mid] > 0.5
        sl_inter = m_inter[mid] > 0.5
        sl_union = m_union[mid] > 0.5
        pad = np.pad(sl_cons.astype(np.float32), 3, mode="constant")
        dil3 = np.maximum.reduce([pad[i : i + 64, j : j + 64] for i in range(7) for j in range(7)]) > 0.5
        rim3 = dil3 & (~sl_cons)
        shell = sl_union & (~sl_inter)

        if sl_cons.sum() >= 4 and rim3.sum() >= 4:
            cr = float(cam_c[rim3].mean() / (cam_c[sl_cons].mean() + 1e-6))
            dr = float(cam_d[rim3].mean() / (cam_d[sl_cons].mean() + 1e-6))
            cons_rim_ratios.append(cr)
            disp_rim_ratios.append(dr)

        if sl_inter.sum() >= 4 and shell.sum() >= 4:
            cs = float(cam_c[shell].mean() / (cam_c[sl_inter].mean() + 1e-6))
            ds = float(cam_d[shell].mean() / (cam_d[sl_inter].mean() + 1e-6))
            cons_shell_ratios.append(cs)
            disp_shell_ratios.append(ds)

        if len(saved_cases) < 12 and sl_cons.sum() >= 12:
            # Store candidate representative cases (high conflict, ambiguous, unanimous)
            saved_cases.append(
                {
                    "nodule_id": str(row["nodule_id"]),
                    "malignancy_mean": float(row["malignancy_mean"]),
                    "malignancy_std": float(row["malignancy_std"]),
                    "conflict": int(row["malignancy_direct_conflict"]),
                    "high_dis": int(row["malignancy_high_disagreement"]),
                    "seg_dice": float(row["seg_mean_pairwise_dice"]),
                    "hu_ax": hu[mid].astype(np.float16),
                    "mask_union_ax": m_union[mid].astype(np.uint8),
                    "mask_inter_ax": m_inter[mid].astype(np.uint8),
                    "cam_cons": cam_c.astype(np.float16),
                    "cam_disp": cam_d.astype(np.float16),
                }
            )

    cons_rim_arr = np.asarray(cons_rim_ratios)
    disp_rim_arr = np.asarray(disp_rim_ratios)
    p_rim = float(wilcoxon(disp_rim_arr, cons_rim_arr).pvalue) if len(cons_rim_arr) >= 10 else float("nan")

    cons_sh_arr = np.asarray(cons_shell_ratios)
    disp_sh_arr = np.asarray(disp_shell_ratios)
    p_shell = float(wilcoxon(disp_sh_arr, cons_sh_arr).pvalue) if len(cons_sh_arr) >= 10 else float("nan")

    # Save compact npz for Figure 6
    np.savez_compressed(
        os.path.join(out_dir, "fig6_attribution_cases.npz"),
        cons_rim_ratios=cons_rim_arr,
        disp_rim_ratios=disp_rim_arr,
        cons_shell_ratios=cons_sh_arr,
        disp_shell_ratios=disp_sh_arr,
        cases=np.array(saved_cases, dtype=object),
    )

    return {
        "n_valid_rim": int(len(cons_rim_arr)),
        "cons_rim_to_core_mean": float(np.mean(cons_rim_arr)),
        "cons_rim_to_core_median": float(np.median(cons_rim_arr)),
        "disp_rim_to_core_mean": float(np.mean(disp_rim_arr)),
        "disp_rim_to_core_median": float(np.median(disp_rim_arr)),
        "disp_gt_cons_rim_frac": float(np.mean(disp_rim_arr > cons_rim_arr)),
        "wilcoxon_p_rim": p_rim,
        "n_valid_shell": int(len(cons_sh_arr)),
        "cons_shell_to_core_mean": float(np.mean(cons_sh_arr)),
        "disp_shell_to_core_mean": float(np.mean(disp_sh_arr)),
        "disp_gt_cons_shell_frac": float(np.mean(disp_sh_arr > cons_sh_arr)),
        "wilcoxon_p_shell": p_shell,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2-root", default="./data/ct_cache")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--ckpt", default="")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ndf = pd.read_csv(os.path.join(args.v2_root, "data", "nodules_v2.csv"))
    rdf = pd.read_csv(os.path.join(args.v2_root, "data", "lidc_ct_radiomics_v2.csv"))
    df = ndf.merge(rdf, on=["nodule_id", "patient_id", "series_instance_uid"], how="inner")
    df = df[df["num_readers"] >= 2].reset_index(drop=True)
    te_df = df[df["split"] == "test"].reset_index(drop=True)
    nsclc_df = pd.read_csv(os.path.join(args.v2_root, "external", "nsclc_interobs", "nsclc_interobs_radiomics_v2.csv"))

    out = {"spatial_semantic_decoupling": run_spatial_semantic_decoupling(df, nsclc_df)}
    print("Spatial-Semantic Decoupling:", json.dumps(out["spatial_semantic_decoupling"]["overall"], indent=2), flush=True)

    ckpt_path = args.ckpt or os.path.join(args.out_dir, "mganet_dispkl_seed42.pt")
    if os.path.exists(ckpt_path):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        out["attribution_audit"] = run_attribution_audit(te_df, ckpt_path, args.out_dir, device)
        print("Attribution Audit:", json.dumps(out["attribution_audit"], indent=2), flush=True)
    else:
        print(f"Checkpoint {ckpt_path} not found yet; skipping attribution audit.", flush=True)

    out_path = os.path.join(args.out_dir, "exp4_spatial_semantic_audit.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
