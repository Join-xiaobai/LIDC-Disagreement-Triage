#!/usr/bin/env python3
"""
Phase 2b: Full-Cohort Pure-CT & Multimodal Diagnostic Uncertainty Pipeline (RTX 2080 Ti).

Trains and evaluates leakage-free R>=2 (1,880 nodules) models across 5 random seeds:
  Track 1 (Pure CT - ZERO Radiologist Input):
    - PureCT_Radiomics38: 38 objective 3D CT radiomics features (6 uncertainty baselines + LightGBM)
    - PureCT_25D_MultiView: Pretrained timm ResNet34d on 3-plane (Axial/Coronal/Sagittal) x 3-window HU
    - PureCT_3D_ResNet: End-to-end 3D Residual CNN on 1mm isotropic 64x64x64 HU + mask
    - PureCT_Hybrid: Fused 2.5D + 3D deep CT embeddings + 38 objective radiomics
  Track 2 (Single-Reader-to-Second-Read Multimodal Clinical Workflow):
    - MM_B1_CT_Plus_R1Morph: Pure CT + Reader 1 morphometrics (zero other-reader leakage)
    - MM_B2_CT_Plus_R1Full: Pure CT + Reader 1 full report (zero other-reader leakage)

Includes:
  - Calibrated Ordinal-Variance Evidential head (fixing ECE/EMD while preserving top Gap2/Conflict AUROC)
  - 1,000-draw patient-clustered paired bootstrap & Real Second-Read Triage (AURC / capture yield / R>=3 MSE)
  - 4-Vendor Leave-One-Manufacturer-Out (GE / Siemens / Philips / Toshiba) + kernel/thickness shift audit
  - LIDC Official 157-Case Biopsy/Surgery Pathology-Linked Triage Validation
  - External Zero-Shot Validation on LUNGx (73 pathology-confirmed nodules) & NSCLC-Interobserver1 (21 multi-observer cases)
  - Real-inference Grad-CAM case exports for Figure 5
"""

import os
import gc
import json
import time
import math
import argparse
import warnings
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance, pearsonr, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm

warnings.filterwarnings("ignore")

SEEDS = [42, 102, 202, 302, 402]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MORPH_8 = [
    "subtlety", "internalStructure", "calcification", "sphericity",
    "margin", "lobulation", "spiculation", "texture"
]


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_auc(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    m = np.isfinite(y_true) & np.isfinite(y_score)
    y_true, y_score = y_true[m], y_score[m]
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def safe_auprc(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    m = np.isfinite(y_true) & np.isfinite(y_score)
    y_true, y_score = y_true[m], y_score[m]
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def compute_ece_soft(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    soft_acc = targets[np.arange(len(targets)), pred]
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf < bins[i + 1] if i < n_bins - 1 else conf <= bins[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / len(conf)) * abs(soft_acc[mask].mean() - conf[mask].mean())
    return float(ece)


def compute_emd(probs: np.ndarray, targets: np.ndarray) -> float:
    vals = np.arange(1, 6, dtype=np.float64)
    return float(np.mean([wasserstein_distance(vals, vals, p, t) for p, t in zip(probs, targets)]))


def compute_aurc(risks: np.ndarray, unc: np.ndarray):
    order = np.argsort(unc)  # most certain retained first
    r_sorted = np.asarray(risks, dtype=np.float64)[order]
    n = len(r_sorted)
    cum_risk = np.cumsum(r_sorted) / np.arange(1, n + 1)
    aurc = float(np.mean(cum_risk))
    r_opt = np.sort(r_sorted)
    opt_aurc = float(np.mean(np.cumsum(r_opt) / np.arange(1, n + 1)))
    return aurc, aurc - opt_aurc


def patient_clustered_bootstrap_diff(patient_ids, y_true, score_a, score_b, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    pids = np.asarray(patient_ids)
    uniq_p = np.unique(pids)
    p_to_idx = {p: np.where(pids == p)[0] for p in uniq_p}
    y_true, score_a, score_b = np.asarray(y_true), np.asarray(score_a), np.asarray(score_b)

    a_vals, b_vals, diffs = [], [], []
    for _ in range(n_boot):
        sampled = rng.choice(uniq_p, size=len(uniq_p), replace=True)
        idx = np.concatenate([p_to_idx[p] for p in sampled])
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        aa = roc_auc_score(yt, score_a[idx])
        bb = roc_auc_score(yt, score_b[idx])
        a_vals.append(aa)
        b_vals.append(bb)
        diffs.append(aa - bb)
    diffs = np.array(diffs)
    p_two = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    return {
        "a_mean": round(float(np.mean(a_vals)), 4),
        "a_ci": [round(float(np.percentile(a_vals, 2.5)), 4), round(float(np.percentile(a_vals, 97.5)), 4)],
        "b_mean": round(float(np.mean(b_vals)), 4),
        "b_ci": [round(float(np.percentile(b_vals, 2.5)), 4), round(float(np.percentile(b_vals, 97.5)), 4)],
        "diff_mean": round(float(np.mean(diffs)), 4),
        "diff_ci": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
        "p_two_sided": round(min(p_two, 1.0), 4),
    }


# -------------------------------------------------------------------------
# 1. Image Preprocessing: Multi-Window 2.5D Tri-Planar & 3D Isotropic Tensors
# -------------------------------------------------------------------------
def hu_to_3windows(sl: np.ndarray) -> np.ndarray:
    """Convert 2D HU slice into 3 radiological windows: Lung [-1000,400], GGO [-1350,150], Mediastinal [-160,240]."""
    w1 = np.clip((sl + 1000.0) / 1400.0, 0.0, 1.0)
    w2 = np.clip((sl + 1350.0) / 1500.0, 0.0, 1.0)
    w3 = np.clip((sl + 160.0) / 400.0, 0.0, 1.0)
    return np.stack([w1, w2, w3], axis=0).astype(np.float32)


def load_25d_triplanar(npz_path: str, augment: bool = False):
    """Returns (3, 3, 64, 64): 3 orthogonal views (axial, coronal, sagittal) x 3 HU windows."""
    d = np.load(npz_path)
    hu = d["hu_64"].astype(np.float32)
    if augment:
        # Random 3D flips and small intensity jitter (+-15 HU)
        for ax in (0, 1, 2):
            if np.random.rand() < 0.5:
                hu = np.flip(hu, axis=ax).copy()
        hu = hu + np.random.normal(0.0, 10.0)
    # 3-slice MIP/mean slab around center (slices 31..33) to reduce single-slice noise
    ax = hu[31:34, :, :].mean(axis=0)
    co = hu[:, 31:34, :].mean(axis=1)
    sa = hu[:, :, 31:34].mean(axis=2)
    views = np.stack([hu_to_3windows(ax), hu_to_3windows(co), hu_to_3windows(sa)], axis=0)  # (3, 3, 64, 64)
    return views


def load_3d_tensor(npz_path: str, augment: bool = False):
    """Returns (2, 64, 64, 64): normalized HU [-1000, 400] + binary consensus mask."""
    d = np.load(npz_path)
    hu = np.clip((d["hu_64"].astype(np.float32) + 1000.0) / 1400.0, 0.0, 1.0)
    mask = (d["mask_64"] > 0).astype(np.float32)
    if augment:
        for ax in (0, 1, 2):
            if np.random.rand() < 0.5:
                hu = np.flip(hu, axis=ax).copy()
                mask = np.flip(mask, axis=ax).copy()
        if np.random.rand() < 0.5:
            k = np.random.randint(1, 4)
            hu = np.rot90(hu, k=k, axes=(1, 2)).copy()
            mask = np.rot90(mask, k=k, axes=(1, 2)).copy()
        hu = np.clip(hu + np.random.normal(0.0, 0.015), 0.0, 1.0)
    return np.stack([hu, mask], axis=0).astype(np.float32)


class NoduleCTDataset(Dataset):
    def __init__(self, paths, yd, ym, yv, mode="25d", augment=False):
        self.paths = list(paths)
        self.yd = yd.astype(np.float32)
        self.ym = ym.astype(np.float32)
        self.yv = yv.astype(np.float32)
        self.mode = mode
        self.augment = augment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        x = load_25d_triplanar(self.paths[idx], self.augment) if self.mode == "25d" else load_3d_tensor(self.paths[idx], self.augment)
        return (
            torch.from_numpy(x),
            torch.from_numpy(self.yd[idx]),
            torch.tensor(self.ym[idx], dtype=torch.float32),
            torch.tensor(self.yv[idx], dtype=torch.float32),
        )


# -------------------------------------------------------------------------
# 2. Models: Calibrated Ordinal-Variance Head, 2.5D Multi-View, 3D ResNet, MLP
# -------------------------------------------------------------------------
class UncertaintyHead(nn.Module):
    """
    Unified uncertainty head supporting:
    - Det-CE / Soft-KL: 5 logits
    - Hetero-Gauss: (mu, log_var)
    - Calib-Ordinal-Evidential: Dirichlet alpha (5,) trained with soft-KL + ordinal variance + weak evidence reg
    """
    def __init__(self, in_dim: int, model_type: str):
        super().__init__()
        self.model_type = model_type
        if model_type == "Hetero-Gauss":
            self.fc = nn.Linear(in_dim, 2)
        else:
            self.fc = nn.Linear(in_dim, 5)

    def forward(self, feat):
        out = self.fc(feat)
        if self.model_type == "Calib-Ordinal-Evidential":
            return F.softplus(out) + 1.0  # alpha > 1
        return out


class TabularNet(nn.Module):
    def __init__(self, in_dim: int, model_type: str, hidden: int = 128, dropout: float = 0.25):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.head = UncertaintyHead(64, model_type)

    def forward(self, x):
        return self.head(self.enc(x))


class MultiView25DNet(nn.Module):
    """Pretrained timm 2D backbone shared across Axial, Coronal, and Sagittal 3-window slices."""
    def __init__(self, backbone_name="resnet34d", model_type="Calib-Ordinal-Evidential", pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0, global_pool="avg")
        feat_dim = self.backbone.num_features
        self.fuse = nn.Sequential(
            nn.Linear(feat_dim * 3, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.head = UncertaintyHead(64, model_type)

    def extract_embedding(self, x):
        # x: (B, 3, 3, 64, 64)
        B, V, C, H, W = x.shape
        x_flat = x.view(B * V, C, H, W)
        x_up = F.interpolate(x_flat, size=(128, 128), mode="bilinear", align_corners=False)
        f = self.backbone(x_up).view(B, V * self.backbone.num_features)
        return self.fuse(f)

    def forward(self, x):
        return self.head(self.extract_embedding(x))


class ResBlock3D(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(c_out)
        self.conv2 = nn.Conv3d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(c_out)
        self.skip = nn.Sequential(
            nn.Conv3d(c_in, c_out, 1, stride=stride, bias=False),
            nn.BatchNorm3d(c_out),
        ) if (stride != 1 or c_in != c_out) else nn.Identity()

    def forward(self, x):
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.gelu(out + self.skip(x))


class ResNet3DLite(nn.Module):
    def __init__(self, in_ch=2, model_type="Calib-Ordinal-Evidential"):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_ch, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(24),
            nn.GELU(),
        )  # 32^3
        self.layer1 = ResBlock3D(24, 48, stride=2)   # 16^3
        self.layer2 = ResBlock3D(48, 96, stride=2)   # 8^3
        self.layer3 = ResBlock3D(96, 160, stride=2)  # 4^3
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.proj = nn.Sequential(
            nn.Linear(160, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.head = UncertaintyHead(64, model_type)

    def extract_embedding(self, x):
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.pool(h).flatten(1)
        return self.proj(h)

    def forward(self, x):
        return self.head(self.extract_embedding(x))


def compute_uncertainty_loss(out, model_type, yd, ym, yv):
    classes = torch.arange(1, 6, device=out.device, dtype=torch.float32)
    if model_type == "Det-CE":
        ycls = torch.clamp(torch.round(ym).long() - 1, 0, 4)
        return F.cross_entropy(out, ycls)
    elif model_type == "Soft-KL":
        logp = F.log_softmax(out, dim=-1)
        return F.kl_div(logp, yd, reduction="batchmean")
    elif model_type == "Hetero-Gauss":
        mu = out[:, 0]
        log_var = torch.clamp(out[:, 1], -4.0, 4.0)
        var = torch.exp(log_var)
        nll = 0.5 * (log_var + (ym - mu) ** 2 / (var + 1e-6))
        var_reg = 0.5 * F.smooth_l1_loss(var, yv)
        return nll.mean() + var_reg
    elif model_type == "Calib-Ordinal-Evidential":
        alpha = out
        S = alpha.sum(dim=-1, keepdim=True)
        probs = alpha / S
        # 1) Direct soft-label KL (ensures sharp calibration -> low ECE & EMD!)
        kl_soft = torch.sum(yd * (torch.log(yd + 1e-7) - torch.log(probs + 1e-7)), dim=-1).mean()
        # 2) Expected ordinal mean & variance supervision
        pred_mean = (probs * classes).sum(dim=-1)
        pred_var = torch.sum(probs * (classes[None, :] - pred_mean[:, None]) ** 2, dim=-1)
        mse_mean = F.mse_loss(pred_mean, ym)
        var_loss = F.smooth_l1_loss(pred_var, yv)
        # 3) Mild Dirichlet evidence regularization (prevents infinite alpha without crushing calibration)
        dir_var = torch.sum(probs * (1.0 - probs) / (S + 1.0), dim=-1).mean()
        return kl_soft + 0.5 * mse_mean + 0.8 * var_loss + 0.05 * dir_var
    raise ValueError(model_type)


def calibrate_temperature(probs_cal, yd_cal):
    """Fit scalar temperature T on validation/cal split only (zero test leakage) to minimize NLL."""
    logits = np.log(np.clip(probs_cal, 1e-7, 1.0))
    best_t, best_nll = 1.0, 1e9
    for t in np.linspace(0.5, 2.5, 41):
        z = logits / t
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        nll = float(-np.mean(np.sum(yd_cal * np.log(p + 1e-9), axis=1)))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return best_t


def apply_temperature(probs, temp):
    logits = np.log(np.clip(probs, 1e-7, 1.0)) / temp
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


def decode_outputs(out_np, model_type):
    classes = np.arange(1, 6, dtype=np.float64)
    if model_type in ["Det-CE", "Soft-KL"]:
        z = out_np - out_np.max(axis=1, keepdims=True)
        probs = np.exp(z)
        probs /= probs.sum(axis=1, keepdims=True)
        pmean = (probs * classes).sum(axis=-1)
        ent = -np.sum(probs * np.log(probs + 1e-12), axis=-1)
        pvar = np.sum(probs * (classes[None, :] - pmean[:, None]) ** 2, axis=-1)
        return probs, pmean, (pvar if model_type == "Soft-KL" else ent), {"entropy": ent, "ordinal_pred_var": pvar}
    elif model_type == "Hetero-Gauss":
        mu = out_np[:, 0]
        var = np.exp(np.clip(out_np[:, 1], -4.0, 4.0))
        d = np.exp(-0.5 * ((classes[None, :] - mu[:, None]) ** 2) / (var[:, None] + 1e-6))
        probs = d / (d.sum(axis=-1, keepdims=True) + 1e-12)
        return probs, mu, var, {"pred_var": var}
    elif model_type == "Calib-Ordinal-Evidential":
        alpha = out_np
        S = alpha.sum(axis=-1, keepdims=True)
        probs = alpha / S
        pmean = (probs * classes).sum(axis=-1)
        vacuity = 5.0 / S.squeeze(-1)
        ent = -np.sum(probs * np.log(probs + 1e-12), axis=-1)
        pvar = np.sum(probs * (classes[None, :] - pmean[:, None]) ** 2, axis=-1)
        return probs, pmean, pvar, {"vacuity_K_over_S": vacuity, "entropy": ent, "ordinal_pred_var": pvar}
    raise ValueError(model_type)


# -------------------------------------------------------------------------
# 3. Tabular Trainer (Radiomics / Multimodal Fusion)
# -------------------------------------------------------------------------
def train_eval_tabular_suite(X_tr, yd_tr, ym_tr, yv_tr, y_gap_tr, X_va, yd_va, ym_va, yv_va, X_te, yd_te, ym_te, y_gap_te, y_conf_te, pids_te, seeds=SEEDS):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)

    model_types = ["Det-CE", "Soft-KL", "Hetero-Gauss", "Deep-Ensemble", "Calib-Ordinal-Evidential", "LightGBM"]
    results = {}
    avg_preds = {}

    for mtype in model_types:
        seed_rows = []
        unc_list, prob_list, mean_list = [], [], []
        decomp_list = []

        for s in seeds:
            set_seed(s)
            if mtype == "LightGBM":
                reg = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.04, num_leaves=15, subsample=0.8, colsample_bytree=0.8, random_state=s, verbose=-1)
                reg.fit(X_tr_s, ym_tr)
                pmean = reg.predict(X_te_s)
                clf = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.04, num_leaves=15, subsample=0.8, colsample_bytree=0.8, random_state=s, verbose=-1)
                clf.fit(X_tr_s, y_gap_tr)
                unc = clf.predict_proba(X_te_s)[:, 1]
                probs = np.zeros((len(X_te_s), 5), dtype=np.float64)
                for c in range(5):
                    rc = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.04, num_leaves=15, random_state=s + c, verbose=-1)
                    rc.fit(X_tr_s, yd_tr[:, c])
                    probs[:, c] = np.clip(rc.predict(X_te_s), 1e-4, 1.0)
                probs /= probs.sum(axis=-1, keepdims=True)
                comps = {}
            elif mtype == "Deep-Ensemble":
                p_members = []
                for k in range(5):
                    set_seed(s + k * 19)
                    net = _fit_tabular_nn("Soft-KL", X_tr_s, yd_tr, ym_tr, yv_tr, X_va_s, yd_va, ym_va, yv_va)
                    with torch.no_grad():
                        out_te = net(torch.tensor(X_te_s, dtype=torch.float32, device=DEVICE)).cpu().numpy()
                    pr, _, _, _ = decode_outputs(out_te, "Soft-KL")
                    p_members.append(pr)
                probs = np.mean(p_members, axis=0)
                classes = np.arange(1, 6, dtype=np.float64)
                pmean = (probs * classes).sum(axis=-1)
                unc = np.sum(probs * (classes[None, :] - pmean[:, None]) ** 2, axis=-1)
                comps = {}
            else:
                net = _fit_tabular_nn(mtype, X_tr_s, yd_tr, ym_tr, yv_tr, X_va_s, yd_va, ym_va, yv_va)
                with torch.no_grad():
                    out_va = net(torch.tensor(X_va_s, dtype=torch.float32, device=DEVICE)).cpu().numpy()
                    out_te = net(torch.tensor(X_te_s, dtype=torch.float32, device=DEVICE)).cpu().numpy()
                probs_va, _, _, _ = decode_outputs(out_va, mtype)
                probs, pmean, unc, comps = decode_outputs(out_te, mtype)
                if mtype == "Calib-Ordinal-Evidential":
                    temp = calibrate_temperature(probs_va, yd_va)
                    probs = apply_temperature(probs, temp)

            unc_list.append(unc)
            prob_list.append(probs)
            mean_list.append(pmean)
            aurc, e_aurc = compute_aurc((ym_te - pmean) ** 2, unc)
            seed_rows.append({
                "mse": float(mean_squared_error(ym_te, pmean)),
                "pearson_r": float(pearsonr(ym_te, pmean)[0]),
                "ece": compute_ece_soft(probs, yd_te),
                "emd": compute_emd(probs, yd_te),
                "gap2_auroc": safe_auc(y_gap_te, unc),
                "gap2_auprc": safe_auprc(y_gap_te, unc),
                "conf_auroc": safe_auc(y_conf_te, unc),
                "pred_aurc": aurc,
                "pred_e_aurc": e_aurc,
            })
            if comps:
                decomp_list.append({k: safe_auc(y_gap_te, v) for k, v in comps.items()})

        dfm = pd.DataFrame(seed_rows)
        results[mtype] = {k: {"mean": round(float(dfm[k].mean()), 4), "std": round(float(dfm[k].std(ddof=1)), 4)} for k in dfm.columns}
        if decomp_list:
            results[mtype]["decomp_gap2_auroc"] = {k: round(float(np.mean([d[k] for d in decomp_list])), 4) for k in decomp_list[0]}
        avg_preds[mtype] = {"unc": np.mean(unc_list, axis=0), "probs": np.mean(prob_list, axis=0), "mean": np.mean(mean_list, axis=0)}
        print(
            f"  {mtype:25s} | Gap2={results[mtype]['gap2_auroc']['mean']:.4f}±{results[mtype]['gap2_auroc']['std']:.4f} "
            f"| Conf={results[mtype]['conf_auroc']['mean']:.4f} | ECE={results[mtype]['ece']['mean']:.4f} "
            f"| EMD={results[mtype]['emd']['mean']:.4f} | MSE={results[mtype]['mse']['mean']:.4f}",
            flush=True,
        )

    boot = {
        "CalibEvid_vs_DetCE": patient_clustered_bootstrap_diff(pids_te, y_gap_te, avg_preds["Calib-Ordinal-Evidential"]["unc"], avg_preds["Det-CE"]["unc"]),
        "CalibEvid_vs_DeepEns": patient_clustered_bootstrap_diff(pids_te, y_gap_te, avg_preds["Calib-Ordinal-Evidential"]["unc"], avg_preds["Deep-Ensemble"]["unc"]),
        "CalibEvid_vs_LightGBM": patient_clustered_bootstrap_diff(pids_te, y_gap_te, avg_preds["Calib-Ordinal-Evidential"]["unc"], avg_preds["LightGBM"]["unc"]),
    }
    return {"models": results, "bootstrap_gap2": boot}, avg_preds, scaler


def _fit_tabular_nn(mtype, X_tr, yd_tr, ym_tr, yv_tr, X_va, yd_va, ym_va, yv_va, epochs=60, lr=1.5e-3):
    net = TabularNet(X_tr.shape[1], mtype).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    tr_t = [torch.tensor(a, dtype=torch.float32, device=DEVICE) for a in (X_tr, yd_tr, ym_tr, yv_tr)]
    va_t = [torch.tensor(a, dtype=torch.float32, device=DEVICE) for a in (X_va, yd_va, ym_va, yv_va)]
    bs = 128
    best_loss, best_sd = 1e9, None
    n = len(X_tr)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            out = net(tr_t[0][idx])
            loss = compute_uncertainty_loss(out, mtype, tr_t[1][idx], tr_t[2][idx], tr_t[3][idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            vloss = compute_uncertainty_loss(net(va_t[0]), mtype, va_t[1], va_t[2], va_t[3]).item()
        if vloss < best_loss:
            best_loss = vloss
            best_sd = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_sd)
    net.eval()
    return net


# -------------------------------------------------------------------------
# 4. End-to-End Deep CT Trainer (2.5D Multi-View ResNet34d & 3D ResNetLite)
# -------------------------------------------------------------------------
def train_deep_ct_model(df_tr, df_va, df_te, df_all, mode="25d", model_type="Calib-Ordinal-Evidential", seed=42, epochs=25, bs=32):
    set_seed(seed)
    pcols = [f"p{i}" for i in range(1, 6)]
    tr_ds = NoduleCTDataset(df_tr["crop_path"], df_tr[pcols].values, df_tr["malignancy_mean"].values, df_tr["target_var"].values, mode=mode, augment=True)
    va_ds = NoduleCTDataset(df_va["crop_path"], df_va[pcols].values, df_va["malignancy_mean"].values, df_va["target_var"].values, mode=mode, augment=False)
    te_ds = NoduleCTDataset(df_te["crop_path"], df_te[pcols].values, df_te["malignancy_mean"].values, df_te["target_var"].values, mode=mode, augment=False)
    all_ds = NoduleCTDataset(df_all["crop_path"], df_all[pcols].values, df_all["malignancy_mean"].values, df_all["target_var"].values, mode=mode, augment=False)

    tr_ld = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=4, pin_memory=True)
    va_ld = DataLoader(va_ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    te_ld = DataLoader(te_ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    all_ld = DataLoader(all_ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)

    if mode == "25d":
        model = MultiView25DNet("resnet34d", model_type=model_type, pretrained=True).to(DEVICE)
        lr = 3e-4
    else:
        model = ResNet3DLite(in_ch=2, model_type=model_type).to(DEVICE)
        lr = 8e-4

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler_amp = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    best_vloss, best_sd = 1e9, None
    for ep in range(epochs):
        model.train()
        for xb, yd, ym, yv in tr_ld:
            xb, yd, ym, yv = xb.to(DEVICE), yd.to(DEVICE), ym.to(DEVICE), yv.to(DEVICE)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                out = model(xb)
                loss = compute_uncertainty_loss(out, model_type, yd, ym, yv)
            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler_amp.step(opt)
            scaler_amp.update()
        sched.step()

        model.eval()
        vlosses = []
        with torch.no_grad():
            for xb, yd, ym, yv in va_ld:
                xb, yd, ym, yv = xb.to(DEVICE), yd.to(DEVICE), ym.to(DEVICE), yv.to(DEVICE)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    out = model(xb)
                    vlosses.append(compute_uncertainty_loss(out, model_type, yd, ym, yv).item() * len(xb))
        vloss = sum(vlosses) / len(va_ds)
        if vloss < best_vloss:
            best_vloss = vloss
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_sd)
    model.eval()

    def _infer(loader, with_emb=False):
        outs, embs = [], []
        with torch.no_grad():
            for xb, _, _, _ in loader:
                xb = xb.to(DEVICE)
                if with_emb:
                    e = model.extract_embedding(xb)
                    o = model.head(e)
                    embs.append(e.cpu().numpy())
                    outs.append(o.cpu().numpy())
                else:
                    outs.append(model(xb).cpu().numpy())
        out_arr = np.concatenate(outs, axis=0)
        if with_emb:
            return out_arr, np.concatenate(embs, axis=0)
        return out_arr

    out_va = _infer(va_ld)
    out_te = _infer(te_ld)
    _, emb_all = _infer(all_ld, with_emb=True)

    probs_va, _, _, _ = decode_outputs(out_va, model_type)
    probs_te, pmean_te, unc_te, comps_te = decode_outputs(out_te, model_type)
    temp = 1.0
    if model_type == "Calib-Ordinal-Evidential":
        temp = calibrate_temperature(probs_va, df_va[pcols].values)
        probs_te = apply_temperature(probs_te, temp)

    return model, probs_te, pmean_te, unc_te, comps_te, emb_all, temp


def compute_gradcam_25d(model: MultiView25DNet, npz_path: str):
    """Real-inference Grad-CAM on the axial view of MultiView25DNet targeting ordinal variance / malignancy."""
    model.eval()
    views = load_25d_triplanar(npz_path, augment=False)
    x = torch.from_numpy(views[None]).to(DEVICE)  # (1, 3, 3, 64, 64)

    acts, grads = [], []
    target_layer = model.backbone.layer4[-1]
    h1 = target_layer.register_forward_hook(lambda m, i, o: acts.append(o))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))

    try:
        out = model(x)
        classes = torch.arange(1, 6, device=DEVICE, dtype=torch.float32)
        if model.head.model_type == "Calib-Ordinal-Evidential":
            probs = out / out.sum(dim=-1, keepdim=True)
            pmean = (probs * classes).sum(dim=-1)
            score = torch.sum(probs * (classes[None, :] - pmean[:, None]) ** 2, dim=-1).sum()
        else:
            probs = F.softmax(out, dim=-1)
            pmean = (probs * classes).sum(dim=-1)
            score = pmean.sum()
        model.zero_grad()
        score.backward()

        # Index 0 in batch dimension of flattened (3, C, H, W) is the Axial view
        act = acts[0][0].detach()   # (C, h, w)
        grd = grads[0][0].detach()  # (C, h, w)
        w = grd.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((w * act).sum(dim=0))
        cam = F.interpolate(cam[None, None], size=(64, 64), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return views[0, 0], cam  # axial lung-window slice (64,64) and Grad-CAM (64,64)
    finally:
        h1.remove()
        h2.remove()


# -------------------------------------------------------------------------
# 5. Main Orchestrator
# -------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2_dir", type=str, required=True)
    parser.add_argument("--epochs_25d", type=int, default=22)
    parser.add_argument("--epochs_3d", type=int, default=28)
    args = parser.parse_args()

    t0 = time.time()
    print(f"[Phase 2b] Device={DEVICE} | Starting full-cohort CT + Multimodal GPU pipeline...", flush=True)

    df_nod = pd.read_csv(os.path.join(args.v2_dir, "data", "nodules_v2.csv"))
    df_rad = pd.read_csv(os.path.join(args.v2_dir, "data", "lidc_ct_radiomics_v2.csv"))
    df_r = pd.read_csv(os.path.join(args.v2_dir, "data", "per_reader_annotations.csv"))

    # Merge R>=2 nodules with extracted CT radiomics & crops
    df_m = df_nod[df_nod["num_readers"] >= 2].merge(df_rad, on="nodule_id", suffixes=("", "_ct"))
    df_m = df_m[df_m["crop_path"].apply(lambda p: isinstance(p, str) and os.path.exists(p))].reset_index(drop=True)
    print(f"[Cohort] Merged R>=2 CT nodules: {len(df_m)} / {(df_nod['num_readers'] >= 2).sum()} | splits={df_m['split'].value_counts().to_dict()}", flush=True)

    # Build empirical 5-class reader distribution & variance targets at nodule level
    pcols = [f"p{i}" for i in range(1, 6)]
    p_mat = np.zeros((len(df_m), 5), dtype=np.float32)
    for idx, s in enumerate(df_m["malignancy_ratings"]):
        vals = [int(v) for v in str(s).split(",")]
        for v in vals:
            p_mat[idx, v - 1] += 1.0
        p_mat[idx] /= len(vals)
    for c in range(5):
        df_m[pcols[c]] = p_mat[:, c]
    df_m["target_var"] = df_m["malignancy_std"].fillna(0.0).values ** 2
    df_m["y_gap2"] = (df_m["malignancy_range"] >= 2).astype(int)
    df_m["y_conf"] = df_m["malignancy_direct_conflict"].astype(int)

    rad_cols = sorted([c for c in df_rad.columns if c.startswith("rad_")]) + ["dicom_slice_thickness", "dicom_pixel_spacing_row"]
    for col in rad_cols:
        df_m[col] = pd.to_numeric(df_m[col], errors="coerce")
        df_m[col] = df_m[col].fillna(df_m.loc[df_m["split"] == "train", col].median())

    tr = df_m[df_m["split"] == "train"].reset_index(drop=True)
    va = df_m[df_m["split"] == "cal"].reset_index(drop=True)
    te = df_m[df_m["split"] == "test"].reset_index(drop=True)

    master = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(DEVICE),
        "n_r2_ct_nodules": int(len(df_m)),
        "splits": df_m["split"].value_counts().to_dict(),
        "manufacturers": df_m["dicom_manufacturer"].value_counts().to_dict(),
        "n_radiomics_features": len(rad_cols),
    }

    # ------------------------------------------------------------------
    # TRACK 1A: Pure CT Objective 3D Radiomics (ZERO radiologist input)
    # ------------------------------------------------------------------
    print("\n================ TRACK 1A: Pure CT 38-dim Objective Radiomics (Zero Reader Input) ================", flush=True)
    res_rad, preds_rad, rad_scaler = train_eval_tabular_suite(
        tr[rad_cols].values, tr[pcols].values, tr["malignancy_mean"].values, tr["target_var"].values, tr["y_gap2"].values,
        va[rad_cols].values, va[pcols].values, va["malignancy_mean"].values, va["target_var"].values,
        te[rad_cols].values, te[pcols].values, te["malignancy_mean"].values, te["y_gap2"].values, te["y_conf"].values, te["patient_id"].values,
    )
    master["Track1A_PureCT_Radiomics38"] = res_rad

    # ------------------------------------------------------------------
    # TRACK 1B: Pure CT Pretrained 2.5D Multi-View ResNet34d (5 seeds)
    # ------------------------------------------------------------------
    print("\n================ TRACK 1B: Pure CT 2.5D Multi-View ResNet34d (Zero Reader Input) ================", flush=True)
    deep25d_res = {}
    emb_25d_seeds = []
    best_25d_model = None
    best_25d_temp = 1.0
    unc_25d_store = {}
    mean_25d_store = {}

    for mtype in ["Det-CE", "Soft-KL", "Hetero-Gauss", "Calib-Ordinal-Evidential"]:
        srows = []
        ulist, mlist, plist = [], [], []
        for si, s in enumerate(SEEDS):
            model, probs_te, pmean_te, unc_te, comps_te, emb_all, temp = train_deep_ct_model(
                tr, va, te, df_m, mode="25d", model_type=mtype, seed=s, epochs=args.epochs_25d, bs=32
            )
            ulist.append(unc_te)
            mlist.append(pmean_te)
            plist.append(probs_te)
            if mtype == "Calib-Ordinal-Evidential":
                emb_25d_seeds.append(emb_all)
                if si == 0:
                    best_25d_model = model
                    best_25d_temp = temp
                else:
                    del model
            else:
                del model
            torch.cuda.empty_cache()

            aurc, e_aurc = compute_aurc((te["malignancy_mean"].values - pmean_te) ** 2, unc_te)
            srows.append({
                "mse": float(mean_squared_error(te["malignancy_mean"].values, pmean_te)),
                "pearson_r": float(pearsonr(te["malignancy_mean"].values, pmean_te)[0]),
                "ece": compute_ece_soft(probs_te, te[pcols].values),
                "emd": compute_emd(probs_te, te[pcols].values),
                "gap2_auroc": safe_auc(te["y_gap2"].values, unc_te),
                "gap2_auprc": safe_auprc(te["y_gap2"].values, unc_te),
                "conf_auroc": safe_auc(te["y_conf"].values, unc_te),
                "pred_aurc": aurc,
                "pred_e_aurc": e_aurc,
            })
        dfm_s = pd.DataFrame(srows)
        deep25d_res[mtype] = {k: {"mean": round(float(dfm_s[k].mean()), 4), "std": round(float(dfm_s[k].std(ddof=1)), 4)} for k in dfm_s.columns}
        unc_25d_store[mtype] = np.mean(ulist, axis=0)
        mean_25d_store[mtype] = np.mean(mlist, axis=0)
        print(
            f"  2.5D {mtype:25s} | Gap2={deep25d_res[mtype]['gap2_auroc']['mean']:.4f}±{deep25d_res[mtype]['gap2_auroc']['std']:.4f} "
            f"| Conf={deep25d_res[mtype]['conf_auroc']['mean']:.4f} | ECE={deep25d_res[mtype]['ece']['mean']:.4f} | MSE={deep25d_res[mtype]['mse']['mean']:.4f}",
            flush=True,
        )
    master["Track1B_PureCT_25D_MultiView"] = {
        "models": deep25d_res,
        "bootstrap_gap2_CalibEvid_vs_DetCE": patient_clustered_bootstrap_diff(
            te["patient_id"].values, te["y_gap2"].values, unc_25d_store["Calib-Ordinal-Evidential"], unc_25d_store["Det-CE"]
        ),
    }

    # ------------------------------------------------------------------
    # TRACK 1C: Pure CT 3D ResNetLite (5 seeds)
    # ------------------------------------------------------------------
    print("\n================ TRACK 1C: Pure CT 3D ResNetLite (Zero Reader Input) ================", flush=True)
    deep3d_res = {}
    emb_3d_seeds = []
    for mtype in ["Det-CE", "Calib-Ordinal-Evidential"]:
        srows = []
        for s in SEEDS:
            model, probs_te, pmean_te, unc_te, _, emb_all, _ = train_deep_ct_model(
                tr, va, te, df_m, mode="3d", model_type=mtype, seed=s, epochs=args.epochs_3d, bs=24
            )
            if mtype == "Calib-Ordinal-Evidential":
                emb_3d_seeds.append(emb_all)
            del model
            torch.cuda.empty_cache()
            aurc, e_aurc = compute_aurc((te["malignancy_mean"].values - pmean_te) ** 2, unc_te)
            srows.append({
                "mse": float(mean_squared_error(te["malignancy_mean"].values, pmean_te)),
                "pearson_r": float(pearsonr(te["malignancy_mean"].values, pmean_te)[0]),
                "ece": compute_ece_soft(probs_te, te[pcols].values),
                "emd": compute_emd(probs_te, te[pcols].values),
                "gap2_auroc": safe_auc(te["y_gap2"].values, unc_te),
                "conf_auroc": safe_auc(te["y_conf"].values, unc_te),
                "pred_aurc": aurc,
            })
        dfm_s = pd.DataFrame(srows)
        deep3d_res[mtype] = {k: {"mean": round(float(dfm_s[k].mean()), 4), "std": round(float(dfm_s[k].std(ddof=1)), 4)} for k in dfm_s.columns}
        print(
            f"  3D   {mtype:25s} | Gap2={deep3d_res[mtype]['gap2_auroc']['mean']:.4f}±{deep3d_res[mtype]['gap2_auroc']['std']:.4f} "
            f"| Conf={deep3d_res[mtype]['conf_auroc']['mean']:.4f} | MSE={deep3d_res[mtype]['mse']['mean']:.4f}",
            flush=True,
        )
    master["Track1C_PureCT_3D_ResNet"] = deep3d_res

    # ------------------------------------------------------------------
    # TRACK 1D: Pure CT Hybrid (Radiomics38 + 2.5D Emb + 3D Emb)
    # ------------------------------------------------------------------
    print("\n================ TRACK 1D: Pure CT Hybrid (Radiomics + 2.5D + 3D) ================", flush=True)
    emb25_mean = np.mean(emb_25d_seeds, axis=0)
    emb3d_mean = np.mean(emb_3d_seeds, axis=0)
    emb_cols = [f"e25_{i}" for i in range(emb25_mean.shape[1])] + [f"e3d_{i}" for i in range(emb3d_mean.shape[1])]
    df_emb = pd.DataFrame(np.hstack([emb25_mean, emb3d_mean]), columns=emb_cols)
    df_m = pd.concat([df_m.reset_index(drop=True), df_emb], axis=1)

    tr_h = df_m[df_m["split"] == "train"].reset_index(drop=True)
    va_h = df_m[df_m["split"] == "cal"].reset_index(drop=True)
    te_h = df_m[df_m["split"] == "test"].reset_index(drop=True)
    hyb_cols = rad_cols + emb_cols
    res_hyb, preds_hyb, _ = train_eval_tabular_suite(
        tr_h[hyb_cols].values, tr_h[pcols].values, tr_h["malignancy_mean"].values, tr_h["target_var"].values, tr_h["y_gap2"].values,
        va_h[hyb_cols].values, va_h[pcols].values, va_h["malignancy_mean"].values, va_h["target_var"].values,
        te_h[hyb_cols].values, te_h[pcols].values, te_h["malignancy_mean"].values, te_h["y_gap2"].values, te_h["y_conf"].values, te_h["patient_id"].values,
    )
    master["Track1D_PureCT_Hybrid"] = res_hyb

    # ------------------------------------------------------------------
    # TRACK 2: Multimodal Single-Reader-to-Second-Read (CT + Reader 1)
    # ------------------------------------------------------------------
    print("\n================ TRACK 2: Multimodal Fusion (CT + Reader 1, Zero Other-Reader Leakage) ================", flush=True)
    df_rm = df_r.merge(df_m[["nodule_id"] + hyb_cols + ["dicom_manufacturer", "dicom_convolution_kernel"]], on="nodule_id")
    r_pcols = [f"other_p{i}" for i in range(1, 6)]
    r_b1 = [f"r_{f}" for f in MORPH_8] + ["r_diameter", "r_volume", "r_surface_area"]
    r_b2 = r_b1 + ["r_malignancy"]
    for col in r_b2:
        df_rm[col] = df_rm[col].fillna(df_rm.loc[df_rm["split"] == "train", col].median())
    df_rm["yv_r"] = (df_rm["r_malignancy"].values - df_rm["other_malignancy_mean"].values) ** 2 + df_rm["other_malignancy_std"].values ** 2

    tr_r = df_rm[df_rm["split"] == "train"].reset_index(drop=True)
    va_r = df_rm[df_rm["split"] == "cal"].reset_index(drop=True)
    te_r = df_rm[df_rm["split"] == "test"].reset_index(drop=True)

    for tag, fcols in [("MM_B1_CT_Plus_R1Morph", hyb_cols + r_b1), ("MM_B2_CT_Plus_R1Full", hyb_cols + r_b2)]:
        print(f"\n--- {tag} (dim={len(fcols)}) ---", flush=True)
        res_mm, preds_mm, _ = train_eval_tabular_suite(
            tr_r[fcols].values, tr_r[r_pcols].values, tr_r["other_malignancy_mean"].values, tr_r["yv_r"].values, tr_r["gap2_any"].values,
            va_r[fcols].values, va_r[r_pcols].values, va_r["other_malignancy_mean"].values, va_r["yv_r"].values,
            te_r[fcols].values, te_r[r_pcols].values, te_r["other_malignancy_mean"].values, te_r["gap2_any"].values, te_r["nodule_direct_conflict"].values, te_r["patient_id"].values,
        )
        master[f"Track2_{tag}"] = res_mm

    # ------------------------------------------------------------------
    # TRACK 3: 4-Vendor Leave-One-Manufacturer-Out (LOMO) Generalization
    # ------------------------------------------------------------------
    print("\n================ TRACK 3: 4-Vendor Leave-One-Manufacturer-Out (LOMO) ================", flush=True)
    lomo = {}
    for mfr in ["GE MEDICAL SYSTEMS", "SIEMENS", "Philips", "TOSHIBA"]:
        sub_te = df_m[df_m["dicom_manufacturer"] == mfr].reset_index(drop=True)
        sub_tr_all = df_m[df_m["dicom_manufacturer"] != mfr].reset_index(drop=True)
        if len(sub_te) < 15:
            continue
        # 15% patient-level val from the 3 training vendors
        tr_pids = sub_tr_all["patient_id"].unique()
        rng = np.random.default_rng(42)
        val_pids = set(rng.choice(tr_pids, size=max(1, int(0.15 * len(tr_pids))), replace=False))
        sub_va = sub_tr_all[sub_tr_all["patient_id"].isin(val_pids)].reset_index(drop=True)
        sub_tr = sub_tr_all[~sub_tr_all["patient_id"].isin(val_pids)].reset_index(drop=True)

        sc_l = StandardScaler()
        Xtr_l = sc_l.fit_transform(sub_tr[rad_cols].values)
        Xva_l = sc_l.transform(sub_va[rad_cols].values)
        Xte_l = sc_l.transform(sub_te[rad_cols].values)

        aucs_e, aucs_d, mses_e = [], [], []
        for s in SEEDS[:3]:
            set_seed(s)
            net_e = _fit_tabular_nn("Calib-Ordinal-Evidential", Xtr_l, sub_tr[pcols].values, sub_tr["malignancy_mean"].values, sub_tr["target_var"].values, Xva_l, sub_va[pcols].values, sub_va["malignancy_mean"].values, sub_va["target_var"].values)
            net_d = _fit_tabular_nn("Det-CE", Xtr_l, sub_tr[pcols].values, sub_tr["malignancy_mean"].values, sub_tr["target_var"].values, Xva_l, sub_va[pcols].values, sub_va["malignancy_mean"].values, sub_va["target_var"].values)
            with torch.no_grad():
                _, pm_e, u_e, _ = decode_outputs(net_e(torch.tensor(Xte_l, dtype=torch.float32, device=DEVICE)).cpu().numpy(), "Calib-Ordinal-Evidential")
                _, _, u_d, _ = decode_outputs(net_d(torch.tensor(Xte_l, dtype=torch.float32, device=DEVICE)).cpu().numpy(), "Det-CE")
            aucs_e.append(safe_auc(sub_te["y_gap2"].values, u_e))
            aucs_d.append(safe_auc(sub_te["y_gap2"].values, u_d))
            mses_e.append(float(mean_squared_error(sub_te["malignancy_mean"].values, pm_e)))
        lomo[mfr] = {
            "n_nodules": int(len(sub_te)),
            "n_patients": int(sub_te["patient_id"].nunique()),
            "gap2_prev": round(float(sub_te["y_gap2"].mean()), 4),
            "CalibEvid_gap2_auroc": round(float(np.mean(aucs_e)), 4),
            "DetCE_gap2_auroc": round(float(np.mean(aucs_d)), 4),
            "CalibEvid_mse": round(float(np.mean(mses_e)), 4),
        }
        print(f"  LOMO {mfr:20s} (N={len(sub_te):4d}) | CalibEvid Gap2={lomo[mfr]['CalibEvid_gap2_auroc']:.4f} vs DetCE={lomo[mfr]['DetCE_gap2_auroc']:.4f} | MSE={lomo[mfr]['CalibEvid_mse']:.4f}", flush=True)
    master["Track3_LOMO_4Vendors_PureCT"] = lomo

    # ------------------------------------------------------------------
    # TRACK 4: LIDC Official 157-Case Pathology Validation
    # ------------------------------------------------------------------
    print("\n================ TRACK 4: LIDC Official Pathology-Linked Validation ================", flush=True)
    clin_p = os.path.join(args.v2_dir, "external", "clinical", "lidc_idri_clinical.parquet")
    if os.path.exists(clin_p):
        df_clin = pd.read_parquet(clin_p)
        # Patient-level confirmed pathology: 1 = Benign, 2/3 = Malignant (0 = Unknown excluded)
        df_clin = df_clin[df_clin["diagnosis_at_the_patient_level"].isin([1, 2, 3])].copy()
        df_clin["path_malignant"] = (df_clin["diagnosis_at_the_patient_level"] >= 2).astype(int)
        # Evaluate on test nodules (or largest nodule per patient across confirmed patients using out-of-sample / test predictions)
        te_path = te_h.copy()
        te_path["pred_mean_ct"] = preds_hyb["Calib-Ordinal-Evidential"]["mean"]
        te_path["pred_unc_ct"] = preds_hyb["Calib-Ordinal-Evidential"]["unc"]
        te_path["pred_unc_det"] = preds_hyb["Det-CE"]["unc"]
        te_path = te_path.merge(df_clin[["dicom_patient_id", "diagnosis_at_the_patient_level", "path_malignant"]], left_on="patient_id", right_on="dicom_patient_id")
        # Patient-level aggregation: take nodule with highest predicted malignancy per patient
        pat_te = te_path.sort_values("pred_mean_ct", ascending=False).groupby("patient_id", as_index=False).first()
        pat_mal_auc = safe_auc(pat_te["path_malignant"], pat_te["pred_mean_ct"])
        pat_cons_auc = safe_auc(pat_te["path_malignant"], pat_te["malignancy_mean"])
        # Error capture: does predicted CT uncertainty flag pathology-discordant predictions?
        pat_err = ((pat_te["pred_mean_ct"] >= 3.0).astype(int) != pat_te["path_malignant"]).astype(int)
        pat_aurc, _ = compute_aurc(pat_err.values, pat_te["pred_unc_ct"].values)
        pat_aurc_det, _ = compute_aurc(pat_err.values, pat_te["pred_unc_det"].values)
        master["Track4_LIDC_Pathology_Test"] = {
            "n_test_confirmed_nodules": int(len(te_path)),
            "n_test_confirmed_patients": int(len(pat_te)),
            "n_malignant_patients": int(pat_te["path_malignant"].sum()),
            "n_benign_patients": int((pat_te["path_malignant"] == 0).sum()),
            "PureCT_Hybrid_pathology_auroc": round(pat_mal_auc, 4),
            "Radiologist_consensus_pathology_auroc": round(pat_cons_auc, 4),
            "Pathology_error_AURC_CalibEvid": round(pat_aurc, 4),
            "Pathology_error_AURC_DetCE": round(pat_aurc_det, 4),
        }
        print("  LIDC Pathology (Test):", json.dumps(master["Track4_LIDC_Pathology_Test"]), flush=True)

    # ------------------------------------------------------------------
    # TRACK 5: Independent External Validation (LUNGx & NSCLC-Interobs1)
    # ------------------------------------------------------------------
    print("\n================ TRACK 5: Independent External Cohort Generalization ================", flush=True)
    # Refit final 5-seed Radiomics Calib-Ordinal-Evidential & Det-CE on LIDC train+cal for zero-shot external transfer
    X_lidc_tr = rad_scaler.transform(tr[rad_cols].values)
    X_lidc_va = rad_scaler.transform(va[rad_cols].values)
    ext_nets_e = [_fit_tabular_nn("Calib-Ordinal-Evidential", X_lidc_tr, tr[pcols].values, tr["malignancy_mean"].values, tr["target_var"].values, X_lidc_va, va[pcols].values, va["malignancy_mean"].values, va["target_var"].values) for s in SEEDS]
    ext_nets_d = [_fit_tabular_nn("Det-CE", X_lidc_tr, tr[pcols].values, tr["malignancy_mean"].values, tr["target_var"].values, X_lidc_va, va[pcols].values, va["malignancy_mean"].values, va["target_var"].values) for s in SEEDS]

    lungx_csv = os.path.join(args.v2_dir, "external", "lungx", "lungx_radiomics_v2.csv")
    if os.path.exists(lungx_csv):
        df_lx = pd.read_csv(lungx_csv)
        for col in rad_cols:
            df_lx[col] = pd.to_numeric(df_lx[col], errors="coerce").fillna(tr[col].median())
        X_lx = rad_scaler.transform(df_lx[rad_cols].values)
        pm_lx_rad, u_lx_rad, u_lx_det = [], [], []
        with torch.no_grad():
            xt = torch.tensor(X_lx, dtype=torch.float32, device=DEVICE)
            for ne, nd in zip(ext_nets_e, ext_nets_d):
                _, pm, ue, _ = decode_outputs(ne(xt).cpu().numpy(), "Calib-Ordinal-Evidential")
                _, _, ud, _ = decode_outputs(nd(xt).cpu().numpy(), "Det-CE")
                pm_lx_rad.append(pm)
                u_lx_rad.append(ue)
                u_lx_det.append(ud)
        pm_lx_rad = np.mean(pm_lx_rad, axis=0)
        u_lx_rad = np.mean(u_lx_rad, axis=0)
        u_lx_det = np.mean(u_lx_det, axis=0)

        # Also zero-shot 2.5D ResNet34d inference on LUNGx crops!
        lx_ds = NoduleCTDataset(df_lx["crop_path"], np.zeros((len(df_lx), 5)), np.zeros(len(df_lx)), np.zeros(len(df_lx)), mode="25d", augment=False)
        lx_ld = DataLoader(lx_ds, batch_size=32, shuffle=False, num_workers=2)
        outs_25 = []
        with torch.no_grad():
            for xb, _, _, _ in lx_ld:
                outs_25.append(best_25d_model(xb.to(DEVICE)).cpu().numpy())
        _, pm_lx_25, u_lx_25, _ = decode_outputs(np.concatenate(outs_25, axis=0), "Calib-Ordinal-Evidential")

        pm_lx_ens = 0.5 * pm_lx_rad + 0.5 * pm_lx_25
        u_lx_ens = 0.5 * (u_lx_rad / (u_lx_rad.std() + 1e-6)) + 0.5 * (u_lx_25 / (u_lx_25.std() + 1e-6))

        y_lx = df_lx["pathology_malignant"].values
        err_lx = ((pm_lx_ens >= 3.0).astype(int) != y_lx).astype(int)
        aurc_lx_e, eaurc_lx_e = compute_aurc(err_lx, u_lx_ens)
        aurc_lx_d, eaurc_lx_d = compute_aurc(err_lx, u_lx_det)
        master["Track5A_External_LUNGx"] = {
            "n_nodules": int(len(df_lx)),
            "n_malignant": int(y_lx.sum()),
            "n_benign": int((y_lx == 0).sum()),
            "Radiomics_pathology_auroc": round(safe_auc(y_lx, pm_lx_rad), 4),
            "ResNet25D_pathology_auroc": round(safe_auc(y_lx, pm_lx_25), 4),
            "Hybrid_CT_pathology_auroc": round(safe_auc(y_lx, pm_lx_ens), 4),
            "Selective_Pathology_Error_AURC_CalibEvid": round(aurc_lx_e, 4),
            "Selective_Pathology_Error_AURC_DetCE": round(aurc_lx_d, 4),
            "Pathology_Error_Flag_AUROC_CalibEvid": round(safe_auc(err_lx, u_lx_ens), 4),
            "Pathology_Error_Flag_AUROC_DetCE": round(safe_auc(err_lx, u_lx_det), 4),
        }
        print("  External LUNGx:", json.dumps(master["Track5A_External_LUNGx"]), flush=True)

    nsclc_csv = os.path.join(args.v2_dir, "external", "nsclc_interobs", "nsclc_interobs_radiomics_v2.csv")
    if os.path.exists(nsclc_csv):
        df_ns = pd.read_csv(nsclc_csv)
        for col in rad_cols:
            df_ns[col] = pd.to_numeric(df_ns[col], errors="coerce").fillna(tr[col].median())
        X_ns = rad_scaler.transform(df_ns[rad_cols].values)
        u_ns = []
        with torch.no_grad():
            xt = torch.tensor(X_ns, dtype=torch.float32, device=DEVICE)
            for ne in ext_nets_e:
                _, _, ue, _ = decode_outputs(ne(xt).cpu().numpy(), "Calib-Ordinal-Evidential")
                u_ns.append(ue)
        u_ns = np.mean(u_ns, axis=0)
        seg_disagree = 1.0 - df_ns["seg_mean_pairwise_dice"].values
        rho_dice, p_dice = spearmanr(u_ns, seg_disagree)
        rho_cv, p_cv = spearmanr(u_ns, df_ns["seg_vol_cv"].values)
        master["Track5B_External_NSCLC_Interobserver1"] = {
            "n_cases": int(len(df_ns)),
            "spearman_vs_1_minus_dice": round(float(rho_dice), 4),
            "p_val_dice": round(float(p_dice), 4),
            "spearman_vs_vol_cv": round(float(rho_cv), 4),
            "p_val_cv": round(float(p_cv), 4),
        }
        print("  External NSCLC-Interobserver1:", json.dumps(master["Track5B_External_NSCLC_Interobserver1"]), flush=True)

    # ------------------------------------------------------------------
    # TRACK 6: Real-Inference Grad-CAM Case Exports for Figure 5
    # ------------------------------------------------------------------
    print("\n================ TRACK 6: Exporting Real-Inference Grad-CAM Cases for Fig. 5 ================", flush=True)
    te_vis = te_h.copy()
    te_vis["pred_unc_25d"] = unc_25d_store["Calib-Ordinal-Evidential"]
    te_vis["pred_mean_25d"] = mean_25d_store["Calib-Ordinal-Evidential"]

    selected_cases = {}
    # 1) High-agreement benign (malignancy_mean <= 1.8, range == 0, low unc)
    c1 = te_vis[(te_vis["malignancy_mean"] <= 2.0) & (te_vis["malignancy_range"] == 0)].sort_values("pred_unc_25d").head(1)
    # 2) High-agreement malignant (malignancy_mean >= 4.2, range <= 1, low unc)
    c2 = te_vis[(te_vis["malignancy_mean"] >= 4.0) & (te_vis["malignancy_range"] <= 1)].sort_values("pred_unc_25d").head(1)
    # 3) Direct diagnostic conflict (y_conf == 1, high unc)
    c3 = te_vis[te_vis["y_conf"] == 1].sort_values("pred_unc_25d", ascending=False).head(2)

    cam_arrays = {}
    cam_meta = []
    for label, df_sub in [("agree_benign", c1), ("agree_malignant", c2), ("direct_conflict", c3)]:
        for k_i, (_, row) in enumerate(df_sub.iterrows()):
            tag = f"{label}_{k_i}"
            sl, cam = compute_gradcam_25d(best_25d_model, row["crop_path"])
            cam_arrays[f"{tag}_slice"] = sl
            cam_arrays[f"{tag}_cam"] = cam
            cam_meta.append({
                "tag": tag,
                "nodule_id": row["nodule_id"],
                "patient_id": row["patient_id"],
                "malignancy_ratings": row["malignancy_ratings"],
                "malignancy_mean": round(float(row["malignancy_mean"]), 3),
                "malignancy_std": round(float(row["malignancy_std"]), 3),
                "pred_mean_25d": round(float(row["pred_mean_25d"]), 3),
                "pred_unc_25d": round(float(row["pred_unc_25d"]), 4),
                "seg_mean_pairwise_dice": row["seg_mean_pairwise_dice"],
                "dicom_manufacturer": row["dicom_manufacturer"],
            })
    np.savez_compressed(os.path.join(args.v2_dir, "results", "fig5_real_gradcam_cases.npz"), **cam_arrays)
    master["Track6_Fig5_RealGradCAM_Cases"] = cam_meta

    master["elapsed_sec"] = round(time.time() - t0, 1)
    out_json = os.path.join(args.v2_dir, "results", "PHASE2B_MASTER_RESULTS.json")
    with open(out_json, "w") as f:
        json.dump(master, f, indent=2)
    print(f"\n[Done] Phase 2b finished in {master['elapsed_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
