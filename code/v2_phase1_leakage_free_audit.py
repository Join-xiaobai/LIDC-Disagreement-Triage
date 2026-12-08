#!/usr/bin/env python3
"""
Phase 1: Clean, Leakage-Free Multi-Rater Benchmark & Real Second-Read Triage Audit.

Fixes all P0 evaluation flaws from RH_REVIEW_2026-11-05:
1. Strict R>=2 evaluation (eliminates single-reader std=0 leakage).
2. Zero-circularity Single-Reader-to-Second-Read workflow:
   Inputs use ONLY one initial radiologist's independent assessment (morphometrics + own size/volume + scan metadata).
   Targets come strictly from the OTHER independent radiologists (unseen during initial read).
3. Verifiable classical & modern uncertainty baselines (5 random seeds each):
   - Det-CE (Softmax Entropy)
   - Soft-KL (First-order label distribution learning)
   - Hetero-Gauss (Kendall & Gal, NeurIPS 2017)
   - MC-Dropout (Gal & Ghahramani, ICML 2016)
   - Deep-Ensemble (Lakshminarayanan et al., NeurIPS 2017)
   - Evidential-Dirichlet (Sensoy et al., NeurIPS 2018; with uncertainty decomposition: Vacuity vs Entropy vs Variance)
   - HistGBDT (Strong tabular baseline)
4. Real Second-Read Triage Simulation (ZERO ground-truth cheating):
   Deferred cases are routed to a REAL second LIDC radiologist (not ground truth).
   Reports Selective Prediction Risk-Coverage / AURC and real workload-vs-conflict-capture yield.
5. Patient-clustered paired bootstrap (1,000 resamples) against BOTH Det-CE and strongest competing baseline.
"""

import os
import json
import time
import math
import argparse
import warnings
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance, pearsonr
from sklearn.metrics import roc_auc_score, average_precision_score, mean_squared_error
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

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


# -------------------------------------------------------------------------
# 1. Extract strictly per-reader dataset directly from pylidc + frozen splits
# -------------------------------------------------------------------------
def _parse_single_scan(args_tuple):
    scan_id, pid_to_split = args_tuple
    import pylidc as pl
    scan = pl.query(pl.Scan).filter(pl.Scan.id == scan_id).first()
    if scan is None:
        return [], []
    pid = scan.patient_id
    split = pid_to_split.get(pid, None)
    if split is None:
        return [], []
    suid = scan.series_instance_uid
    thick = float(scan.slice_thickness) if scan.slice_thickness else np.nan
    spacing = float(scan.pixel_spacing) if scan.pixel_spacing else np.nan

    nodule_rows = []
    reader_rows = []
    clusters = scan.cluster_annotations()
    for n_idx, nod_anns in enumerate(clusters):
        n_readers = len(nod_anns)
        nodule_id = f"{pid}_{suid[-8:]}_nod{n_idx:03d}"

        mal_all = [int(a.malignancy) for a in nod_anns]
        diam_all = [float(a.diameter) for a in nod_anns]
        vol_all = [float(a.volume) for a in nod_anns]

        if n_readers >= 2:
            pair_diffs = []
            pair_conflicts = []
            for a_i in range(n_readers):
                for b_i in range(a_i + 1, n_readers):
                    d = abs(mal_all[a_i] - mal_all[b_i])
                    pair_diffs.append(d >= 2)
                    c = (mal_all[a_i] <= 2 and mal_all[b_i] >= 4) or (mal_all[a_i] >= 4 and mal_all[b_i] <= 2)
                    pair_conflicts.append(c)
            pairwise_gap2_prob = float(np.mean(pair_diffs))
            pairwise_conflict_prob = float(np.mean(pair_conflicts))
            mal_std = float(np.std(mal_all, ddof=1))
            mal_range = int(max(mal_all) - min(mal_all))
            direct_conflict = int(min(mal_all) <= 2 and max(mal_all) >= 4)
            high_disagree = int(mal_range >= 2 or mal_std >= 0.8)
        else:
            pairwise_gap2_prob = np.nan
            pairwise_conflict_prob = np.nan
            mal_std = np.nan
            mal_range = np.nan
            direct_conflict = 0
            high_disagree = 0

        nod_rec = {
            "nodule_id": nodule_id,
            "patient_id": pid,
            "series_instance_uid": suid,
            "split": split,
            "num_readers": n_readers,
            "slice_thickness": thick,
            "pixel_spacing": spacing,
            "mean_diameter": float(np.mean(diam_all)),
            "mean_volume": float(np.mean(vol_all)),
            "malignancy_mean": float(np.mean(mal_all)),
            "malignancy_std": mal_std,
            "malignancy_range": mal_range,
            "malignancy_direct_conflict": direct_conflict,
            "malignancy_high_disagreement": high_disagree,
            "pairwise_gap2_prob": pairwise_gap2_prob,
            "pairwise_conflict_prob": pairwise_conflict_prob,
            "malignancy_ratings": ",".join(str(v) for v in mal_all),
        }
        for feat in MORPH_8:
            vals = [int(getattr(a, feat)) for a in nod_anns]
            nod_rec[f"{feat}_mean"] = float(np.mean(vals))
            nod_rec[f"{feat}_std"] = float(np.std(vals, ddof=1)) if n_readers >= 2 else np.nan
        nodule_rows.append(nod_rec)

        if n_readers >= 2:
            for r_idx, ann in enumerate(nod_anns):
                other_mals = [int(nod_anns[j].malignancy) for j in range(n_readers) if j != r_idx]
                r_mal = int(ann.malignancy)
                other_mean = float(np.mean(other_mals))
                other_std = float(np.std(other_mals, ddof=1)) if len(other_mals) >= 2 else 0.0
                gap2_frac = float(np.mean([abs(m - r_mal) >= 2 for m in other_mals]))
                gap2_any = int(any(abs(m - r_mal) >= 2 for m in other_mals))
                cross_camp_any = int(
                    (r_mal <= 2 and any(m >= 4 for m in other_mals))
                    or (r_mal >= 4 and any(m <= 2 for m in other_mals))
                )
                flip35_frac = float(np.mean([(m >= 4) != (r_mal >= 4) for m in other_mals]))

                dist = np.zeros(5, dtype=np.float32)
                for m in other_mals:
                    dist[m - 1] += 1.0
                dist /= len(other_mals)

                rec = {
                    "nodule_id": nodule_id,
                    "patient_id": pid,
                    "series_instance_uid": suid,
                    "split": split,
                    "num_readers": n_readers,
                    "reader_idx": r_idx,
                    "slice_thickness": thick,
                    "pixel_spacing": spacing,
                    "r_diameter": float(ann.diameter),
                    "r_volume": float(ann.volume),
                    "r_surface_area": float(ann.surface_area),
                    "r_malignancy": r_mal,
                    "other_malignancy_mean": other_mean,
                    "other_malignancy_std": other_std,
                    "other_malignancy_ratings": ",".join(str(m) for m in other_mals),
                    "gap2_frac": gap2_frac,
                    "gap2_any": gap2_any,
                    "cross_camp_any": cross_camp_any,
                    "flip35_frac": flip35_frac,
                    "nodule_direct_conflict": direct_conflict,
                    "nodule_high_disagree": high_disagree,
                    "nodule_mal_mean": float(np.mean(mal_all)),
                    "nodule_mal_std": mal_std,
                }
                for c_i in range(5):
                    rec[f"other_p{c_i+1}"] = float(dist[c_i])
                for feat in MORPH_8:
                    rec[f"r_{feat}"] = float(getattr(ann, feat))
                reader_rows.append(rec)
    return nodule_rows, reader_rows


def build_per_reader_dataset(metadata_csv: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    reader_csv = os.path.join(out_dir, "per_reader_annotations.csv")
    nodule_csv = os.path.join(out_dir, "nodules_v2.csv")
    if os.path.exists(reader_csv) and os.path.exists(nodule_csv) and os.path.getsize(reader_csv) > 1000:
        print(f"[Data] Reusing cached {reader_csv} and {nodule_csv}")
        return pd.read_csv(reader_csv), pd.read_csv(nodule_csv)

    import pylidc as pl
    from concurrent.futures import ProcessPoolExecutor

    df_orig = pd.read_csv(metadata_csv, usecols=["patient_id", "split"]).drop_duplicates()
    pid_to_split = dict(zip(df_orig["patient_id"].astype(str), df_orig["split"].astype(str)))
    print(f"[Data] Loaded {len(pid_to_split)} patient splits from {metadata_csv}")

    print("[Data] Extracting per-reader annotations in parallel (10 workers) from pylidc SQLite...")
    t0 = time.time()
    scan_ids = [s.id for s in pl.query(pl.Scan).all()]
    reader_rows = []
    nodule_rows = []

    with ProcessPoolExecutor(max_workers=10) as ex:
        for s_idx, (n_rows, r_rows) in enumerate(ex.map(_parse_single_scan, [(sid, pid_to_split) for sid in scan_ids])):
            nodule_rows.extend(n_rows)
            reader_rows.extend(r_rows)
            if (s_idx + 1) % 250 == 0 or (s_idx + 1) == len(scan_ids):
                print(f"  Parsed {s_idx+1}/{len(scan_ids)} scans ({time.time()-t0:.1f}s)")

    df_readers = pd.DataFrame(reader_rows).sort_values(["nodule_id", "reader_idx"]).reset_index(drop=True)
    df_nodules = pd.DataFrame(nodule_rows).sort_values(["nodule_id"]).reset_index(drop=True)
    df_readers.to_csv(reader_csv, index=False)
    df_nodules.to_csv(nodule_csv, index=False)
    print(f"[Data] Saved {len(df_nodules)} nodules and {len(df_readers)} single-reader rows in {time.time()-t0:.1f}s.")
    return df_readers, df_nodules


# -------------------------------------------------------------------------
# 2. Metrics & Patient-Clustered Paired Bootstrap
# -------------------------------------------------------------------------
def compute_ece_soft(probs: np.ndarray, true_dists: np.ndarray, n_bins: int = 10) -> float:
    conf = np.max(probs, axis=-1)
    pred = np.argmax(probs, axis=-1)
    true_p = true_dists[np.arange(len(probs)), pred]
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if np.any(mask):
            ece += np.mean(mask) * abs(np.mean(conf[mask]) - np.mean(true_p[mask]))
    return float(ece)


def compute_emd(probs: np.ndarray, true_dists: np.ndarray) -> float:
    support = np.arange(1, 6, dtype=np.float64)
    vals = [wasserstein_distance(support, support, p, q) for p, q in zip(probs, true_dists)]
    return float(np.mean(vals))


def compute_aurc(risks: np.ndarray, uncertainties: np.ndarray):
    """Area Under Risk-Coverage Curve (lower is better) & Excess-AURC."""
    order = np.argsort(uncertainties)  # ascending: most confident first
    sorted_risks = risks[order]
    n = len(sorted_risks)
    cum_risk = np.cumsum(sorted_risks) / np.arange(1, n + 1)
    aurc = float(np.mean(cum_risk))
    # Optimal oracle AURC
    oracle_risks = np.sort(risks)
    oracle_aurc = float(np.mean(np.cumsum(oracle_risks) / np.arange(1, n + 1)))
    e_aurc = float(aurc - oracle_aurc)
    return aurc, e_aurc


def safe_auc(y_true, y_score):
    if len(np.unique(y_true)) < 2:
        return np.nan
    return float(roc_auc_score(y_true, y_score))


def safe_auprc(y_true, y_score):
    if len(np.unique(y_true)) < 2:
        return np.nan
    return float(average_precision_score(y_true, y_score))


def patient_clustered_bootstrap_diff(patient_ids, y_true, score_a, score_b, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    pids = np.array(patient_ids)
    uniq_pids = np.unique(pids)
    pid_to_idx = {p: np.where(pids == p)[0] for p in uniq_pids}

    diffs = []
    vals_a = []
    vals_b = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq_pids, size=len(uniq_pids), replace=True)
        idx = np.concatenate([pid_to_idx[p] for p in sampled])
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        a = roc_auc_score(yt, score_a[idx])
        b = roc_auc_score(yt, score_b[idx])
        vals_a.append(a)
        vals_b.append(b)
        diffs.append(a - b)
    diffs = np.array(diffs)
    p_val = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    return {
        "a_mean": float(np.mean(vals_a)),
        "a_ci": [float(np.percentile(vals_a, 2.5)), float(np.percentile(vals_a, 97.5))],
        "b_mean": float(np.mean(vals_b)),
        "b_ci": [float(np.percentile(vals_b, 2.5)), float(np.percentile(vals_b, 97.5))],
        "diff_mean": float(np.mean(diffs)),
        "diff_ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "p_two_sided": p_val,
    }


# -------------------------------------------------------------------------
# 3. Clean Verifiable Neural Models
# -------------------------------------------------------------------------
class TabularBackbone(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class MultiRaterModel(nn.Module):
    def __init__(self, in_dim: int, model_type: str, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.model_type = model_type
        self.backbone = TabularBackbone(in_dim, hidden=hidden, dropout=dropout)
        if model_type in ["Det-CE", "Soft-KL", "MC-Dropout", "Evidential-Dirichlet"]:
            self.head = nn.Linear(hidden, 5)
        elif model_type == "Hetero-Gauss":
            self.head = nn.Linear(hidden, 2)  # mean, log_var
        else:
            raise ValueError(model_type)

    def forward(self, x):
        h = self.backbone(x)
        out = self.head(h)
        if self.model_type == "Evidential-Dirichlet":
            evidence = F.softplus(out)
            alpha = evidence + 1.0
            return alpha
        return out


class TabularDataset(Dataset):
    def __init__(self, X, y_dist, y_mean, y_var, has_var_mask):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y_dist = torch.tensor(y_dist, dtype=torch.float32)
        self.y_mean = torch.tensor(y_mean, dtype=torch.float32)
        self.y_var = torch.tensor(y_var, dtype=torch.float32)
        self.y_cls = torch.tensor(np.clip(np.round(y_mean).astype(int) - 1, 0, 4), dtype=torch.long)
        self.mask = torch.tensor(has_var_mask, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y_dist[idx], self.y_mean[idx], self.y_var[idx], self.y_cls[idx], self.mask[idx]


def dirichlet_kl_uniform(alpha):
    K = alpha.shape[-1]
    beta = torch.ones_like(alpha)
    S_alpha = torch.sum(alpha, dim=-1, keepdim=True)
    S_beta = torch.sum(beta, dim=-1, keepdim=True)
    lnB_alpha = torch.lgamma(S_alpha) - torch.sum(torch.lgamma(alpha), dim=-1, keepdim=True)
    lnB_beta = torch.lgamma(S_beta) - torch.sum(torch.lgamma(beta), dim=-1, keepdim=True)
    dg0 = torch.digamma(S_alpha)
    dg1 = torch.digamma(alpha)
    kl = torch.sum((alpha - beta) * (dg1 - dg0), dim=-1, keepdim=True) + lnB_alpha - lnB_beta
    return kl.squeeze(-1)


def train_single_nn(model_type, X_tr, yd_tr, ym_tr, yv_tr, m_tr, X_val, yd_val, ym_val, yv_val, m_val, seed, epochs=80, lr=1e-3):
    set_seed(seed)
    tr_ds = TabularDataset(X_tr, yd_tr, ym_tr, yv_tr, m_tr)
    val_ds = TabularDataset(X_val, yd_val, ym_val, yv_val, m_val)
    tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    dropout = 0.25 if model_type == "MC-Dropout" else 0.15
    model = MultiRaterModel(X_tr.shape[1], model_type, hidden=128, dropout=dropout).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    classes = torch.arange(1, 6, dtype=torch.float32, device=DEVICE)

    def compute_loss(out, yd, ym, yv, ycls, mask, epoch_frac):
        if model_type == "Det-CE":
            return F.cross_entropy(out, ycls)
        elif model_type in ["Soft-KL", "MC-Dropout"]:
            log_p = F.log_softmax(out, dim=-1)
            return -(yd * log_p).sum(dim=-1).mean()
        elif model_type == "Hetero-Gauss":
            mu = out[:, 0]
            log_var = torch.clamp(out[:, 1], -4.0, 4.0)
            # NLL on mean + variance regularization on observed dispersion
            nll = 0.5 * (torch.exp(-log_var) * (ym - mu) ** 2 + log_var)
            var_reg = (torch.exp(log_var) - (yv + 0.05)) ** 2 * mask
            return nll.mean() + 0.2 * var_reg.mean()
        elif model_type == "Evidential-Dirichlet":
            alpha = out
            S = torch.sum(alpha, dim=-1, keepdim=True)
            p_hat = alpha / S
            # Expected cross-entropy under Dirichlet (Sensoy 2018 Digamma NLL)
            digamma_loss = torch.sum(yd * (torch.digamma(S) - torch.digamma(alpha)), dim=-1).mean()
            # Annealing KL toward uniform Dirichlet for low-evidence regularization
            anneal = min(1.0, epoch_frac * 2.0) * 0.05
            # Predicted distribution variance on ordinal 1..5 scale + epistemic vacuity alignment
            exp_mean = torch.sum(p_hat * classes, dim=-1)
            exp_var = torch.sum(p_hat * (classes.unsqueeze(0) - exp_mean.unsqueeze(-1)) ** 2, dim=-1)
            epistemic_var = torch.sum(p_hat * (1.0 - p_hat) / (S + 1.0), dim=-1)
            kl_reg = dirichlet_kl_uniform(alpha).mean()
            var_align = ((exp_var - yv) ** 2 * mask).mean()
            return digamma_loss + anneal * kl_reg + 0.3 * var_align

    best_val = float("inf")
    best_state = None

    for ep in range(epochs):
        model.train()
        for xb, yd, ym, yv, ycls, mb in tr_loader:
            xb, yd, ym, yv, ycls, mb = xb.to(DEVICE), yd.to(DEVICE), ym.to(DEVICE), yv.to(DEVICE), ycls.to(DEVICE), mb.to(DEVICE)
            opt.zero_grad()
            out = model(xb)
            loss = compute_loss(out, yd, ym, yv, ycls, mb, (ep + 1) / epochs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yd, ym, yv, ycls, mb in val_loader:
                xb, yd, ym, yv, ycls, mb = xb.to(DEVICE), yd.to(DEVICE), ym.to(DEVICE), yv.to(DEVICE), ycls.to(DEVICE), mb.to(DEVICE)
                out = model(xb)
                val_losses.append(compute_loss(out, yd, ym, yv, ycls, mb, 1.0).item() * len(xb))
        vloss = sum(val_losses) / len(val_ds)
        if vloss < best_val:
            best_val = vloss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model


def predict_nn(model, model_type, X_te, mc_samples=25):
    model.eval()
    X_t = torch.tensor(X_te, dtype=torch.float32, device=DEVICE)
    classes = np.arange(1, 6, dtype=np.float64)

    with torch.no_grad():
        if model_type == "MC-Dropout":
            # Enable dropout during inference
            for m in model.modules():
                if isinstance(m, nn.Dropout):
                    m.train()
            probs_list = []
            for _ in range(mc_samples):
                logits = model(X_t)
                probs_list.append(F.softmax(logits, dim=-1).cpu().numpy())
            probs_arr = np.stack(probs_list, axis=0)  # (T, N, 5)
            probs = probs_arr.mean(axis=0)
            pred_mean = (probs * classes).sum(axis=-1)
            total_ent = -np.sum(probs * np.log(probs + 1e-12), axis=-1)
            exp_ent = np.mean(-np.sum(probs_arr * np.log(probs_arr + 1e-12), axis=-1), axis=0)
            mutual_info = np.maximum(total_ent - exp_ent, 0.0)
            pred_var = np.sum(probs * (classes[None, :] - pred_mean[:, None]) ** 2, axis=-1)
            return {
                "probs": probs,
                "pred_mean": pred_mean,
                "unc_main": total_ent,
                "unc_components": {"entropy": total_ent, "mutual_info": mutual_info, "pred_var": pred_var},
            }

        out = model(X_t)
        if model_type in ["Det-CE", "Soft-KL"]:
            probs = F.softmax(out, dim=-1).cpu().numpy()
            pred_mean = (probs * classes).sum(axis=-1)
            ent = -np.sum(probs * np.log(probs + 1e-12), axis=-1)
            pred_var = np.sum(probs * (classes[None, :] - pred_mean[:, None]) ** 2, axis=-1)
            return {
                "probs": probs,
                "pred_mean": pred_mean,
                "unc_main": pred_var if model_type == "Soft-KL" else ent,
                "unc_components": {"entropy": ent, "pred_var": pred_var},
            }
        elif model_type == "Hetero-Gauss":
            mu = out[:, 0].cpu().numpy()
            var = np.exp(np.clip(out[:, 1].cpu().numpy(), -4.0, 4.0))
            # Discretize Gaussian onto 1..5 for ECE/EMD comparability
            dists = np.exp(-0.5 * ((classes[None, :] - mu[:, None]) ** 2) / (var[:, None] + 1e-6))
            probs = dists / (dists.sum(axis=-1, keepdims=True) + 1e-12)
            return {
                "probs": probs,
                "pred_mean": mu,
                "unc_main": var,
                "unc_components": {"pred_var": var},
            }
        elif model_type == "Evidential-Dirichlet":
            alpha = out.cpu().numpy()
            S = alpha.sum(axis=-1, keepdims=True)
            probs = alpha / S
            pred_mean = (probs * classes).sum(axis=-1)
            vacuity = 5.0 / S.squeeze(-1)  # epistemic vacuity K / S
            ent = -np.sum(probs * np.log(probs + 1e-12), axis=-1)  # aleatoric / total predictive entropy
            pred_var = np.sum(probs * (classes[None, :] - pred_mean[:, None]) ** 2, axis=-1)  # expected ordinal variance
            dir_var = np.sum(probs * (1.0 - probs) / (S + 1.0), axis=-1)  # analytic Dirichlet variance
            return {
                "probs": probs,
                "pred_mean": pred_mean,
                "unc_main": pred_var,
                "unc_components": {
                    "vacuity_K_over_S": vacuity,
                    "entropy": ent,
                    "ordinal_pred_var": pred_var,
                    "dirichlet_analytic_var": dir_var,
                    "combined_5dirvar_plus_ent": 5.0 * dir_var + ent,
                },
            }


def train_and_predict_ensemble(X_tr, yd_tr, ym_tr, yv_tr, m_tr, X_val, yd_val, ym_val, yv_val, m_val, X_te, base_seed, n_members=5):
    classes = np.arange(1, 6, dtype=np.float64)
    probs_list = []
    for k in range(n_members):
        m = train_single_nn("Soft-KL", X_tr, yd_tr, ym_tr, yv_tr, m_tr, X_val, yd_val, ym_val, yv_val, m_val, seed=base_seed + k * 17)
        res = predict_nn(m, "Soft-KL", X_te)
        probs_list.append(res["probs"])
    probs_arr = np.stack(probs_list, axis=0)
    probs = probs_arr.mean(axis=0)
    pred_mean = (probs * classes).sum(axis=-1)
    total_ent = -np.sum(probs * np.log(probs + 1e-12), axis=-1)
    exp_ent = np.mean(-np.sum(probs_arr * np.log(probs_arr + 1e-12), axis=-1), axis=0)
    js_div = np.maximum(total_ent - exp_ent, 0.0)
    pred_var = np.sum(probs * (classes[None, :] - pred_mean[:, None]) ** 2, axis=-1)
    return {
        "probs": probs,
        "pred_mean": pred_mean,
        "unc_main": pred_var,
        "unc_components": {"entropy": total_ent, "js_divergence": js_div, "ordinal_pred_var": pred_var},
    }


def train_and_predict_gbdt(X_tr, yd_tr, ym_tr, y_bin_tr, X_te, seed):
    classes = np.arange(1, 6, dtype=np.float64)
    reg = HistGradientBoostingRegressor(max_iter=200, max_depth=5, learning_rate=0.05, random_state=seed)
    reg.fit(X_tr, ym_tr)
    pred_mean = reg.predict(X_te)

    # Direct binary classifier for disagreement/conflict probability (upper-bound tabular benchmark)
    clf = HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.05, random_state=seed)
    clf.fit(X_tr, y_bin_tr)
    prob_disagree = clf.predict_proba(X_te)[:, 1]

    # Also train 5-class probability via one-vs-rest regression on soft distribution
    probs = np.zeros((len(X_te), 5), dtype=np.float64)
    for c in range(5):
        r_c = HistGradientBoostingRegressor(max_iter=150, max_depth=4, learning_rate=0.05, random_state=seed + c)
        r_c.fit(X_tr, yd_tr[:, c])
        probs[:, c] = np.clip(r_c.predict(X_te), 1e-4, 1.0)
    probs /= probs.sum(axis=-1, keepdims=True)
    pred_var = np.sum(probs * (classes[None, :] - (probs * classes).sum(axis=-1, keepdims=True)) ** 2, axis=-1)
    return {
        "probs": probs,
        "pred_mean": pred_mean,
        "unc_main": prob_disagree,
        "unc_components": {"direct_disagree_prob": prob_disagree, "ordinal_pred_var": pred_var},
    }


# -------------------------------------------------------------------------
# 4. Real Second-Read Triage Simulation (ZERO ground-truth replacement)
# -------------------------------------------------------------------------
def simulate_real_second_read(df_test_r, unc_scores, seed=42):
    """
    On R >= 3 test nodules (so we have Reader 1, an independent real Reader 2, AND an independent
    remaining-panel reference consensus of the remaining R-2 readers!), evaluate what actually
    happens when top q% highest-uncertainty cases are routed to a REAL second radiologist.

    Also on ALL R >= 2 test nodules, measure:
    - Conflict Capture Rate at budget q%: fraction of all true major disagreements (|r2 - r1| >= 2)
      caught within the top q% deferred cases (vs Random baseline = q%).
    - Selective Prediction Risk-Coverage (AURC): MSE of Reader 1's rating vs remaining consensus
      on the retained (1 - q%) autonomous cases.
    """
    rng = np.random.default_rng(seed)
    r1_mal = df_test_r["r_malignancy"].values.astype(float)
    other_ratings_list = [[int(v) for v in str(s).split(",")] for s in df_test_r["other_malignancy_ratings"]]
    other_mean = df_test_r["other_malignancy_mean"].values.astype(float)

    # Sample one real second reader r2 from the unseen other readers (repeated 20 times for low variance)
    r2_draws = []
    rest_consensus_r3 = []
    has_r3 = df_test_r["num_readers"].values >= 3

    for trial in range(20):
        r2_t = np.zeros(len(df_test_r))
        rest_t = np.full(len(df_test_r), np.nan)
        for i, others in enumerate(other_ratings_list):
            j = rng.integers(0, len(others))
            r2_t[i] = others[j]
            if len(others) >= 2:
                rem = [others[k] for k in range(len(others)) if k != j]
                rest_t[i] = float(np.mean(rem))
        r2_draws.append(r2_t)
        rest_consensus_r3.append(rest_t)

    r2_draws = np.array(r2_draws)  # (20, N)
    rest_consensus_r3 = np.array(rest_consensus_r3)  # (20, N)

    # 1. Selective Prediction AURC: risk = squared error of Reader 1 vs unseen other readers' mean
    r1_se = (r1_mal - other_mean) ** 2
    aurc, e_aurc = compute_aurc(r1_se, unc_scores)

    # 2. Triage budget curves q in [0, 10%, 20%, 30%, 40%, 50%, 100%]
    budgets = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0]
    order_desc = np.argsort(-unc_scores)  # highest uncertainty deferred first
    n = len(df_test_r)

    # Heuristic baseline: defer indeterminate (r1 == 3) first
    indet_score = (r1_mal == 3).astype(float) + rng.normal(0, 1e-4, size=n)
    order_indet = np.argsort(-indet_score)

    budget_results = {}
    for q in budgets:
        k = int(round(q * n))
        def_mask = np.zeros(n, dtype=bool)
        if k > 0:
            def_mask[order_desc[:k]] = True

        indet_mask = np.zeros(n, dtype=bool)
        if k > 0:
            indet_mask[order_indet[:k]] = True

        # Metric A: True major disagreement (|r2 - r1| >= 2) captured by deferred set
        gap2_matrix = (np.abs(r2_draws - r1_mal[None, :]) >= 2)
        total_gap2 = np.maximum(gap2_matrix.sum(axis=1), 1)
        capture_model = float(np.mean(gap2_matrix[:, def_mask].sum(axis=1) / total_gap2)) if k > 0 else 0.0
        capture_indet = float(np.mean(gap2_matrix[:, indet_mask].sum(axis=1) / total_gap2)) if k > 0 else 0.0

        # Metric B: On R>=3 nodules, MSE against strictly unseen remaining panel (R-2 readers)
        # Autonomous cases use r1_mal; deferred cases use real double-read mean (r1 + r2) / 2
        idx3 = np.where(has_r3)[0]
        mse_model_trials = []
        mse_rand_trials = []
        mse_indet_trials = []
        severe_err_model_trials = []
        severe_err_rand_trials = []

        for t in range(20):
            ref = rest_consensus_r3[t, idx3]
            r1_3 = r1_mal[idx3]
            r2_3 = r2_draws[t, idx3]
            double_3 = 0.5 * (r1_3 + r2_3)

            m_def = def_mask[idx3]
            i_def = indet_mask[idx3]
            rand_def = np.zeros(len(idx3), dtype=bool)
            if k > 0:
                k3 = int(round(q * len(idx3)))
                if k3 > 0:
                    rand_def[rng.choice(len(idx3), size=k3, replace=False)] = True

            est_m = np.where(m_def, double_3, r1_3)
            est_r = np.where(rand_def, double_3, r1_3)
            est_i = np.where(i_def, double_3, r1_3)

            mse_model_trials.append(mean_squared_error(ref, est_m))
            mse_rand_trials.append(mean_squared_error(ref, est_r))
            mse_indet_trials.append(mean_squared_error(ref, est_i))
            severe_err_model_trials.append(np.mean(np.abs(ref - est_m) >= 1.5))
            severe_err_rand_trials.append(np.mean(np.abs(ref - est_r) >= 1.5))

        # Metric C: Retained autonomous cases error (all R>=2)
        retained_mse = float(np.mean(r1_se[~def_mask])) if np.any(~def_mask) else np.nan

        budget_results[f"{int(q*100)}%"] = {
            "conflict_capture_model": round(capture_model, 4),
            "conflict_capture_indet_rule": round(capture_indet, 4),
            "conflict_capture_random": round(q, 4),
            "r3_panel_mse_model": round(float(np.mean(mse_model_trials)), 4),
            "r3_panel_mse_random": round(float(np.mean(mse_rand_trials)), 4),
            "r3_panel_mse_indet_rule": round(float(np.mean(mse_indet_trials)), 4),
            "r3_severe_err_model": round(float(np.mean(severe_err_model_trials)), 4),
            "r3_severe_err_random": round(float(np.mean(severe_err_rand_trials)), 4),
            "retained_autonomous_mse": round(retained_mse, 4) if not np.isnan(retained_mse) else None,
        }

    return {
        "r1_selective_aurc": round(aurc, 4),
        "r1_selective_e_aurc": round(e_aurc, 4),
        "budgets": budget_results,
    }


# -------------------------------------------------------------------------
# 5. Main Benchmark Runner
# -------------------------------------------------------------------------
def run_setting(df_r: pd.DataFrame, feature_cols: list, setting_name: str):
    print(f"\n================ {setting_name} (features={len(feature_cols)}) ================")
    tr = df_r[df_r["split"] == "train"].reset_index(drop=True)
    va = df_r[df_r["split"] == "cal"].reset_index(drop=True)
    te = df_r[df_r["split"] == "test"].reset_index(drop=True)

    # Fill any NaN scan metadata with train median
    tr_X = tr[feature_cols].copy()
    va_X = va[feature_cols].copy()
    te_X = te[feature_cols].copy()
    for col in feature_cols:
        med = tr_X[col].median()
        tr_X[col] = tr_X[col].fillna(med)
        va_X[col] = va_X[col].fillna(med)
        te_X[col] = te_X[col].fillna(med)

    mu = tr_X.values.mean(axis=0)
    sd = tr_X.values.std(axis=0) + 1e-6
    X_tr = (tr_X.values - mu) / sd
    X_va = (va_X.values - mu) / sd
    X_te = (te_X.values - mu) / sd

    p_cols = [f"other_p{i}" for i in range(1, 6)]
    yd_tr, yd_va, yd_te = tr[p_cols].values, va[p_cols].values, te[p_cols].values
    ym_tr, ym_va, ym_te = tr["other_malignancy_mean"].values, va["other_malignancy_mean"].values, te["other_malignancy_mean"].values
    # Target variance: squared deviation between Reader 1 and unseen other readers (always defined for R>=2!)
    yv_tr = (tr["r_malignancy"].values - ym_tr) ** 2 + tr["other_malignancy_std"].values ** 2
    yv_va = (va["r_malignancy"].values - ym_va) ** 2 + va["other_malignancy_std"].values ** 2
    m_tr = np.ones(len(tr), dtype=np.float32)
    m_va = np.ones(len(va), dtype=np.float32)

    y_gap2_tr = tr["gap2_any"].values.astype(int)
    y_gap2_te = te["gap2_any"].values.astype(int)
    y_cross_te = te["cross_camp_any"].values.astype(int)
    y_nod_conflict_te = te["nodule_direct_conflict"].values.astype(int)
    y_nod_high_te = te["nodule_high_disagree"].values.astype(int)

    model_names = [
        "Det-CE", "Soft-KL", "Hetero-Gauss", "MC-Dropout",
        "Deep-Ensemble", "Evidential-Dirichlet", "HistGBDT"
    ]

    summary = {}
    seed_unc_store = {m: [] for m in model_names}
    seed_prob_store = {m: [] for m in model_names}
    evidential_decomp_seeds = []

    for m_name in model_names:
        seed_metrics = []
        for s in SEEDS:
            if m_name == "Deep-Ensemble":
                res = train_and_predict_ensemble(X_tr, yd_tr, ym_tr, yv_tr, m_tr, X_va, yd_va, ym_va, yv_va, m_va, X_te, base_seed=s, n_members=5)
            elif m_name == "HistGBDT":
                res = train_and_predict_gbdt(X_tr, yd_tr, ym_tr, y_gap2_tr, X_te, seed=s)
            else:
                model = train_single_nn(m_name, X_tr, yd_tr, ym_tr, yv_tr, m_tr, X_va, yd_va, ym_va, yv_va, m_va, seed=s)
                res = predict_nn(model, m_name, X_te)

            probs = res["probs"]
            pmean = res["pred_mean"]
            unc = res["unc_main"]
            seed_unc_store[m_name].append(unc)
            seed_prob_store[m_name].append(probs)

            # Evaluate primary metrics
            mse = float(mean_squared_error(ym_te, pmean))
            r_val = float(pearsonr(ym_te, pmean)[0])
            ece = compute_ece_soft(probs, yd_te)
            emd = compute_emd(probs, yd_te)
            auc_gap2 = safe_auc(y_gap2_te, unc)
            auprc_gap2 = safe_auprc(y_gap2_te, unc)
            auc_cross = safe_auc(y_cross_te, unc)
            auc_nod_conf = safe_auc(y_nod_conflict_te, unc)
            auc_nod_high = safe_auc(y_nod_high_te, unc)
            aurc, e_aurc = compute_aurc((ym_te - pmean) ** 2, unc)

            # Also evaluate stratified by reader count R=2, R=3, R=4
            strat = {}
            for r_cnt in [2, 3, 4]:
                rmask = te["num_readers"].values == r_cnt
                strat[f"R{r_cnt}_gap2_auc"] = safe_auc(y_gap2_te[rmask], unc[rmask])
                strat[f"R{r_cnt}_conf_auc"] = safe_auc(y_nod_conflict_te[rmask], unc[rmask])

            seed_metrics.append({
                "mse": mse, "pearson_r": r_val, "ece": ece, "emd": emd,
                "gap2_auroc": auc_gap2, "gap2_auprc": auprc_gap2,
                "cross_camp_auroc": auc_cross,
                "nodule_conflict_auroc": auc_nod_conf,
                "nodule_high_disagree_auroc": auc_nod_high,
                "pred_aurc": aurc, "pred_e_aurc": e_aurc,
                **strat,
            })

            if m_name == "Evidential-Dirichlet":
                decomp = {}
                for comp_k, comp_v in res["unc_components"].items():
                    decomp[comp_k] = {
                        "gap2_auroc": safe_auc(y_gap2_te, comp_v),
                        "nodule_conflict_auroc": safe_auc(y_nod_conflict_te, comp_v),
                        "nodule_high_disagree_auroc": safe_auc(y_nod_high_te, comp_v),
                    }
                evidential_decomp_seeds.append(decomp)

        df_m = pd.DataFrame(seed_metrics)
        summary[m_name] = {
            k: {"mean": round(float(df_m[k].mean()), 4), "std": round(float(df_m[k].std(ddof=1)), 4)}
            for k in df_m.columns
        }
        print(
            f"  {m_name:22s} | Gap2 AUROC: {summary[m_name]['gap2_auroc']['mean']:.4f}±{summary[m_name]['gap2_auroc']['std']:.4f} "
            f"| Conf AUROC: {summary[m_name]['nodule_conflict_auroc']['mean']:.4f}±{summary[m_name]['nodule_conflict_auroc']['std']:.4f} "
            f"| ECE: {summary[m_name]['ece']['mean']:.4f} | EMD: {summary[m_name]['emd']['mean']:.4f} | MSE: {summary[m_name]['mse']['mean']:.4f}"
        )

    # Uncertainty decomposition summary for Evidential-Dirichlet
    evidential_decomp = {}
    for comp_k in evidential_decomp_seeds[0].keys():
        evidential_decomp[comp_k] = {
            metric: round(float(np.mean([d[comp_k][metric] for d in evidential_decomp_seeds])), 4)
            for metric in ["gap2_auroc", "nodule_conflict_auroc", "nodule_high_disagree_auroc"]
        }

    # Patient-clustered paired bootstrap using seed-averaged uncertainty scores
    avg_unc = {m: np.mean(seed_unc_store[m], axis=0) for m in model_names}
    pids_te = te["patient_id"].values
    boot_pairs = {}
    for target_name, y_vec in [("gap2_any", y_gap2_te), ("nodule_direct_conflict", y_nod_conflict_te)]:
        boot_pairs[target_name] = {
            "Evidential_vs_DetCE": patient_clustered_bootstrap_diff(pids_te, y_vec, avg_unc["Evidential-Dirichlet"], avg_unc["Det-CE"]),
            "Evidential_vs_SoftKL": patient_clustered_bootstrap_diff(pids_te, y_vec, avg_unc["Evidential-Dirichlet"], avg_unc["Soft-KL"]),
            "Evidential_vs_HeteroGauss": patient_clustered_bootstrap_diff(pids_te, y_vec, avg_unc["Evidential-Dirichlet"], avg_unc["Hetero-Gauss"]),
            "Evidential_vs_DeepEnsemble": patient_clustered_bootstrap_diff(pids_te, y_vec, avg_unc["Evidential-Dirichlet"], avg_unc["Deep-Ensemble"]),
            "HistGBDT_vs_Evidential": patient_clustered_bootstrap_diff(pids_te, y_vec, avg_unc["HistGBDT"], avg_unc["Evidential-Dirichlet"]),
        }

    # Real Second-Read Triage simulation
    triage_sim = {}
    for m_name in ["Det-CE", "Soft-KL", "Deep-Ensemble", "Evidential-Dirichlet", "HistGBDT"]:
        triage_sim[m_name] = simulate_real_second_read(te, avg_unc[m_name])

    return {
        "n_train_rows": int(len(tr)),
        "n_cal_rows": int(len(va)),
        "n_test_rows": int(len(te)),
        "n_test_nodules": int(te["nodule_id"].nunique()),
        "n_test_patients": int(te["patient_id"].nunique()),
        "test_gap2_prevalence": round(float(y_gap2_te.mean()), 4),
        "test_nodule_conflict_prevalence": round(float(y_nod_conflict_te.mean()), 4),
        "models": summary,
        "evidential_uncertainty_decomposition": evidential_decomp,
        "patient_clustered_bootstrap": boot_pairs,
        "real_second_read_triage": triage_sim,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata_csv", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    t0 = time.time()
    df_readers, df_nodules = build_per_reader_dataset(args.metadata_csv, os.path.join(args.out_dir, "data"))

    # Quick cohort audit stats
    te_nod = df_nodules[df_nodules["split"] == "test"]
    te_r2 = te_nod[te_nod["num_readers"] >= 2]
    cohort_stats = {
        "total_nodules": int(len(df_nodules)),
        "total_r1_detection_disagreement": int((df_nodules["num_readers"] == 1).sum()),
        "total_r2_plus": int((df_nodules["num_readers"] >= 2).sum()),
        "test_total_nodules": int(len(te_nod)),
        "test_r1_nodules": int((te_nod["num_readers"] == 1).sum()),
        "test_r2_plus_nodules": int(len(te_r2)),
        "test_r2_plus_direct_conflicts": int(te_r2["malignancy_direct_conflict"].sum()),
        "test_r3_plus_nodules": int((te_nod["num_readers"] >= 3).sum()),
        "test_r2_reader_counts": {str(k): int(v) for k, v in te_r2["num_readers"].value_counts().sort_index().items()},
        "conflict_rate_by_R": {
            str(r): round(float(df_nodules[df_nodules["num_readers"] == r]["malignancy_direct_conflict"].mean()), 4)
            for r in [2, 3, 4]
        },
        "pairwise_conflict_prob_by_R": {
            str(r): round(float(df_nodules[df_nodules["num_readers"] == r]["pairwise_conflict_prob"].mean()), 4)
            for r in [2, 3, 4]
        },
        "pairwise_gap2_prob_by_R": {
            str(r): round(float(df_nodules[df_nodules["num_readers"] == r]["pairwise_gap2_prob"].mean()), 4)
            for r in [2, 3, 4]
        },
    }
    print("[Cohort Stats]", json.dumps(cohort_stats, indent=2))

    # Setting 1: Single Initial Reader Morphometrics ONLY (no r_malignancy, ZERO other-reader info)
    feat_b1 = [f"r_{f}" for f in MORPH_8] + ["r_diameter", "r_volume", "r_surface_area", "slice_thickness", "pixel_spacing"]
    res_b1 = run_setting(df_readers, feat_b1, "Setting_B1_SingleReader_MorphOnly")

    # Setting 2: Single Initial Reader Full Structured Report (includes Reader 1's own malignancy, ZERO other-reader info)
    feat_b2 = feat_b1 + ["r_malignancy"]
    res_b2 = run_setting(df_readers, feat_b2, "Setting_B2_SingleReader_FullReport")

    out_json = os.path.join(args.out_dir, "PHASE1_LEAKAGE_FREE_RESULTS.json")
    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "device": str(DEVICE),
        "seeds": SEEDS,
        "cohort_stats": cohort_stats,
        "Setting_B1_SingleReader_MorphOnly": res_b1,
        "Setting_B2_SingleReader_FullReport": res_b2,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Done] Saved Phase 1 results to {out_json} in {payload['elapsed_sec']}s")


if __name__ == "__main__":
    main()
