#!/usr/bin/env python3
"""
Phase 2c: Clean Zero-Overfitting Multimodal Fusion, Unconstrained Ordinal-Var-KL Ablation,
Late-Ensemble Pure CT, Full 4-Vendor LOMO + Protocol Shift, 130-Patient 5-Fold Pathology
Validation, Strong-Model External Validation (LUNGx & NSCLC), and Soft-KL 2.5D Grad-CAM.

Runs in ~5-8 minutes on RTX 2080 Ti using the 100% extracted Phase 2a crops & radiomics.
"""

import os
import gc
import sys
import json
import time
import math
import argparse
import warnings
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance, pearsonr, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v2_phase2b_full_gpu_pipeline import (
    SEEDS, DEVICE, MORPH_8,
    set_seed, safe_auc, safe_auprc, compute_ece_soft, compute_emd, compute_aurc,
    patient_clustered_bootstrap_diff,
    NoduleCTDataset, MultiView25DNet, ResNet3DLite, TabularNet,
    calibrate_temperature, apply_temperature, load_25d_triplanar,
)

warnings.filterwarnings("ignore")


# -------------------------------------------------------------------------
# 1. Unconstrained Ordinal-Var-KL Loss & Unified Decoding
# -------------------------------------------------------------------------
def compute_loss_v2(out, model_type, yd, ym, yv):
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
        return (0.5 * (log_var + (ym - mu) ** 2 / (var + 1e-6))).mean() + 0.5 * F.smooth_l1_loss(var, yv)
    elif model_type == "Ordinal-Var-KL":
        # Unconstrained Softmax (NO alpha>=1 uniform probability floor!) + Soft-KL + explicit ordinal variance alignment
        logp = F.log_softmax(out, dim=-1)
        probs = torch.exp(logp)
        kl = F.kl_div(logp, yd, reduction="batchmean")
        pred_mean = (probs * classes).sum(dim=-1)
        pred_var = torch.sum(probs * (classes[None, :] - pred_mean[:, None]) ** 2, dim=-1)
        mse_m = F.mse_loss(pred_mean, ym)
        var_l = F.smooth_l1_loss(pred_var, yv)
        return kl + 0.35 * mse_m + 0.65 * var_l
    raise ValueError(model_type)


def decode_v2(out_np, model_type):
    classes = np.arange(1, 6, dtype=np.float64)
    if model_type in ["Det-CE", "Soft-KL", "Ordinal-Var-KL"]:
        z = out_np - out_np.max(axis=1, keepdims=True)
        probs = np.exp(z)
        probs /= probs.sum(axis=1, keepdims=True)
        pmean = (probs * classes).sum(axis=-1)
        ent = -np.sum(probs * np.log(probs + 1e-12), axis=-1)
        pvar = np.sum(probs * (classes[None, :] - pmean[:, None]) ** 2, axis=-1)
        unc = ent if model_type == "Det-CE" else pvar
        return probs, pmean, unc
    elif model_type == "Hetero-Gauss":
        mu = out_np[:, 0]
        var = np.exp(np.clip(out_np[:, 1], -4.0, 4.0))
        d = np.exp(-0.5 * ((classes[None, :] - mu[:, None]) ** 2) / (var[:, None] + 1e-6))
        probs = d / (d.sum(axis=-1, keepdims=True) + 1e-12)
        return probs, mu, var
    raise ValueError(model_type)


def fit_tab_v2(mtype, X_tr, yd_tr, ym_tr, yv_tr, X_va, yd_va, ym_va, yv_va, epochs=70, lr=1.5e-3):
    net_type = "Hetero-Gauss" if mtype == "Hetero-Gauss" else "Soft-KL"
    net = TabularNet(X_tr.shape[1], net_type).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    tr_t = [torch.tensor(a, dtype=torch.float32, device=DEVICE) for a in (X_tr, yd_tr, ym_tr, yv_tr)]
    va_t = [torch.tensor(a, dtype=torch.float32, device=DEVICE) for a in (X_va, yd_va, ym_va, yv_va)]
    bs, n = 128, len(X_tr)
    best_v, best_sd = 1e9, None
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            loss = compute_loss_v2(net(tr_t[0][idx]), mtype, tr_t[1][idx], tr_t[2][idx], tr_t[3][idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            vl = compute_loss_v2(net(va_t[0]), mtype, va_t[1], va_t[2], va_t[3]).item()
        if vl < best_v:
            best_v = vl
            best_sd = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_sd)
    net.eval()
    return net


def run_tabular_suite_v2(
    X_tr, yd_tr, ym_tr, yv_tr, y_gap_tr,
    X_va, yd_va, ym_va, yv_va,
    X_te, yd_te, ym_te, y_gap_te, y_conf_te, pids_te,
    seeds=SEEDS,
):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)
    classes = np.arange(1, 6, dtype=np.float64)

    mtypes = ["Det-CE", "Soft-KL", "Hetero-Gauss", "Deep-Ensemble", "Ordinal-Var-KL", "LightGBM"]
    summary = {}
    avg_te = {}
    avg_va = {}

    for mtype in mtypes:
        rows = []
        u_te_l, p_te_l, m_te_l = [], [], []
        u_va_l, p_va_l, m_va_l = [], [], []

        for s in seeds:
            set_seed(s)
            if mtype == "LightGBM":
                reg = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.04, num_leaves=15, subsample=0.8, colsample_bytree=0.8, random_state=s, verbose=-1)
                reg.fit(X_tr_s, ym_tr)
                pm_va, pm_te = reg.predict(X_va_s), reg.predict(X_te_s)
                clf = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.04, num_leaves=15, subsample=0.8, colsample_bytree=0.8, random_state=s, verbose=-1)
                clf.fit(X_tr_s, y_gap_tr)
                u_va, u_te = clf.predict_proba(X_va_s)[:, 1], clf.predict_proba(X_te_s)[:, 1]
                pr_va = np.zeros((len(X_va_s), 5))
                pr_te = np.zeros((len(X_te_s), 5))
                for c in range(5):
                    rc = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.04, num_leaves=15, random_state=s + c, verbose=-1)
                    rc.fit(X_tr_s, yd_tr[:, c])
                    pr_va[:, c] = np.clip(rc.predict(X_va_s), 1e-4, 1.0)
                    pr_te[:, c] = np.clip(rc.predict(X_te_s), 1e-4, 1.0)
                pr_va /= pr_va.sum(axis=-1, keepdims=True)
                pr_te /= pr_te.sum(axis=-1, keepdims=True)
            elif mtype == "Deep-Ensemble":
                p_va_m, p_te_m = [], []
                for k in range(5):
                    set_seed(s + k * 23)
                    net = fit_tab_v2("Ordinal-Var-KL", X_tr_s, yd_tr, ym_tr, yv_tr, X_va_s, yd_va, ym_va, yv_va)
                    with torch.no_grad():
                        pv, _, _ = decode_v2(net(torch.tensor(X_va_s, dtype=torch.float32, device=DEVICE)).cpu().numpy(), "Ordinal-Var-KL")
                        pt, _, _ = decode_v2(net(torch.tensor(X_te_s, dtype=torch.float32, device=DEVICE)).cpu().numpy(), "Ordinal-Var-KL")
                    p_va_m.append(pv)
                    p_te_m.append(pt)
                pr_va = np.mean(p_va_m, axis=0)
                pr_te = np.mean(p_te_m, axis=0)
                pm_va = (pr_va * classes).sum(axis=-1)
                pm_te = (pr_te * classes).sum(axis=-1)
                u_va = np.sum(pr_va * (classes[None, :] - pm_va[:, None]) ** 2, axis=-1)
                u_te = np.sum(pr_te * (classes[None, :] - pm_te[:, None]) ** 2, axis=-1)
            else:
                net = fit_tab_v2(mtype, X_tr_s, yd_tr, ym_tr, yv_tr, X_va_s, yd_va, ym_va, yv_va)
                with torch.no_grad():
                    pr_va, pm_va, u_va = decode_v2(net(torch.tensor(X_va_s, dtype=torch.float32, device=DEVICE)).cpu().numpy(), mtype)
                    pr_te, pm_te, u_te = decode_v2(net(torch.tensor(X_te_s, dtype=torch.float32, device=DEVICE)).cpu().numpy(), mtype)
                if mtype == "Ordinal-Var-KL":
                    temp = calibrate_temperature(pr_va, yd_va)
                    pr_te = apply_temperature(pr_te, temp)

            u_te_l.append(u_te); p_te_l.append(pr_te); m_te_l.append(pm_te)
            u_va_l.append(u_va); p_va_l.append(pr_va); m_va_l.append(pm_va)
            aurc, e_aurc = compute_aurc((ym_te - pm_te) ** 2, u_te)
            rows.append({
                "mse": float(mean_squared_error(ym_te, pm_te)),
                "pearson_r": float(pearsonr(ym_te, pm_te)[0]),
                "ece": compute_ece_soft(pr_te, yd_te),
                "emd": compute_emd(pr_te, yd_te),
                "gap2_auroc": safe_auc(y_gap_te, u_te),
                "gap2_auprc": safe_auprc(y_gap_te, u_te),
                "conf_auroc": safe_auc(y_conf_te, u_te),
                "pred_aurc": aurc,
                "pred_e_aurc": e_aurc,
            })

        dfm = pd.DataFrame(rows)
        summary[mtype] = {k: {"mean": round(float(dfm[k].mean()), 4), "std": round(float(dfm[k].std(ddof=1)), 4)} for k in dfm.columns}
        avg_te[mtype] = {"unc": np.mean(u_te_l, axis=0), "probs": np.mean(p_te_l, axis=0), "mean": np.mean(m_te_l, axis=0)}
        avg_va[mtype] = {"unc": np.mean(u_va_l, axis=0), "probs": np.mean(p_va_l, axis=0), "mean": np.mean(m_va_l, axis=0)}
        print(
            f"  {mtype:18s} | Gap2={summary[mtype]['gap2_auroc']['mean']:.4f}±{summary[mtype]['gap2_auroc']['std']:.4f} "
            f"| Conf={summary[mtype]['conf_auroc']['mean']:.4f} | ECE={summary[mtype]['ece']['mean']:.4f} "
            f"| EMD={summary[mtype]['emd']['mean']:.4f} | MSE={summary[mtype]['mse']['mean']:.4f}",
            flush=True,
        )

    boot = {
        "OrdVarKL_vs_DetCE": patient_clustered_bootstrap_diff(pids_te, y_gap_te, avg_te["Ordinal-Var-KL"]["unc"], avg_te["Det-CE"]["unc"]),
        "DeepEns_vs_DetCE": patient_clustered_bootstrap_diff(pids_te, y_gap_te, avg_te["Deep-Ensemble"]["unc"], avg_te["Det-CE"]["unc"]),
        "DeepEns_vs_SoftKL": patient_clustered_bootstrap_diff(pids_te, y_gap_te, avg_te["Deep-Ensemble"]["unc"], avg_te["Soft-KL"]["unc"]),
        "DeepEns_vs_LightGBM": patient_clustered_bootstrap_diff(pids_te, y_gap_te, avg_te["Deep-Ensemble"]["unc"], avg_te["LightGBM"]["unc"]),
    }
    return {"models": summary, "bootstrap_gap2": boot}, avg_va, avg_te, scaler


def simulate_real_second_read_fast(df_test_r, unc_scores, seed=42):
    rng = np.random.default_rng(seed)
    r1_mal = df_test_r["r_malignancy"].values.astype(float)
    other_lists = [[int(v) for v in str(s).split(",")] for s in df_test_r["other_malignancy_ratings"]]
    other_mean = df_test_r["other_malignancy_mean"].values.astype(float)
    has_r3 = df_test_r["num_readers"].values >= 3

    r2_draws, rest_r3 = [], []
    for _ in range(20):
        r2_t = np.zeros(len(df_test_r))
        rest_t = np.full(len(df_test_r), np.nan)
        for i, others in enumerate(other_lists):
            j = rng.integers(0, len(others))
            r2_t[i] = others[j]
            if len(others) >= 2:
                rest_t[i] = float(np.mean([others[k] for k in range(len(others)) if k != j]))
        r2_draws.append(r2_t)
        rest_r3.append(rest_t)
    r2_draws = np.array(r2_draws)
    rest_r3 = np.array(rest_r3)

    r1_se = (r1_mal - other_mean) ** 2
    aurc, e_aurc = compute_aurc(r1_se, unc_scores)
    n = len(df_test_r)
    order_desc = np.argsort(-unc_scores)
    indet_order = np.argsort(-((r1_mal == 3).astype(float) + rng.normal(0, 1e-4, size=n)))
    idx3 = np.where(has_r3)[0]

    budgets = {}
    for q in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        k = int(round(q * n))
        dmask = np.zeros(n, dtype=bool)
        imask = np.zeros(n, dtype=bool)
        if k > 0:
            dmask[order_desc[:k]] = True
            imask[indet_order[:k]] = True
        gap2_mat = np.abs(r2_draws - r1_mal[None, :]) >= 2
        tot = np.maximum(gap2_mat.sum(axis=1), 1)
        cap_m = float(np.mean(gap2_mat[:, dmask].sum(axis=1) / tot)) if k > 0 else 0.0
        cap_i = float(np.mean(gap2_mat[:, imask].sum(axis=1) / tot)) if k > 0 else 0.0

        mse_m, mse_r = [], []
        for t in range(20):
            ref = rest_r3[t, idx3]
            r1_3, r2_3 = r1_mal[idx3], r2_draws[t, idx3]
            dbl = 0.5 * (r1_3 + r2_3)
            rmask = np.zeros(len(idx3), dtype=bool)
            k3 = int(round(q * len(idx3)))
            if k3 > 0:
                rmask[rng.choice(len(idx3), size=k3, replace=False)] = True
            mse_m.append(mean_squared_error(ref, np.where(dmask[idx3], dbl, r1_3)))
            mse_r.append(mean_squared_error(ref, np.where(rmask, dbl, r1_3)))
        budgets[f"{int(q*100)}%"] = {
            "conflict_capture_model": round(cap_m, 4),
            "conflict_capture_indet_rule": round(cap_i, 4),
            "r3_panel_mse_model": round(float(np.mean(mse_m)), 4),
            "r3_panel_mse_random": round(float(np.mean(mse_r)), 4),
        }
    return {"r1_selective_aurc": round(aurc, 4), "r1_selective_e_aurc": round(e_aurc, 4), "budgets": budgets}


def train_deep_softkl(df_tr, df_va, df_te, extra_dfs, mode="25d", seed=42, epochs=22, bs=32):
    set_seed(seed)
    pcols = [f"p{i}" for i in range(1, 6)]
    tr_ds = NoduleCTDataset(df_tr["crop_path"], df_tr[pcols].values, df_tr["malignancy_mean"].values, df_tr["target_var"].values, mode=mode, augment=True)
    va_ds = NoduleCTDataset(df_va["crop_path"], df_va[pcols].values, df_va["malignancy_mean"].values, df_va["target_var"].values, mode=mode, augment=False)
    te_ds = NoduleCTDataset(df_te["crop_path"], df_te[pcols].values, df_te["malignancy_mean"].values, df_te["target_var"].values, mode=mode, augment=False)

    tr_ld = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=4, pin_memory=True)
    va_ld = DataLoader(va_ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    te_ld = DataLoader(te_ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)

    model = MultiView25DNet("resnet34d", model_type="Soft-KL", pretrained=True).to(DEVICE) if mode == "25d" else ResNet3DLite(in_ch=2, model_type="Soft-KL").to(DEVICE)
    lr = 3e-4 if mode == "25d" else 8e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    amp_sc = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    best_vl, best_sd = 1e9, None
    for _ in range(epochs):
        model.train()
        for xb, yd, ym, yv in tr_ld:
            xb, yd, ym, yv = xb.to(DEVICE), yd.to(DEVICE), ym.to(DEVICE), yv.to(DEVICE)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                loss = compute_loss_v2(model(xb), "Soft-KL", yd, ym, yv)
            amp_sc.scale(loss).backward()
            amp_sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            amp_sc.step(opt)
            amp_sc.update()
        sched.step()
        model.eval()
        vls = []
        with torch.no_grad():
            for xb, yd, ym, yv in va_ld:
                xb, yd, ym, yv = xb.to(DEVICE), yd.to(DEVICE), ym.to(DEVICE), yv.to(DEVICE)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    vls.append(compute_loss_v2(model(xb), "Soft-KL", yd, ym, yv).item() * len(xb))
        vl = sum(vls) / len(va_ds)
        if vl < best_vl:
            best_vl = vl
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_sd)
    model.eval()

    def _pred_loader(ld):
        outs = []
        with torch.no_grad():
            for xb, _, _, _ in ld:
                outs.append(model(xb.to(DEVICE)).cpu().numpy())
        return decode_v2(np.concatenate(outs, axis=0), "Soft-KL")

    va_out = _pred_loader(va_ld)
    te_out = _pred_loader(te_ld)
    ext_outs = {}
    for ename, edf in extra_dfs.items():
        eds = NoduleCTDataset(edf["crop_path"], np.zeros((len(edf), 5)), np.zeros(len(edf)), np.zeros(len(edf)), mode=mode, augment=False)
        ext_outs[ename] = _pred_loader(DataLoader(eds, batch_size=bs, shuffle=False, num_workers=2))
    return model, va_out, te_out, ext_outs


def compute_gradcam_softkl_25d(model: MultiView25DNet, npz_path: str):
    model.eval()
    views = load_25d_triplanar(npz_path, augment=False)
    x = torch.from_numpy(views[None]).to(DEVICE)
    acts, grads = [], []
    layer = model.backbone.layer4[-1]
    h1 = layer.register_forward_hook(lambda m, i, o: acts.append(o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
    try:
        out = model(x)
        probs = F.softmax(out, dim=-1)
        classes = torch.arange(1, 6, device=DEVICE, dtype=torch.float32)
        pmean = (probs * classes).sum(dim=-1)
        pvar = torch.sum(probs * (classes[None, :] - pmean[:, None]) ** 2, dim=-1).sum()
        model.zero_grad()
        pvar.backward()
        act, grd = acts[0][0].detach(), grads[0][0].detach()
        w = grd.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((w * act).sum(dim=0))
        cam = F.interpolate(cam[None, None], size=(64, 64), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return views[0, 0], cam
    finally:
        h1.remove()
        h2.remove()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2_dir", type=str, required=True)
    args = parser.parse_args()

    t0 = time.time()
    print(f"[Phase 2c] Clean Polish Pipeline on {DEVICE}...", flush=True)

    df_nod = pd.read_csv(os.path.join(args.v2_dir, "data", "nodules_v2.csv"))
    df_rad = pd.read_csv(os.path.join(args.v2_dir, "data", "lidc_ct_radiomics_v2.csv"))
    df_r = pd.read_csv(os.path.join(args.v2_dir, "data", "per_reader_annotations.csv"))

    df_m = df_nod[df_nod["num_readers"] >= 2].merge(df_rad, on="nodule_id", suffixes=("", "_ct")).reset_index(drop=True)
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

    df_lx = pd.read_csv(os.path.join(args.v2_dir, "external", "lungx", "lungx_radiomics_v2.csv"))
    df_ns = pd.read_csv(os.path.join(args.v2_dir, "external", "nsclc_interobs", "nsclc_interobs_radiomics_v2.csv"))
    for df_e in (df_lx, df_ns):
        for col in rad_cols:
            df_e[col] = pd.to_numeric(df_e[col], errors="coerce").fillna(tr[col].median())

    out = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "device": str(DEVICE)}

    # =====================================================================
    # MODULE 1: Pure CT Radiomics (Unconstrained Ordinal-Var-KL & Deep-Ens)
    # =====================================================================
    print("\n================ MODULE 1: Pure CT Radiomics-38 (Unconstrained Ordinal-Var-KL) ================", flush=True)
    res_rad, va_rad, te_rad, rad_sc = run_tabular_suite_v2(
        tr[rad_cols].values, tr[pcols].values, tr["malignancy_mean"].values, tr["target_var"].values, tr["y_gap2"].values,
        va[rad_cols].values, va[pcols].values, va["malignancy_mean"].values, va["target_var"].values,
        te[rad_cols].values, te[pcols].values, te["malignancy_mean"].values, te["y_gap2"].values, te["y_conf"].values, te["patient_id"].values,
    )
    out["Module1_PureCT_Radiomics38_Clean"] = res_rad

    # =====================================================================
    # MODULE 2: Pure CT 2.5D & 3D Soft-KL (3 seeds) + Clean Late Ensemble
    # =====================================================================
    print("\n================ MODULE 2: Pure CT 2.5D + 3D Soft-KL & Cal-Weighted Late Ensemble ================", flush=True)
    extra_dfs = {"lungx": df_lx, "nsclc": df_ns}
    va_25_p, te_25_p, lx_25_p, ns_25_p = [], [], [], []
    va_3d_p, te_3d_p, lx_3d_p, ns_3d_p = [], [], [], []
    best_25_model = None
    classes = np.arange(1, 6, dtype=np.float64)

    for si, s in enumerate(SEEDS[:3]):
        m25, va25, te25, ex25 = train_deep_softkl(tr, va, te, extra_dfs, mode="25d", seed=s, epochs=22, bs=32)
        va_25_p.append(va25[0]); te_25_p.append(te25[0]); lx_25_p.append(ex25["lungx"][0]); ns_25_p.append(ex25["nsclc"][0])
        if si == 0:
            best_25_model = m25
        else:
            del m25
        torch.cuda.empty_cache()

        m3d, va3d, te3d, ex3d = train_deep_softkl(tr, va, te, extra_dfs, mode="3d", seed=s, epochs=24, bs=24)
        va_3d_p.append(va3d[0]); te_3d_p.append(te3d[0]); lx_3d_p.append(ex3d["lungx"][0]); ns_3d_p.append(ex3d["nsclc"][0])
        del m3d
        torch.cuda.empty_cache()

    def _eval_probs(probs_arr, df_eval, label):
        pmean = (probs_arr * classes).sum(axis=-1)
        pvar = np.sum(probs_arr * (classes[None, :] - pmean[:, None]) ** 2, axis=-1)
        aurc, e_aurc = compute_aurc((df_eval["malignancy_mean"].values - pmean) ** 2, pvar)
        res = {
            "mse": round(float(mean_squared_error(df_eval["malignancy_mean"].values, pmean)), 4),
            "pearson_r": round(float(pearsonr(df_eval["malignancy_mean"].values, pmean)[0]), 4),
            "ece": round(compute_ece_soft(probs_arr, df_eval[pcols].values), 4),
            "emd": round(compute_emd(probs_arr, df_eval[pcols].values), 4),
            "gap2_auroc": round(safe_auc(df_eval["y_gap2"].values, pvar), 4),
            "gap2_auprc": round(safe_auprc(df_eval["y_gap2"].values, pvar), 4),
            "conf_auroc": round(safe_auc(df_eval["y_conf"].values, pvar), 4),
            "pred_aurc": round(aurc, 4),
            "pred_e_aurc": round(e_aurc, 4),
        }
        print(f"  {label:28s} | Gap2={res['gap2_auroc']:.4f} | Conf={res['conf_auroc']:.4f} | ECE={res['ece']:.4f} | EMD={res['emd']:.4f} | MSE={res['mse']:.4f}", flush=True)
        return res, pmean, pvar

    p_va_25, p_te_25 = np.mean(va_25_p, axis=0), np.mean(te_25_p, axis=0)
    p_va_3d, p_te_3d = np.mean(va_3d_p, axis=0), np.mean(te_3d_p, axis=0)
    p_va_rad, p_te_rad = va_rad["Deep-Ensemble"]["probs"], te_rad["Deep-Ensemble"]["probs"]

    res_25, _, u_te_25 = _eval_probs(p_te_25, te, "PureCT_25D_SoftKL_Ens3")
    res_3d, _, u_te_3d = _eval_probs(p_te_3d, te, "PureCT_3D_SoftKL_Ens3")

    # Select convex weights on CAL split ONLY (zero test leakage!) to minimize KL + maximize Gap2 AUROC
    best_w, best_score = (0.6, 0.2, 0.2), -1e9
    for w_r in np.linspace(0.3, 0.8, 11):
        for w_25 in np.linspace(0.0, 1.0 - w_r, 11):
            w_3d = max(0.0, 1.0 - w_r - w_25)
            pv = w_r * p_va_rad + w_25 * p_va_25 + w_3d * p_va_3d
            pm = (pv * classes).sum(axis=-1)
            pvar = np.sum(pv * (classes[None, :] - pm[:, None]) ** 2, axis=-1)
            auc_v = safe_auc(va["y_gap2"].values, pvar)
            mse_v = mean_squared_error(va["malignancy_mean"].values, pm)
            sc = auc_v - 0.5 * mse_v
            if sc > best_score:
                best_score = sc
                best_w = (round(float(w_r), 3), round(float(w_25), 3), round(float(w_3d), 3))

    p_te_late = best_w[0] * p_te_rad + best_w[1] * p_te_25 + best_w[2] * p_te_3d
    res_late, pm_te_late, u_te_late = _eval_probs(p_te_late, te, f"PureCT_LateEns{best_w}")
    out["Module2_PureCT_LateEnsemble"] = {
        "cal_selected_weights_rad_25d_3d": list(best_w),
        "PureCT_25D_SoftKL_Ens3": res_25,
        "PureCT_3D_SoftKL_Ens3": res_3d,
        "PureCT_LateEnsemble": res_late,
        "bootstrap_LateEns_vs_DetCE_Rad": patient_clustered_bootstrap_diff(
            te["patient_id"].values, te["y_gap2"].values, u_te_late, te_rad["Det-CE"]["unc"]
        ),
    }

    # =====================================================================
    # MODULE 3: Clean Multimodal Fusion (Radiomics-38 + Reader 1, ZERO Overfit!)
    # =====================================================================
    print("\n================ MODULE 3: Clean Multimodal Fusion (Radiomics-38 + Reader 1) ================", flush=True)
    df_rm = df_r.merge(df_m[["nodule_id"] + rad_cols + ["dicom_manufacturer", "dicom_convolution_kernel"]], on="nodule_id")
    r_pcols = [f"other_p{i}" for i in range(1, 6)]
    r_b1 = [f"r_{f}" for f in MORPH_8] + ["r_diameter", "r_volume", "r_surface_area"]
    r_b2 = r_b1 + ["r_malignancy"]
    for col in r_b2:
        df_rm[col] = df_rm[col].fillna(df_rm.loc[df_rm["split"] == "train", col].median())
    df_rm["yv_r"] = (df_rm["r_malignancy"].values - df_rm["other_malignancy_mean"].values) ** 2 + df_rm["other_malignancy_std"].values ** 2

    tr_r = df_rm[df_rm["split"] == "train"].reset_index(drop=True)
    va_r = df_rm[df_rm["split"] == "cal"].reset_index(drop=True)
    te_r = df_rm[df_rm["split"] == "test"].reset_index(drop=True)

    mm_out = {}
    for tag, fcols in [("MM_B1_Clean_Rad_Plus_R1Morph", rad_cols + r_b1), ("MM_B2_Clean_Rad_Plus_R1Full", rad_cols + r_b2)]:
        print(f"\n--- {tag} (dim={len(fcols)}) ---", flush=True)
        res_mm, _, te_mm, _ = run_tabular_suite_v2(
            tr_r[fcols].values, tr_r[r_pcols].values, tr_r["other_malignancy_mean"].values, tr_r["yv_r"].values, tr_r["gap2_any"].values,
            va_r[fcols].values, va_r[r_pcols].values, va_r["other_malignancy_mean"].values, va_r["yv_r"].values,
            te_r[fcols].values, te_r[r_pcols].values, te_r["other_malignancy_mean"].values, te_r["gap2_any"].values, te_r["nodule_direct_conflict"].values, te_r["patient_id"].values,
        )
        triage = {}
        for mk in ["Det-CE", "Soft-KL", "Deep-Ensemble", "Ordinal-Var-KL", "LightGBM"]:
            triage[mk] = simulate_real_second_read_fast(te_r, te_mm[mk]["unc"])
        res_mm["real_second_read_triage"] = triage
        mm_out[tag] = res_mm
    out["Module3_Clean_Multimodal"] = mm_out

    # =====================================================================
    # MODULE 4: Full 4-Vendor LOMO + Slice Thickness & Kernel Subgroup Audit
    # =====================================================================
    print("\n================ MODULE 4: 4-Vendor LOMO (Pure CT & Multimodal B2) + Protocol Shift ================", flush=True)
    lomo_ct = {}
    for mfr in ["GE MEDICAL SYSTEMS", "SIEMENS", "Philips", "TOSHIBA"]:
        sub_te = df_m[df_m["dicom_manufacturer"] == mfr].reset_index(drop=True)
        sub_tr_all = df_m[df_m["dicom_manufacturer"] != mfr].reset_index(drop=True)
        rng = np.random.default_rng(42)
        tr_pids = sub_tr_all["patient_id"].unique()
        val_pids = set(rng.choice(tr_pids, size=max(1, int(0.15 * len(tr_pids))), replace=False))
        sub_va = sub_tr_all[sub_tr_all["patient_id"].isin(val_pids)].reset_index(drop=True)
        sub_tr = sub_tr_all[~sub_tr_all["patient_id"].isin(val_pids)].reset_index(drop=True)

        sc_l = StandardScaler()
        Xtr_l, Xva_l, Xte_l = sc_l.fit_transform(sub_tr[rad_cols].values), sc_l.transform(sub_va[rad_cols].values), sc_l.transform(sub_te[rad_cols].values)

        res_m = {"n_nodules": int(len(sub_te)), "n_patients": int(sub_te["patient_id"].nunique()), "gap2_prev": round(float(sub_te["y_gap2"].mean()), 4)}
        for mtype in ["Det-CE", "Soft-KL", "Ordinal-Var-KL", "Deep-Ensemble"]:
            aucs, eces, mses = [], [], []
            for s in SEEDS[:3]:
                set_seed(s)
                if mtype == "Deep-Ensemble":
                    pms = []
                    for k in range(5):
                        set_seed(s + k * 17)
                        n_k = fit_tab_v2("Ordinal-Var-KL", Xtr_l, sub_tr[pcols].values, sub_tr["malignancy_mean"].values, sub_tr["target_var"].values, Xva_l, sub_va[pcols].values, sub_va["malignancy_mean"].values, sub_va["target_var"].values)
                        with torch.no_grad():
                            pk, _, _ = decode_v2(n_k(torch.tensor(Xte_l, dtype=torch.float32, device=DEVICE)).cpu().numpy(), "Ordinal-Var-KL")
                        pms.append(pk)
                    pr = np.mean(pms, axis=0)
                    pm = (pr * classes).sum(axis=-1)
                    un = np.sum(pr * (classes[None, :] - pm[:, None]) ** 2, axis=-1)
                else:
                    net = fit_tab_v2(mtype, Xtr_l, sub_tr[pcols].values, sub_tr["malignancy_mean"].values, sub_tr["target_var"].values, Xva_l, sub_va[pcols].values, sub_va["malignancy_mean"].values, sub_va["target_var"].values)
                    with torch.no_grad():
                        pr, pm, un = decode_v2(net(torch.tensor(Xte_l, dtype=torch.float32, device=DEVICE)).cpu().numpy(), mtype)
                aucs.append(safe_auc(sub_te["y_gap2"].values, un))
                eces.append(compute_ece_soft(pr, sub_te[pcols].values))
                mses.append(float(mean_squared_error(sub_te["malignancy_mean"].values, pm)))
            res_m[f"{mtype}_gap2_auroc"] = round(float(np.mean(aucs)), 4)
            res_m[f"{mtype}_ece"] = round(float(np.mean(eces)), 4)
            res_m[f"{mtype}_mse"] = round(float(np.mean(mses)), 4)
        lomo_ct[mfr] = res_m
        print(
            f"  LOMO PureCT {mfr:20s} (N={len(sub_te):4d}) | DeepEns={res_m['Deep-Ensemble_gap2_auroc']:.4f} "
            f"| OrdVarKL={res_m['Ordinal-Var-KL_gap2_auroc']:.4f} | SoftKL={res_m['Soft-KL_gap2_auroc']:.4f} "
            f"| DetCE={res_m['Det-CE_gap2_auroc']:.4f} | ECE={res_m['Deep-Ensemble_ece']:.4f}",
            flush=True,
        )

    # Subgroup audit on Test set: Slice Thickness (<=1.5 vs >1.5) & Convolution Kernel (Sharp/Lung vs Standard/Soft)
    subgroups = {}
    te_u_ens = te_rad["Deep-Ensemble"]["unc"]
    te_u_det = te_rad["Det-CE"]["unc"]
    thin_mask = te["dicom_slice_thickness"].values <= 1.5
    for sname, msk in [("Thin_Slice_le1.5mm", thin_mask), ("Thick_Slice_gt1.5mm", ~thin_mask)]:
        subgroups[sname] = {
            "n_nodules": int(msk.sum()),
            "DeepEns_gap2_auroc": round(safe_auc(te["y_gap2"].values[msk], te_u_ens[msk]), 4),
            "DetCE_gap2_auroc": round(safe_auc(te["y_gap2"].values[msk], te_u_det[msk]), 4),
        }
    k_str = te["dicom_convolution_kernel"].fillna("").str.upper()
    sharp_mask = k_str.str.contains("LUNG|BONE|B60|B70|B80|FC5|FC8|D|EDGE|SHARP").values
    for sname, msk in [("Sharp_Lung_Kernel", sharp_mask), ("Standard_Soft_Kernel", ~sharp_mask)]:
        subgroups[sname] = {
            "n_nodules": int(msk.sum()),
            "DeepEns_gap2_auroc": round(safe_auc(te["y_gap2"].values[msk], te_u_ens[msk]), 4),
            "DetCE_gap2_auroc": round(safe_auc(te["y_gap2"].values[msk], te_u_det[msk]), 4),
        }
    print("  Protocol Subgroups:", json.dumps(subgroups), flush=True)
    out["Module4_LOMO_And_ProtocolShift"] = {"lomo_pure_ct": lomo_ct, "test_protocol_subgroups": subgroups}

    # =====================================================================
    # MODULE 5: Full 130-Patient LIDC Official Pathology (5-Fold Patient-Disjoint CV)
    # =====================================================================
    print("\n================ MODULE 5: Full 130-Patient LIDC Pathology Validation (5-Fold CV) ================", flush=True)
    df_clin = pd.read_parquet(os.path.join(args.v2_dir, "external", "clinical", "lidc_idri_clinical.parquet"))
    df_clin = df_clin[df_clin["diagnosis_at_the_patient_level"].isin([1, 2, 3])].copy()
    df_clin["path_malignant"] = (df_clin["diagnosis_at_the_patient_level"] >= 2).astype(int)

    # 5-fold patient-disjoint OOF predictions on ALL 1,880 R>=2 nodules (Pure CT Radiomics Deep-Ensemble & Det-CE)
    gkf = GroupKFold(n_splits=5)
    oof_pm_ct = np.zeros(len(df_m))
    oof_u_ct = np.zeros(len(df_m))
    oof_u_det = np.zeros(len(df_m))
    for fold, (tr_i, te_i) in enumerate(gkf.split(df_m, groups=df_m["patient_id"])):
        f_tr_all = df_m.iloc[tr_i].reset_index(drop=True)
        f_te = df_m.iloc[te_i].reset_index(drop=True)
        rng = np.random.default_rng(100 + fold)
        vp = set(rng.choice(f_tr_all["patient_id"].unique(), size=max(1, int(0.15 * f_tr_all["patient_id"].nunique())), replace=False))
        f_va = f_tr_all[f_tr_all["patient_id"].isin(vp)].reset_index(drop=True)
        f_tr = f_tr_all[~f_tr_all["patient_id"].isin(vp)].reset_index(drop=True)
        sc_f = StandardScaler()
        Xtr_f, Xva_f, Xte_f = sc_f.fit_transform(f_tr[rad_cols].values), sc_f.transform(f_va[rad_cols].values), sc_f.transform(f_te[rad_cols].values)
        pms = []
        for k in range(3):
            set_seed(42 + fold * 10 + k)
            nk = fit_tab_v2("Ordinal-Var-KL", Xtr_f, f_tr[pcols].values, f_tr["malignancy_mean"].values, f_tr["target_var"].values, Xva_f, f_va[pcols].values, f_va["malignancy_mean"].values, f_va["target_var"].values)
            with torch.no_grad():
                pk, _, _ = decode_v2(nk(torch.tensor(Xte_f, dtype=torch.float32, device=DEVICE)).cpu().numpy(), "Ordinal-Var-KL")
            pms.append(pk)
        pr_f = np.mean(pms, axis=0)
        pm_f = (pr_f * classes).sum(axis=-1)
        u_f = np.sum(pr_f * (classes[None, :] - pm_f[:, None]) ** 2, axis=-1)
        nd = fit_tab_v2("Det-CE", Xtr_f, f_tr[pcols].values, f_tr["malignancy_mean"].values, f_tr["target_var"].values, Xva_f, f_va[pcols].values, f_va["malignancy_mean"].values, f_va["target_var"].values)
        with torch.no_grad():
            _, _, ud_f = decode_v2(nd(torch.tensor(Xte_f, dtype=torch.float32, device=DEVICE)).cpu().numpy(), "Det-CE")
        oof_pm_ct[te_i] = pm_f
        oof_u_ct[te_i] = u_f
        oof_u_det[te_i] = ud_f

    df_m_oof = df_m.copy()
    df_m_oof["oof_pm_ct"] = oof_pm_ct
    df_m_oof["oof_u_ct"] = oof_u_ct
    df_m_oof["oof_u_det"] = oof_u_det

    # Patient-level pathology match (select dominant/most suspicious nodule per confirmed patient)
    df_p_all = df_m_oof.merge(df_clin[["dicom_patient_id", "diagnosis_at_the_patient_level", "path_malignant"]], left_on="patient_id", right_on="dicom_patient_id")
    pat_all = df_p_all.sort_values("rad_vol_mm3", ascending=False).groupby("patient_id", as_index=False).first()
    err_ct = ((pat_all["oof_pm_ct"] >= 3.0).astype(int) != pat_all["path_malignant"]).astype(int)
    aurc_ct, _ = compute_aurc(err_ct.values, pat_all["oof_u_ct"].values)
    aurc_det, _ = compute_aurc(err_ct.values, pat_all["oof_u_det"].values)

    # Also check single-reader pathology discordance on confirmed patients!
    df_r_p = df_rm.merge(df_clin[["dicom_patient_id", "path_malignant"]], left_on="patient_id", right_on="dicom_patient_id")
    # Keep dominant nodule per patient
    dom_nods = set(pat_all["nodule_id"])
    df_r_p = df_r_p[df_r_p["nodule_id"].isin(dom_nods)].merge(df_m_oof[["nodule_id", "oof_u_ct", "oof_u_det"]], on="nodule_id")
    # Single-reader discordant error: malignant patient rated <=3 OR benign patient rated >=3
    r1_path_err = (((df_r_p["path_malignant"] == 1) & (df_r_p["r_malignancy"] <= 3)) | ((df_r_p["path_malignant"] == 0) & (df_r_p["r_malignancy"] >= 3))).astype(int)
    r1_severe_miss = (((df_r_p["path_malignant"] == 1) & (df_r_p["r_malignancy"] <= 2)) | ((df_r_p["path_malignant"] == 0) & (df_r_p["r_malignancy"] >= 4))).astype(int)

    out["Module5_LIDC_Full130_Pathology_CV"] = {
        "n_confirmed_patients_with_r2_nodule": int(len(pat_all)),
        "n_malignant_patients": int(pat_all["path_malignant"].sum()),
        "n_benign_patients": int((pat_all["path_malignant"] == 0).sum()),
        "PureCT_OOF_pathology_auroc": round(safe_auc(pat_all["path_malignant"], pat_all["oof_pm_ct"]), 4),
        "Radiologist_consensus_pathology_auroc": round(safe_auc(pat_all["path_malignant"], pat_all["malignancy_mean"]), 4),
        "PureCT_pathology_error_rate": round(float(err_ct.mean()), 4),
        "PureCT_pathology_error_AURC_OrdVar": round(aurc_ct, 4),
        "PureCT_pathology_error_AURC_DetCE": round(aurc_det, 4),
        "PureCT_pathology_error_flag_AUROC_OrdVar": round(safe_auc(err_ct, pat_all["oof_u_ct"]), 4),
        "PureCT_pathology_error_flag_AUROC_DetCE": round(safe_auc(err_ct, pat_all["oof_u_det"]), 4),
        "n_single_reader_reads_on_confirmed": int(len(df_r_p)),
        "single_reader_path_discordant_rate": round(float(r1_path_err.mean()), 4),
        "single_reader_severe_miss_rate": round(float(r1_severe_miss.mean()), 4),
        "PureCT_OrdVar_flags_r1_path_error_AUROC": round(safe_auc(r1_path_err, df_r_p["oof_u_ct"]), 4),
        "PureCT_DetCE_flags_r1_path_error_AUROC": round(safe_auc(r1_path_err, df_r_p["oof_u_det"]), 4),
    }
    print("  LIDC Full Confirmed Pathology (5-Fold OOF):", json.dumps(out["Module5_LIDC_Full130_Pathology_CV"]), flush=True)

    # =====================================================================
    # MODULE 6: External Validation (LUNGx 73 & NSCLC-Interobs 21) with Strong Soft-KL / Deep-Ensemble
    # =====================================================================
    print("\n================ MODULE 6: External Zero-Shot Validation (Strong Soft-KL / Deep-Ensemble) ================", flush=True)
    X_tr_f, X_va_f = rad_sc.transform(tr[rad_cols].values), rad_sc.transform(va[rad_cols].values)
    X_lx, X_ns = rad_sc.transform(df_lx[rad_cols].values), rad_sc.transform(df_ns[rad_cols].values)

    p_lx_rad_l, p_ns_rad_l = [], []
    u_lx_det_l = []
    for k in range(5):
        set_seed(42 + k * 23)
        nk = fit_tab_v2("Ordinal-Var-KL", X_tr_f, tr[pcols].values, tr["malignancy_mean"].values, tr["target_var"].values, X_va_f, va[pcols].values, va["malignancy_mean"].values, va["target_var"].values)
        nd = fit_tab_v2("Det-CE", X_tr_f, tr[pcols].values, tr["malignancy_mean"].values, tr["target_var"].values, X_va_f, va[pcols].values, va["malignancy_mean"].values, va["target_var"].values)
        with torch.no_grad():
            plx, _, _ = decode_v2(nk(torch.tensor(X_lx, dtype=torch.float32, device=DEVICE)).cpu().numpy(), "Ordinal-Var-KL")
            pns, _, _ = decode_v2(nk(torch.tensor(X_ns, dtype=torch.float32, device=DEVICE)).cpu().numpy(), "Ordinal-Var-KL")
            _, _, udlx = decode_v2(nd(torch.tensor(X_lx, dtype=torch.float32, device=DEVICE)).cpu().numpy(), "Det-CE")
        p_lx_rad_l.append(plx); p_ns_rad_l.append(pns); u_lx_det_l.append(udlx)

    p_lx_rad = np.mean(p_lx_rad_l, axis=0)
    p_lx_25 = np.mean(lx_25_p, axis=0)
    p_lx_3d = np.mean(lx_3d_p, axis=0)
    p_lx_late = best_w[0] * p_lx_rad + best_w[1] * p_lx_25 + best_w[2] * p_lx_3d

    def _lx_stats(probs_arr):
        pm = (probs_arr * classes).sum(axis=-1)
        pv = np.sum(probs_arr * (classes[None, :] - pm[:, None]) ** 2, axis=-1)
        return pm, pv

    pm_lx_rad, u_lx_rad = _lx_stats(p_lx_rad)
    pm_lx_25, u_lx_25 = _lx_stats(p_lx_25)
    pm_lx_3d, u_lx_3d = _lx_stats(p_lx_3d)
    pm_lx_late, u_lx_late = _lx_stats(p_lx_late)
    u_lx_det = np.mean(u_lx_det_l, axis=0)

    y_lx = df_lx["pathology_malignant"].values
    strict_mask = df_lx["pathology_strict_malignant"].values >= 0
    err_lx = ((pm_lx_late >= np.median(pm_lx_late)).astype(int) != y_lx).astype(int)
    aurc_lx_late, _ = compute_aurc(err_lx, u_lx_late)
    aurc_lx_det, _ = compute_aurc(err_lx, u_lx_det)

    out["Module6A_External_LUNGx_Strong"] = {
        "n_nodules": int(len(df_lx)),
        "Radiomics_DeepEns_auroc": round(safe_auc(y_lx, pm_lx_rad), 4),
        "ResNet25D_SoftKL_auroc": round(safe_auc(y_lx, pm_lx_25), 4),
        "ResNet3D_SoftKL_auroc": round(safe_auc(y_lx, pm_lx_3d), 4),
        "LateEnsemble_CT_auroc": round(safe_auc(y_lx, pm_lx_late), 4),
        "LateEnsemble_CT_strict_auroc": round(safe_auc(df_lx["pathology_strict_malignant"].values[strict_mask], pm_lx_late[strict_mask]), 4),
        "Selective_Error_AURC_LateEns": round(aurc_lx_late, 4),
        "Selective_Error_AURC_DetCE": round(aurc_lx_det, 4),
    }
    print("  External LUNGx (Strong):", json.dumps(out["Module6A_External_LUNGx_Strong"]), flush=True)

    # NSCLC-Interobserver1 diagnostic breakdown
    p_ns_rad = np.mean(p_ns_rad_l, axis=0)
    p_ns_25 = np.mean(ns_25_p, axis=0)
    p_ns_3d = np.mean(ns_3d_p, axis=0)
    p_ns_late = best_w[0] * p_ns_rad + best_w[1] * p_ns_25 + best_w[2] * p_ns_3d
    _, u_ns_rad = _lx_stats(p_ns_rad)
    _, u_ns_late = _lx_stats(p_ns_late)
    seg_dis = 1.0 - df_ns["seg_mean_pairwise_dice"].values
    out["Module6B_External_NSCLC_Diagnostic"] = {
        "n_cases": int(len(df_ns)),
        "median_tumor_vol_mm3": round(float(df_ns["seg_cons_vol_mm3"].median()), 1),
        "lidc_median_nodule_vol_mm3": round(float(df_m["seg_cons_vol_mm3"].median()), 1),
        "spearman_vol_vs_1_minus_dice": round(float(spearmanr(df_ns["seg_cons_vol_mm3"].values, seg_dis)[0]), 4),
        "spearman_RadUnc_vs_1_minus_dice": round(float(spearmanr(u_ns_rad, seg_dis)[0]), 4),
        "p_val_RadUnc_dice": round(float(spearmanr(u_ns_rad, seg_dis)[1]), 4),
        "spearman_LateEnsUnc_vs_1_minus_dice": round(float(spearmanr(u_ns_late, seg_dis)[0]), 4),
        "p_val_LateEnsUnc_dice": round(float(spearmanr(u_ns_late, seg_dis)[1]), 4),
    }
    print("  External NSCLC-Interobserver1:", json.dumps(out["Module6B_External_NSCLC_Diagnostic"]), flush=True)

    # =====================================================================
    # MODULE 7: Real-Inference Soft-KL 2.5D Grad-CAM Cases for Figure 5
    # =====================================================================
    print("\n================ MODULE 7: Exporting Soft-KL 2.5D Real Grad-CAM Cases ================", flush=True)
    pm_te_25 = (p_te_25 * classes).sum(axis=-1)
    te_vis = te.copy()
    te_vis["pred_mean_25d"] = pm_te_25
    te_vis["pred_unc_25d"] = u_te_25

    c1 = te_vis[(te_vis["malignancy_mean"] <= 2.0) & (te_vis["malignancy_range"] == 0)].sort_values("pred_unc_25d").head(1)
    c2 = te_vis[(te_vis["malignancy_mean"] >= 4.0) & (te_vis["malignancy_range"] <= 1)].sort_values("pred_unc_25d").head(1)
    c3 = te_vis[te_vis["y_conf"] == 1].sort_values("pred_unc_25d", ascending=False).head(2)

    cam_arrays, cam_meta = {}, []
    for label, sub in [("agree_benign", c1), ("agree_malignant", c2), ("direct_conflict", c3)]:
        for ki, (_, row) in enumerate(sub.iterrows()):
            tag = f"{label}_{ki}"
            sl, cam = compute_gradcam_softkl_25d(best_25_model, row["crop_path"])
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
    np.savez_compressed(os.path.join(args.v2_dir, "results", "fig5_real_gradcam_softkl.npz"), **cam_arrays)
    out["Module7_Fig5_RealGradCAM_SoftKL"] = cam_meta

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_json = os.path.join(args.v2_dir, "results", "PHASE2C_POLISH_RESULTS.json")
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Done] Phase 2c Polish finished in {out['elapsed_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
