#!/usr/bin/env python3
"""
Phase 1 Add-On: Evaluate unconstrained Ordinal-Var-KL (Ours) and 5-member
Deep-Ensemble (OrdVar-KL, Ours) on the exact Table 2 Track 2 Single-Reader-to-Second-Read
benchmark (Setting B1: 13 features; Setting B2: 14 features).

Uses the EXACT same:
- per_reader_annotations.csv (zero-leakage R>=2 episodes, patient-disjoint Train/Cal/Test)
- feature normalization (Train median imputation + Train z-score)
- TabularBackbone (hidden=128, LayerNorm, GELU, dropout=0.15)
- optimizer & schedule (AdamW lr=1e-3, weight_decay=1e-3, CosineAnnealingLR 80 epochs, bs=64)
- 5 random seeds [42, 102, 202, 302, 402]
- calibration-only temperature scaling (zero test leakage)
- real second-read triage simulation & patient-clustered paired bootstrap (1,000 resamples)

Optimized for low-vCPU containers: single-threaded OpenMP (zero spin-wait thrashing)
and direct contiguous tensor slicing (zero DataLoader per-sample Python overhead).
"""

import os
import sys
import json
import time
import argparse
import warnings
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v2_phase1_leakage_free_audit import (
    SEEDS,
    DEVICE,
    MORPH_8,
    set_seed,
    build_per_reader_dataset,
    compute_ece_soft,
    compute_emd,
    compute_aurc,
    safe_auc,
    safe_auprc,
    patient_clustered_bootstrap_diff,
    TabularBackbone,
    MultiRaterModel,
    dirichlet_kl_uniform,
    predict_nn,
    simulate_real_second_read,
)


def calibrate_temperature(probs_cal: np.ndarray, yd_cal: np.ndarray) -> float:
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


def apply_temperature(probs: np.ndarray, temp: float) -> np.ndarray:
    logits = np.log(np.clip(probs, 1e-7, 1.0)) / temp
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


class OrdVarKLModel(nn.Module):
    """Exact same TabularBackbone as Phase 1 baselines with unconstrained 5-class logits."""

    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.15):
        super().__init__()
        self.backbone = TabularBackbone(in_dim, hidden=hidden, dropout=dropout)
        self.head = nn.Linear(hidden, 5)

    def forward(self, x):
        return self.head(self.backbone(x))


def ordvarkl_loss(logits, yd, ym, yv, mask, classes):
    logp = F.log_softmax(logits, dim=-1)
    probs = torch.exp(logp)
    kl = F.kl_div(logp, yd, reduction="batchmean")
    pred_mean = (probs * classes).sum(dim=-1)
    pred_var = torch.sum(probs * (classes[None, :] - pred_mean[:, None]) ** 2, dim=-1)
    mse_m = F.mse_loss(pred_mean, ym)
    var_l = (F.smooth_l1_loss(pred_var, yv, reduction="none") * mask).mean()
    return kl + 0.35 * mse_m + 0.65 * var_l


def train_ordvarkl_fast(X_tr_t, yd_tr_t, ym_tr_t, yv_tr_t, m_tr_t, X_va_t, yd_va_t, ym_va_t, yv_va_t, m_va_t, seed, epochs=80, lr=1e-3, bs=64):
    set_seed(seed)
    model = OrdVarKLModel(X_tr_t.shape[1], hidden=128, dropout=0.15).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    classes = torch.arange(1, 6, dtype=torch.float32, device=DEVICE)

    n = len(X_tr_t)
    best_val = float("inf")
    best_state = None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            loss = ordvarkl_loss(model(X_tr_t[idx]), yd_tr_t[idx], ym_tr_t[idx], yv_tr_t[idx], m_tr_t[idx], classes)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vloss = ordvarkl_loss(model(X_va_t), yd_va_t, ym_va_t, yv_va_t, m_va_t, classes).item()
        if vloss < best_val:
            best_val = vloss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model


def train_ref_nn_fast(model_type, X_tr_t, yd_tr_t, ym_tr_t, yv_tr_t, ycls_tr_t, m_tr_t, X_va_t, yd_va_t, ym_va_t, yv_va_t, ycls_va_t, m_va_t, seed, epochs=80, lr=1e-3, bs=64):
    set_seed(seed)
    model = MultiRaterModel(X_tr_t.shape[1], model_type, hidden=128, dropout=0.15).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    classes = torch.arange(1, 6, dtype=torch.float32, device=DEVICE)

    def ref_loss(out, yd, yv, ycls, mask, epoch_frac):
        if model_type == "Det-CE":
            return F.cross_entropy(out, ycls)
        elif model_type == "Evidential-Dirichlet":
            alpha = out
            S = torch.sum(alpha, dim=-1, keepdim=True)
            p_hat = alpha / S
            digamma_loss = torch.sum(yd * (torch.digamma(S) - torch.digamma(alpha)), dim=-1).mean()
            anneal = min(1.0, epoch_frac * 2.0) * 0.05
            exp_mean = torch.sum(p_hat * classes, dim=-1)
            exp_var = torch.sum(p_hat * (classes.unsqueeze(0) - exp_mean.unsqueeze(-1)) ** 2, dim=-1)
            kl_reg = dirichlet_kl_uniform(alpha).mean()
            var_align = ((exp_var - yv) ** 2 * mask).mean()
            return digamma_loss + anneal * kl_reg + 0.3 * var_align
        raise ValueError(model_type)

    n = len(X_tr_t)
    best_val = float("inf")
    best_state = None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        efrac = (ep + 1) / epochs
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            loss = ref_loss(model(X_tr_t[idx]), yd_tr_t[idx], yv_tr_t[idx], ycls_tr_t[idx], m_tr_t[idx], efrac)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vloss = ref_loss(model(X_va_t), yd_va_t, yv_va_t, ycls_va_t, m_va_t, 1.0).item()
        if vloss < best_val:
            best_val = vloss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model


def predict_ordvarkl_probs(model, X_t):
    model.eval()
    with torch.no_grad():
        return F.softmax(model(X_t), dim=-1).cpu().numpy()


def decode_probs(probs_raw, probs_cal=None):
    classes = np.arange(1, 6, dtype=np.float64)
    pmean = (probs_raw * classes).sum(axis=-1)
    pvar = np.sum(probs_raw * (classes[None, :] - pmean[:, None]) ** 2, axis=-1)
    probs_out = probs_cal if probs_cal is not None else probs_raw
    return probs_out, pmean, pvar


def run_setting_addon(df_r: pd.DataFrame, feature_cols: list, setting_name: str):
    t_set = time.time()
    print(f"\n================ {setting_name} (features={len(feature_cols)}) ================", flush=True)
    tr = df_r[df_r["split"] == "train"].reset_index(drop=True)
    va = df_r[df_r["split"] == "cal"].reset_index(drop=True)
    te = df_r[df_r["split"] == "test"].reset_index(drop=True)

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
    yv_tr = (tr["r_malignancy"].values - ym_tr) ** 2 + tr["other_malignancy_std"].values ** 2
    yv_va = (va["r_malignancy"].values - ym_va) ** 2 + va["other_malignancy_std"].values ** 2
    m_tr = np.ones(len(tr), dtype=np.float32)
    m_va = np.ones(len(va), dtype=np.float32)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
    yd_tr_t = torch.tensor(yd_tr, dtype=torch.float32, device=DEVICE)
    ym_tr_t = torch.tensor(ym_tr, dtype=torch.float32, device=DEVICE)
    yv_tr_t = torch.tensor(yv_tr, dtype=torch.float32, device=DEVICE)
    ycls_tr_t = torch.tensor(np.clip(np.round(ym_tr).astype(int) - 1, 0, 4), dtype=torch.long, device=DEVICE)
    m_tr_t = torch.tensor(m_tr, dtype=torch.float32, device=DEVICE)

    X_va_t = torch.tensor(X_va, dtype=torch.float32, device=DEVICE)
    yd_va_t = torch.tensor(yd_va, dtype=torch.float32, device=DEVICE)
    ym_va_t = torch.tensor(ym_va, dtype=torch.float32, device=DEVICE)
    yv_va_t = torch.tensor(yv_va, dtype=torch.float32, device=DEVICE)
    ycls_va_t = torch.tensor(np.clip(np.round(ym_va).astype(int) - 1, 0, 4), dtype=torch.long, device=DEVICE)
    m_va_t = torch.tensor(m_va, dtype=torch.float32, device=DEVICE)
    X_te_t = torch.tensor(X_te, dtype=torch.float32, device=DEVICE)

    y_gap2_te = te["gap2_any"].values.astype(int)
    y_cross_te = te["cross_camp_any"].values.astype(int)
    y_nod_conflict_te = te["nodule_direct_conflict"].values.astype(int)
    y_nod_high_te = te["nodule_high_disagree"].values.astype(int)
    pids_te = te["patient_id"].values

    def eval_preds(probs, pmean, unc):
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
        strat = {}
        for r_cnt in [2, 3, 4]:
            rmask = te["num_readers"].values == r_cnt
            strat[f"R{r_cnt}_gap2_auc"] = safe_auc(y_gap2_te[rmask], unc[rmask])
            strat[f"R{r_cnt}_conf_auc"] = safe_auc(y_nod_conflict_te[rmask], unc[rmask])
        return {
            "mse": mse,
            "pearson_r": r_val,
            "ece": ece,
            "emd": emd,
            "gap2_auroc": auc_gap2,
            "gap2_auprc": auprc_gap2,
            "cross_camp_auroc": auc_cross,
            "nodule_conflict_auroc": auc_nod_conf,
            "nodule_high_disagree_auroc": auc_nod_high,
            "pred_aurc": aurc,
            "pred_e_aurc": e_aurc,
            **strat,
        }

    summary = {}
    avg_unc = {}

    # 1. Single-model Ordinal-Var-KL (Ours)
    rows_single, unc_single = [], []
    for s in SEEDS:
        ts = time.time()
        m = train_ordvarkl_fast(X_tr_t, yd_tr_t, ym_tr_t, yv_tr_t, m_tr_t, X_va_t, yd_va_t, ym_va_t, yv_va_t, m_va_t, seed=s)
        pr_va = predict_ordvarkl_probs(m, X_va_t)
        pr_te_raw = predict_ordvarkl_probs(m, X_te_t)
        temp = calibrate_temperature(pr_va, yd_va)
        pr_te_cal = apply_temperature(pr_te_raw, temp)
        probs, pmean, unc = decode_probs(pr_te_raw, pr_te_cal)
        unc_single.append(unc)
        res = eval_preds(probs, pmean, unc)
        rows_single.append(res)
        print(f"    [Ordinal-Var-KL seed={s}] Gap2={res['gap2_auroc']:.4f} ECE={res['ece']:.4f} EMD={res['emd']:.4f} ({time.time()-ts:.1f}s)", flush=True)
    df_s = pd.DataFrame(rows_single)
    summary["Ordinal-Var-KL"] = {
        k: {"mean": round(float(df_s[k].mean()), 4), "std": round(float(df_s[k].std(ddof=1)), 4)}
        for k in df_s.columns
    }
    avg_unc["Ordinal-Var-KL"] = np.mean(unc_single, axis=0)

    # 2. 5-member Deep-Ensemble (OrdVar-KL, Ours)
    rows_ens, unc_ens = [], []
    for s in SEEDS:
        ts = time.time()
        p_va_list, p_te_list = [], []
        for k in range(5):
            m = train_ordvarkl_fast(X_tr_t, yd_tr_t, ym_tr_t, yv_tr_t, m_tr_t, X_va_t, yd_va_t, ym_va_t, yv_va_t, m_va_t, seed=s + k * 17)
            p_va_list.append(predict_ordvarkl_probs(m, X_va_t))
            p_te_list.append(predict_ordvarkl_probs(m, X_te_t))
        pr_va_raw = np.mean(p_va_list, axis=0)
        pr_te_raw = np.mean(p_te_list, axis=0)
        temp = calibrate_temperature(pr_va_raw, yd_va)
        pr_te_cal = apply_temperature(pr_te_raw, temp)
        probs, pmean, unc = decode_probs(pr_te_raw, pr_te_cal)
        unc_ens.append(unc)
        res = eval_preds(probs, pmean, unc)
        rows_ens.append(res)
        print(f"    [Deep-Ens OrdVar seed={s}] Gap2={res['gap2_auroc']:.4f} ECE={res['ece']:.4f} EMD={res['emd']:.4f} ({time.time()-ts:.1f}s)", flush=True)
    df_e = pd.DataFrame(rows_ens)
    summary["Deep-Ensemble (OrdVar-KL)"] = {
        k: {"mean": round(float(df_e[k].mean()), 4), "std": round(float(df_e[k].std(ddof=1)), 4)}
        for k in df_e.columns
    }
    avg_unc["Deep-Ensemble (OrdVar-KL)"] = np.mean(unc_ens, axis=0)

    # 3. Reference baselines for exact paired bootstrap (Det-CE & Evidential-Dirichlet)
    for ref_name in ["Det-CE", "Evidential-Dirichlet"]:
        ts = time.time()
        u_ref = []
        for s in SEEDS:
            m = train_ref_nn_fast(ref_name, X_tr_t, yd_tr_t, ym_tr_t, yv_tr_t, ycls_tr_t, m_tr_t, X_va_t, yd_va_t, ym_va_t, yv_va_t, ycls_va_t, m_va_t, seed=s)
            u_ref.append(predict_nn(m, ref_name, X_te)["unc_main"])
        avg_unc[ref_name] = np.mean(u_ref, axis=0)
        print(f"    [Ref {ref_name} 5 seeds] Gap2={safe_auc(y_gap2_te, avg_unc[ref_name]):.4f} ({time.time()-ts:.1f}s)", flush=True)

    # Real second-read triage simulation
    triage_sim = {}
    for m_name in ["Ordinal-Var-KL", "Deep-Ensemble (OrdVar-KL)"]:
        triage_sim[m_name] = simulate_real_second_read(te, avg_unc[m_name])
        print(
            f"  SUMMARY {m_name:26s} | Gap2={summary[m_name]['gap2_auroc']['mean']:.4f}±{summary[m_name]['gap2_auroc']['std']:.4f} "
            f"| Conf={summary[m_name]['nodule_conflict_auroc']['mean']:.4f}±{summary[m_name]['nodule_conflict_auroc']['std']:.4f} "
            f"| ECE={summary[m_name]['ece']['mean']:.4f} | EMD={summary[m_name]['emd']['mean']:.4f} "
            f"| R1_AURC={triage_sim[m_name]['r1_selective_aurc']:.4f} "
            f"| Cap20={triage_sim[m_name]['budgets']['20%']['conflict_capture_model']:.4f} "
            f"| MSE30={triage_sim[m_name]['budgets']['30%']['r3_panel_mse_model']:.4f}",
            flush=True,
        )

    boot_pairs = {}
    for target_name, y_vec in [("gap2_any", y_gap2_te), ("nodule_direct_conflict", y_nod_conflict_te)]:
        boot_pairs[target_name] = {
            "OrdVarKL_vs_DetCE": patient_clustered_bootstrap_diff(pids_te, y_vec, avg_unc["Ordinal-Var-KL"], avg_unc["Det-CE"]),
            "OrdVarKL_vs_Evidential": patient_clustered_bootstrap_diff(pids_te, y_vec, avg_unc["Ordinal-Var-KL"], avg_unc["Evidential-Dirichlet"]),
            "DeepEnsOrdVar_vs_DetCE": patient_clustered_bootstrap_diff(pids_te, y_vec, avg_unc["Deep-Ensemble (OrdVar-KL)"], avg_unc["Det-CE"]),
            "DeepEnsOrdVar_vs_Evidential": patient_clustered_bootstrap_diff(pids_te, y_vec, avg_unc["Deep-Ensemble (OrdVar-KL)"], avg_unc["Evidential-Dirichlet"]),
        }

    print(f"  [{setting_name} elapsed: {time.time()-t_set:.1f}s]", flush=True)
    return {
        "models": summary,
        "real_second_read_triage": triage_sim,
        "patient_clustered_bootstrap": boot_pairs,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing per_reader_annotations.csv")
    parser.add_argument("--metadata_csv", type=str, default="", help="Fallback metadata csv if per_reader_annotations.csv missing")
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--merge_phase1_json", type=str, default="", help="Optional existing PHASE1_LEAKAGE_FREE_RESULTS.json to merge into")
    args = parser.parse_args()

    t0 = time.time()
    reader_csv = os.path.join(args.data_dir, "per_reader_annotations.csv")
    if os.path.exists(reader_csv):
        df_readers = pd.read_csv(reader_csv)
        print(f"[Data] Loaded {len(df_readers)} episodes from {reader_csv}", flush=True)
    else:
        df_readers, _ = build_per_reader_dataset(args.metadata_csv, args.data_dir)

    feat_b1 = [f"r_{f}" for f in MORPH_8] + ["r_diameter", "r_volume", "r_surface_area", "slice_thickness", "pixel_spacing"]
    feat_b2 = feat_b1 + ["r_malignancy"]

    res_b1 = run_setting_addon(df_readers, feat_b1, "Setting_B1_SingleReader_MorphOnly")
    res_b2 = run_setting_addon(df_readers, feat_b2, "Setting_B2_SingleReader_FullReport")

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "device": str(DEVICE),
        "seeds": SEEDS,
        "Setting_B1_SingleReader_MorphOnly": res_b1,
        "Setting_B2_SingleReader_FullReport": res_b2,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Done] Saved add-on results to {args.out_json} in {payload['elapsed_sec']}s", flush=True)

    if args.merge_phase1_json and os.path.exists(args.merge_phase1_json):
        with open(args.merge_phase1_json) as f:
            p1 = json.load(f)
        for skey, sres in [
            ("Setting_B1_SingleReader_MorphOnly", res_b1),
            ("Setting_B2_SingleReader_FullReport", res_b2),
        ]:
            p1[skey]["models"].update(sres["models"])
            p1[skey]["real_second_read_triage"].update(sres["real_second_read_triage"])
            for tkey, bdict in sres["patient_clustered_bootstrap"].items():
                p1[skey]["patient_clustered_bootstrap"][tkey].update(bdict)
        with open(args.merge_phase1_json, "w") as f:
            json.dump(p1, f, indent=2)
        print(f"[Merged] Updated {args.merge_phase1_json} with Ordinal-Var-KL & Deep-Ensemble (OrdVar-KL)", flush=True)


if __name__ == "__main__":
    main()
