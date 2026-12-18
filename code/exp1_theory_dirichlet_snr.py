"""Experiment 1: Formal Theorem 1 Verification & Controlled SNR Sweep (Nominal + Ordinal).

Verifies:
  1. Exact algebraic identities for Dirichlet floor bias (alpha_k = e_k + 1):
     - Ordinal variance mixture identity:
         Var_s(E[p]) = (1 - u)*Var_s(p_tilde) + u*Var_s(u_0) + u*(1 - u)*(mu_tilde - mu_0)^2
       showing simultaneous inflation of unanimous extreme classes AND suppression of bimodal conflicts.
     - Nominal entropy lower-floor & separation collapse:
         H(E[p]) >= (1 - u)*H(p_tilde) + u*log(K)
  2. Controlled visual-SNR sweep (SNR in {0.25, 0.5, 1.0, 2.0, 4.0, 8.0}) across 5 seeds comparing
     EDL, R-EDL (ICLR'24), F-EDL (NeurIPS'24/25), MPU-EDL (ICML'25/26), ED-PLL (CVPR'26),
     Soft-KL, and Unified DispKL (Ours).
"""
from __future__ import annotations

import json
import math
import os
import sys
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from objectives import (
    MultiAnnotatorHead,
    compute_method_loss,
    decode_predictions,
    evaluate_nominal_predictions,
    evaluate_ordinal_predictions,
    ordinal_moments_np,
    set_seed,
    shannon_entropy_np,
)


def verify_exact_algebraic_identities() -> Dict[str, object]:
    """Numerically verify Theorem 1 closed-form identities to machine precision."""
    rng = np.random.default_rng(2026)
    max_ord_err = 0.0
    max_nom_gap_violation = 0.0

    # 1. Ordinal K=5 exact identity
    k_ord = 5
    scores = np.arange(1, k_ord + 1, dtype=np.float64)
    mu0 = scores.mean()  # 3.0
    var0 = np.mean((scores - mu0) ** 2)  # 2.0

    for _ in range(2000):
        e = rng.exponential(scale=rng.uniform(0.05, 10.0), size=k_ord)
        E = e.sum()
        p_tilde = e / E
        alpha = e + 1.0
        S = alpha.sum()
        u = k_ord / S
        p_bar = alpha / S

        _, var_bar = ordinal_moments_np(p_bar[None, :])
        mu_t, var_t = ordinal_moments_np(p_tilde[None, :])
        rhs = (1.0 - u) * var_t[0] + u * var0 + u * (1.0 - u) * ((mu_t[0] - mu0) ** 2)
        max_ord_err = max(max_ord_err, abs(var_bar[0] - rhs))

    # Specific contrast curve vs vacuity u: unanimous extreme (score=1) vs bimodal conflict (50% 1, 50% 5)
    u_grid = np.linspace(0.0, 0.95, 20).tolist()
    curve_unanimous_var = []
    curve_conflict_var = []
    curve_margin_var = []
    for u in u_grid:
        # Unanimous score=1: mu_tilde=1, var_tilde=0
        v_unan = u * var0 + u * (1.0 - u) * ((1.0 - mu0) ** 2)
        # Bimodal conflict 1 vs 5: mu_tilde=3, var_tilde=4
        v_conf = (1.0 - u) * 4.0 + u * var0
        curve_unanimous_var.append(float(v_unan))
        curve_conflict_var.append(float(v_conf))
        curve_margin_var.append(float(v_conf - v_unan))

    # 2. Nominal K=10 concavity lower bound
    k_nom = 10
    log_k = math.log(k_nom)
    curve_nom_unanimous_h = []
    curve_nom_ambig_h = []
    for _ in range(2000):
        e = rng.exponential(scale=rng.uniform(0.05, 10.0), size=k_nom)
        E = e.sum()
        p_tilde = e / E
        alpha = e + 1.0
        u = k_nom / alpha.sum()
        p_bar = alpha / alpha.sum()
        h_bar = shannon_entropy_np(p_bar[None, :], normalize=False)[0]
        h_tilde = shannon_entropy_np(p_tilde[None, :], normalize=False)[0]
        rhs = (1.0 - u) * h_tilde + u * log_k
        max_nom_gap_violation = max(max_nom_gap_violation, max(0.0, rhs - h_bar))

    for u in u_grid:
        p_u = (1.0 - u) * np.eye(k_nom)[0] + u / k_nom
        p_a = (1.0 - u) * (0.5 * np.eye(k_nom)[0] + 0.5 * np.eye(k_nom)[1]) + u / k_nom
        curve_nom_unanimous_h.append(float(shannon_entropy_np(p_u[None, :], normalize=True)[0]))
        curve_nom_ambig_h.append(float(shannon_entropy_np(p_a[None, :], normalize=True)[0]))

    return {
        "max_ordinal_identity_abs_error": float(max_ord_err),
        "max_nominal_concavity_violation": float(max_nom_gap_violation),
        "u_grid": u_grid,
        "ordinal_unanimous_var": curve_unanimous_var,
        "ordinal_conflict_var": curve_conflict_var,
        "ordinal_separation_margin": curve_margin_var,
        "nominal_unanimous_norm_entropy": curve_nom_unanimous_h,
        "nominal_bimodal_norm_entropy": curve_nom_ambig_h,
    }


def generate_synthetic_dataset(
    n_samples: int,
    dim: int,
    k: int,
    snr: float,
    task_type: str,
    seed: int,
    centers: np.ndarray | None = None,
):
    """Generate multi-annotator visual-feature proxy with controlled SNR and true ambiguity."""
    rng = np.random.default_rng(seed)
    if centers is None:
        centers = rng.normal(0.0, 1.0, size=(k, dim))
        centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * math.sqrt(snr * dim / 4.0)

    X = np.zeros((n_samples, dim), dtype=np.float32)
    Q = np.zeros((n_samples, k), dtype=np.float32)
    is_ambig = np.zeros(n_samples, dtype=np.int64)
    is_conflict = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        ambig = rng.random() < 0.38
        if task_type == "ordinal":
            if not ambig:
                c = rng.choice([0, 1, 3, 4])
                x = centers[c] + rng.normal(0.0, 1.0, size=dim)
                # 4 annotators mostly unanimous
                q = np.zeros(k)
                q[c] = 1.0
                if rng.random() < 0.15:
                    nbr = min(k - 1, max(0, c + rng.choice([-1, 1])))
                    q[c] = 0.75
                    q[nbr] = 0.25
            else:
                if rng.random() < 0.45:
                    # Direct conflict (e.g., 1 vs 4/5 or 2 vs 5)
                    c1, c2 = rng.choice([0, 1]), rng.choice([3, 4])
                    is_conflict[i] = 1
                else:
                    c1 = rng.integers(0, k - 2)
                    c2 = c1 + 2
                w = rng.uniform(0.35, 0.65)
                x = w * centers[c1] + (1.0 - w) * centers[c2] + rng.normal(0.0, 1.0, size=dim)
                q = np.zeros(k)
                q[c1] = 0.5
                q[c2] = 0.5
                is_ambig[i] = 1
        else:
            if not ambig:
                c = rng.integers(0, k)
                x = centers[c] + rng.normal(0.0, 1.0, size=dim)
                q = np.zeros(k)
                q[c] = 0.96
                q += 0.04 / k
            else:
                c1, c2 = rng.choice(k, size=2, replace=False)
                w = rng.uniform(0.35, 0.65)
                x = w * centers[c1] + (1.0 - w) * centers[c2] + rng.normal(0.0, 1.0, size=dim)
                q = np.zeros(k)
                q[c1] = w
                q[c2] = 1.0 - w
                is_ambig[i] = 1
        X[i] = x
        Q[i] = q / q.sum()

    return X, Q, is_ambig, is_conflict, centers


class TinyMLP(nn.Module):
    def __init__(self, dim: int, k: int, method: str):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Linear(96, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.head = MultiAnnotatorHead(64, k, method, dropout=0.1)

    def forward(self, x):
        return self.head(self.enc(x))


def run_snr_sweep() -> Dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    methods = ["Hard-CE", "EDL", "R-EDL", "F-EDL", "MPU-EDL", "ED-PLL", "Soft-KL", "DispKL"]
    snrs = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    seeds = [42, 102, 202, 302, 402]
    results = {"ordinal": {}, "nominal": {}}

    for task_type, k in [("ordinal", 5), ("nominal", 10)]:
        for snr in snrs:
            snr_key = str(snr)
            results[task_type][snr_key] = {}
            for method in methods:
                seed_metrics = []
                for seed in seeds:
                    set_seed(seed)
                    X_tr, Q_tr, _, _, centers = generate_synthetic_dataset(1600, 24, k, snr, task_type, seed)
                    X_te, Q_te, amb_te, conf_te, _ = generate_synthetic_dataset(800, 24, k, snr, task_type, seed + 999, centers=centers)
                    model = TinyMLP(24, k, method).to(device)
                    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
                    dl = DataLoader(
                        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Q_tr)),
                        batch_size=128,
                        shuffle=True,
                    )
                    epochs = 50
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
                    model.train()
                    for ep in range(epochs):
                        for xb, qb in dl:
                            xb, qb = xb.to(device), qb.to(device)
                            opt.zero_grad()
                            loss = compute_method_loss(model(xb), method, qb, task_type=task_type, epoch_frac=(ep + 1) / epochs)
                            loss.backward()
                            opt.step()
                        sched.step()
                    model.eval()
                    with torch.no_grad():
                        out = model(torch.from_numpy(X_te).to(device))
                        dec = decode_predictions(out, method, task_type=task_type)
                    if task_type == "ordinal":
                        m = evaluate_ordinal_predictions(dec["probs"], dec["unc"], Q_te, amb_te, conf_te)
                    else:
                        m = evaluate_nominal_predictions(dec["probs"], dec["unc"], Q_te)
                    if "vacuity" in dec:
                        from objectives import safe_auc
                        m["vacuity_auroc"] = safe_auc(amb_te, dec["vacuity"])
                    seed_metrics.append(m)

                agg = {}
                for mk in seed_metrics[0].keys():
                    vals = [sm[mk] for sm in seed_metrics if np.isfinite(sm[mk])]
                    agg[mk] = {
                        "mean": float(np.mean(vals)) if vals else float("nan"),
                        "std": float(np.std(vals)) if vals else float("nan"),
                    }
                results[task_type][snr_key][method] = agg
            print(
                f"[Exp1] {task_type} SNR={snr}: "
                + ", ".join(
                    f"{m}={results[task_type][snr_key][m]['disagree_auroc']['mean']:.3f}"
                    for m in ["EDL", "F-EDL", "ED-PLL", "Soft-KL", "DispKL"]
                ),
                flush=True,
            )
    return results


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out_dir, exist_ok=True)
    print("=== Running Exp1: Theorem 1 Algebraic Verification & SNR Sweep ===", flush=True)
    identities = verify_exact_algebraic_identities()
    print(
        f"Theorem 1 verified: max_ordinal_err={identities['max_ordinal_identity_abs_error']:.2e}, "
        f"max_nominal_violation={identities['max_nominal_concavity_violation']:.2e}",
        flush=True,
    )
    sweep = run_snr_sweep()
    out_path = os.path.join(out_dir, "exp1_theory_snr.json")
    with open(out_path, "w") as f:
        json.dump({"theorem1": identities, "snr_sweep": sweep}, f, indent=2)
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
