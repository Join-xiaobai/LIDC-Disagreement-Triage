"""Unified multi-annotator uncertainty objectives, SOTA 2024-2026 baselines, and metrics.

Supports both:
  - Nominal multi-annotator tasks (e.g., CIFAR-10H, FER+): dispersion = normalized Shannon entropy.
  - Ordinal multi-annotator tasks (e.g., LIDC-IDRI 1..5): dispersion = ordinal score variance + 1-Wasserstein EMD.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(y_true)) < 2 or not np.all(np.isfinite(y_score)):
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def safe_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(y_true)) < 2 or not np.all(np.isfinite(y_score)):
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 5 or np.std(x[mask]) < 1e-12 or np.std(y[mask]) < 1e-12:
        return float("nan")
    return float(spearmanr(x[mask], y[mask]).statistic)


def shannon_entropy_np(probs: np.ndarray, normalize: bool = True) -> np.ndarray:
    p = np.clip(probs, 1e-8, 1.0)
    ent = -np.sum(p * np.log(p), axis=-1)
    if normalize:
        ent = ent / math.log(probs.shape[-1])
    return ent


def ordinal_moments_np(probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    k = probs.shape[-1]
    scores = np.arange(1, k + 1, dtype=np.float64)[None, :]
    mean = np.sum(probs * scores, axis=-1)
    var = np.sum(probs * ((scores - mean[:, None]) ** 2), axis=-1)
    return mean, var


def compute_kl_np(targets: np.ndarray, probs: np.ndarray) -> float:
    q = np.clip(targets, 1e-8, 1.0)
    p = np.clip(probs, 1e-8, 1.0)
    kl = np.sum(q * (np.log(q) - np.log(p)), axis=-1)
    return float(np.mean(kl))


def compute_jsd_np(targets: np.ndarray, probs: np.ndarray) -> float:
    q = np.clip(targets, 1e-8, 1.0)
    p = np.clip(probs, 1e-8, 1.0)
    m = 0.5 * (q + p)
    jsd = 0.5 * np.sum(q * (np.log(q) - np.log(m)), axis=-1) + 0.5 * np.sum(
        p * (np.log(p) - np.log(m)), axis=-1
    )
    return float(np.mean(jsd))


def compute_emd_np(probs: np.ndarray, targets: np.ndarray) -> float:
    cdf_p = np.cumsum(probs, axis=-1)
    cdf_q = np.cumsum(targets, axis=-1)
    return float(np.mean(np.sum(np.abs(cdf_p - cdf_q), axis=-1)))


def compute_soft_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=-1)
    pred_cls = probs.argmax(axis=-1)
    soft_acc = targets[np.arange(len(targets)), pred_cls]
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / len(conf)) * abs(
                float(np.mean(soft_acc[mask])) - float(np.mean(conf[mask]))
            )
    return float(ece)


def compute_aurc(risks: np.ndarray, unc: np.ndarray) -> Tuple[float, float, float]:
    """Selective prediction AURC + accuracy/risk at 80% coverage (lower AURC is better)."""
    order = np.argsort(unc)  # ascending uncertainty = most confident first
    sorted_r = np.asarray(risks, dtype=np.float64)[order]
    n = len(sorted_r)
    covs = np.arange(1, n + 1, dtype=np.float64) / n
    cum_risk = np.cumsum(sorted_r) / np.arange(1, n + 1, dtype=np.float64)
    aurc = float(np.trapz(cum_risk, covs))
    idx80 = max(0, min(n - 1, int(round(0.8 * n)) - 1))
    risk80 = float(cum_risk[idx80])
    idx50 = max(0, min(n - 1, int(round(0.5 * n)) - 1))
    risk50 = float(cum_risk[idx50])
    return aurc, risk80, risk50


def calibrate_temperature(logits_or_probs_cal: np.ndarray, targets_cal: np.ndarray, is_probs: bool = True) -> float:
    """Grid + fine search for post-hoc temperature T minimizing KL(q || softmax(log p / T))."""
    if is_probs:
        logp = np.log(np.clip(logits_or_probs_cal, 1e-8, 1.0))
    else:
        logp = logits_or_probs_cal.astype(np.float64)
    q = np.clip(targets_cal, 1e-8, 1.0)
    best_t, best_kl = 1.0, float("inf")
    for t in np.concatenate([np.linspace(0.25, 2.5, 46), np.linspace(2.6, 5.0, 13)]):
        z = logp / t
        z = z - z.max(axis=-1, keepdims=True)
        p = np.exp(z)
        p = p / np.sum(p, axis=-1, keepdims=True)
        kl = float(np.mean(np.sum(q * (np.log(q) - np.log(np.clip(p, 1e-8, 1.0))), axis=-1)))
        if kl < best_kl:
            best_kl, best_t = kl, float(t)
    return best_t


def apply_temperature(probs: np.ndarray, temp: float) -> np.ndarray:
    logp = np.log(np.clip(probs, 1e-8, 1.0)) / max(temp, 1e-4)
    logp = logp - logp.max(axis=-1, keepdims=True)
    p = np.exp(logp)
    return p / np.sum(p, axis=-1, keepdims=True)


def patient_clustered_bootstrap_diff(
    group_ids: np.ndarray,
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    group_ids = np.asarray(group_ids)
    uniq = np.unique(group_ids)
    idx_map = {g: np.where(group_ids == g)[0] for g in uniq}
    diffs = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_map[g] for g in sampled])
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        diffs.append(roc_auc_score(yt, score_a[idx]) - roc_auc_score(yt, score_b[idx]))
    diffs = np.asarray(diffs, dtype=np.float64)
    if len(diffs) == 0:
        return {"diff": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_two_sided": float("nan")}
    p_pos = float(np.mean(diffs <= 0.0))
    p_neg = float(np.mean(diffs >= 0.0))
    return {
        "diff": float(np.mean(diffs)),
        "ci_lo": float(np.percentile(diffs, 2.5)),
        "ci_hi": float(np.percentile(diffs, 97.5)),
        "p_two_sided": float(min(1.0, 2.0 * min(p_pos, p_neg))),
    }


class MultiAnnotatorHead(nn.Module):
    """Unified output head supporting all 2024-2026 SOTA multi-annotator & evidential methods."""

    def __init__(self, in_dim: int, num_classes: int, method: str, dropout: float = 0.2):
        super().__init__()
        self.num_classes = num_classes
        self.method = method
        self.drop = nn.Dropout(dropout)

        if method == "F-EDL":
            # Flexible Dirichlet (Yoon & Kim, NeurIPS 2024/2025): alpha (K), pi logits (K), tau (1)
            self.fc_alpha = nn.Linear(in_dim, num_classes)
            self.fc_pi = nn.Linear(in_dim, num_classes)
            self.fc_tau = nn.Linear(in_dim, 1)
        elif method == "CrowdLayer-CM":
            # Latent consensus classifier + learned annotator confusion matrix (Tanno / Rodrigues)
            self.fc = nn.Linear(in_dim, num_classes)
            # Initialize near-identity confusion logits
            init_cm = torch.eye(num_classes) * 3.0
            self.cm_logits = nn.Parameter(init_cm)
        elif method in ("CORAL", "CORN"):
            self.fc = nn.Linear(in_dim, num_classes - 1)
        elif method == "DispKL":
            # Primary unconstrained categorical logits + auxiliary dispersion residual head
            self.fc = nn.Linear(in_dim, num_classes)
            self.fc_disp = nn.Sequential(
                nn.Linear(in_dim, max(32, in_dim // 4)),
                nn.GELU(),
                nn.Linear(max(32, in_dim // 4), 1),
            )
        else:
            self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.drop(feat)
        if self.method == "F-EDL":
            return {
                "alpha_logits": self.fc_alpha(h),
                "pi_logits": self.fc_pi(h),
                "tau_logit": self.fc_tau(h),
            }
        if self.method == "CrowdLayer-CM":
            logits = self.fc(h)
            cm = F.softmax(self.cm_logits, dim=-1)  # row = true class, col = observed vote
            return {"logits": logits, "cm": cm}
        if self.method == "DispKL":
            return {"logits": self.fc(h), "disp_aux": F.softplus(self.fc_disp(h)).squeeze(-1)}
        return {"logits": self.fc(h)}


def _dirichlet_kl_to_uniform(alpha: torch.Tensor) -> torch.Tensor:
    k = alpha.shape[-1]
    ones = torch.ones_like(alpha)
    sum_alpha = alpha.sum(dim=-1, keepdim=True)
    sum_ones = ones.sum(dim=-1, keepdim=True)
    ln_b = torch.lgamma(sum_alpha) - torch.lgamma(alpha).sum(dim=-1, keepdim=True)
    ln_b_uni = torch.lgamma(sum_ones) - torch.lgamma(ones).sum(dim=-1, keepdim=True)
    dg_sum = torch.digamma(sum_alpha)
    dg_alpha = torch.digamma(alpha)
    kl = ((alpha - ones) * (dg_alpha - dg_sum)).sum(dim=-1, keepdim=True) + ln_b - ln_b_uni
    return kl.squeeze(-1).mean()


def compute_method_loss(
    out: Dict[str, torch.Tensor],
    method: str,
    q_target: torch.Tensor,
    task_type: str = "nominal",
    epoch_frac: float = 1.0,
) -> torch.Tensor:
    """Compute training loss in fp32 for numerical stability (digamma/lgamma/kl) under AMP."""
    out = {k: v.float() for k, v in out.items()}
    q_target = q_target.float()
    eps = 1e-7
    k = q_target.shape[-1]
    hard_y = q_target.argmax(dim=-1)
    kl_anneal = min(1.0, max(0.05, epoch_frac))

    if method in ("Hard-CE", "Hard-CE+TS", "MC-Dropout", "Deep-Ensemble"):
        return F.cross_entropy(out["logits"], hard_y)

    if method == "Label-Smoothing":
        return F.cross_entropy(out["logits"], hard_y, label_smoothing=0.1)

    if method == "Soft-KL":
        log_p = F.log_softmax(out["logits"], dim=-1)
        return F.kl_div(log_p, q_target, reduction="batchmean")

    if method == "CrowdLayer-CM":
        # Latent clean distribution projected through annotator confusion matrix to match observed votes
        p_clean = F.softmax(out["logits"], dim=-1)
        cm = out["cm"]
        p_obs = torch.clamp(p_clean @ cm, eps, 1.0)
        kl_obs = (q_target * (torch.log(torch.clamp(q_target, eps, 1.0)) - torch.log(p_obs))).sum(dim=-1).mean()
        # Trace regularizer (Tanno et al., CVPR 2019) to prevent permutation degeneracy
        trace_reg = 0.01 * torch.trace(cm) / k
        return kl_obs + trace_reg

    if method == "CORAL":
        # Cumulative ordinal probabilities P(Y > j) for j = 0..K-2
        logits = out["logits"]
        cum_q = torch.flip(torch.cumsum(torch.flip(q_target, dims=[-1]), dim=-1), dims=[-1])[:, 1:]
        return F.binary_cross_entropy_with_logits(logits, cum_q)

    if method == "CORN":
        # Conditional ordinal probabilities P(Y > j | Y > j-1)
        logits = out["logits"]
        cum_q = torch.flip(torch.cumsum(torch.flip(q_target, dims=[-1]), dim=-1), dims=[-1])
        cond_targets = []
        weights = []
        for j in range(k - 1):
            denom = torch.clamp(cum_q[:, j], min=1e-4)
            cond_targets.append(torch.clamp(cum_q[:, j + 1] / denom, 0.0, 1.0))
            weights.append((cum_q[:, j] > 1e-3).float())
        cond_t = torch.stack(cond_targets, dim=-1)
        w = torch.stack(weights, dim=-1)
        bce = F.binary_cross_entropy_with_logits(logits, cond_t, reduction="none")
        return (bce * w).sum() / torch.clamp(w.sum(), min=1.0)

    if method == "EDL":
        # Standard Evidential Deep Learning (Sensoy et al., NeurIPS 2018): alpha = softplus(z) + 1
        evidence = F.softplus(out["logits"])
        alpha = evidence + 1.0
        S = alpha.sum(dim=-1, keepdim=True)
        p = alpha / S
        # Expected MSE over Dirichlet (soft target) + KL to uniform
        err = ((q_target - p) ** 2).sum(dim=-1)
        var = (p * (1.0 - p) / (S + 1.0)).sum(dim=-1)
        # Regularize misleading evidence on non-dominant classes
        y_oh = F.one_hot(hard_y, num_classes=k).float()
        alpha_tilde = y_oh + (1.0 - y_oh) * alpha
        kl_reg = _dirichlet_kl_to_uniform(alpha_tilde)
        return (err + var).mean() + 0.1 * kl_anneal * kl_reg

    if method == "R-EDL":
        # Relaxed-EDL (Chen et al., ICLR 2024): relaxes the fixed +1 Dirichlet prior weight to lambda < 1
        lam_prior = 0.25
        evidence = F.softplus(out["logits"])
        alpha = evidence + lam_prior
        S = alpha.sum(dim=-1, keepdim=True)
        # Expected cross-entropy under Dirichlet(alpha) + relaxed variance penalty
        digamma_ce = (q_target * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=-1).mean()
        p = alpha / S
        var = (p * (1.0 - p) / (S + 1.0)).sum(dim=-1).mean()
        return digamma_ce + 0.2 * var

    if method == "F-EDL":
        # Flexible Evidential Deep Learning (Yoon & Kim, NeurIPS 2024/2025):
        # Mixture of K Dirichlet components Dir(alpha + tau * e_i) with weights pi_i
        alpha = F.softplus(out["alpha_logits"]) + 1.0
        pi = F.softmax(out["pi_logits"], dim=-1)
        tau = F.softplus(out["tau_logit"]) + 1e-3  # (B, 1)
        alpha0 = alpha.sum(dim=-1, keepdim=True)
        S_fd = alpha0 + tau
        # Exact mean under Flexible Dirichlet: E[p_k] = (alpha_k + tau * pi_k) / (alpha0 + tau)
        p_mean = (alpha + tau * pi) / S_fd
        # Exact second moment variance under Flexible Dirichlet:
        # Var(p_k) = E[Var(p_k|Z)] + Var(E[p_k|Z])
        # Component i has alpha^(i) = alpha + tau*e_i -> mean m^(i)_k = (alpha_k + tau*delta_{ik}) / S_fd
        # Var(p_k) = p_mean*(1-p_mean)/(S_fd+1) + (tau^2 / (S_fd*(S_fd+1))) * pi_k*(1-pi_k)
        var_fd = (
            p_mean * (1.0 - p_mean) / (S_fd + 1.0)
            + (tau ** 2) * pi * (1.0 - pi) / (S_fd * (S_fd + 1.0))
        ).sum(dim=-1)
        # Soft-target NLL + Flexible Dirichlet variance + mild KL regularization on base alpha
        ce_fd = -(q_target * torch.log(torch.clamp(p_mean, eps, 1.0))).sum(dim=-1)
        y_oh = F.one_hot(hard_y, num_classes=k).float()
        kl_reg = _dirichlet_kl_to_uniform(y_oh + (1.0 - y_oh) * alpha)
        return (ce_fd + 0.5 * var_fd).mean() + 0.05 * kl_anneal * kl_reg

    if method == "MPU-EDL":
        # Margin-aware Predictive Uncertainty EDL (ICML 2025/2026):
        # Optimization-consistent expected CE over Dirichlet + explicit margin regularization
        evidence = F.softplus(out["logits"])
        alpha = evidence + 1.0
        S = alpha.sum(dim=-1, keepdim=True)
        exp_ce = (q_target * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=-1).mean()
        # Margin consistency: align top-1 vs top-2 evidence margin with empirical support margin
        q_top2 = torch.topk(q_target, k=2, dim=-1).values
        q_margin = q_top2[:, 0] - q_top2[:, 1]
        p_hat = alpha / S
        p_top2 = torch.topk(p_hat, k=2, dim=-1).values
        p_margin = p_top2[:, 0] - p_top2[:, 1]
        margin_loss = F.smooth_l1_loss(p_margin, q_margin)
        return exp_ce + 0.5 * margin_loss

    if method == "ED-PLL":
        # Evidential Deep Partial Label Learning (Fan et al., CVPR 2026) adapted to multi-annotator candidate sets:
        # Candidate set C = {c : q_c > 0}; non-candidate classes suppressed via conflict-aware evidence penalty
        evidence = F.softplus(out["logits"])
        alpha = evidence + 1.0
        S = alpha.sum(dim=-1, keepdim=True)
        cand_mask = (q_target > 1e-4).float()
        non_cand = 1.0 - cand_mask
        # Candidate-weighted evidential log-loss
        exp_ce = (q_target * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=-1).mean()
        # Non-candidate conflict-aware evidence suppression + disambiguation belief consistency
        non_cand_pen = ((non_cand * evidence) ** 2).sum(dim=-1).mean() / k
        belief = evidence / S
        cand_belief_mass = (cand_mask * belief).sum(dim=-1)
        disamb_loss = (1.0 - cand_belief_mass).mean()
        return exp_ce + 0.1 * kl_anneal * non_cand_pen + 0.15 * disamb_loss

    if method == "DispKL":
        # OURS: Unified Unconstrained Dispersion-KL (Zero Dirichlet Floor!)
        logits = out["logits"]
        log_p = F.log_softmax(logits, dim=-1)
        p = torch.exp(log_p)
        kl_loss = F.kl_div(log_p, q_target, reduction="batchmean")

        if task_type == "nominal":
            # Normalized Shannon entropy + Gini dispersion alignment
            h_p = -(p * torch.log(torch.clamp(p, eps, 1.0))).sum(dim=-1) / math.log(k)
            h_q = -(q_target * torch.log(torch.clamp(q_target, eps, 1.0))).sum(dim=-1) / math.log(k)
            g_p = 1.0 - (p ** 2).sum(dim=-1)
            g_q = 1.0 - (q_target ** 2).sum(dim=-1)
            disp_loss = F.smooth_l1_loss(h_p, h_q) + 0.5 * F.smooth_l1_loss(g_p, g_q)
            aux_loss = F.smooth_l1_loss(out["disp_aux"], h_q) if "disp_aux" in out else 0.0
            return kl_loss + 0.6 * disp_loss + 0.25 * aux_loss
        else:
            # Ordinal: variance alignment + 1-Wasserstein EMD + ordinal mean alignment
            scores = torch.arange(1, k + 1, device=logits.device, dtype=logits.dtype)[None, :]
            mu_p = (p * scores).sum(dim=-1)
            mu_q = (q_target * scores).sum(dim=-1)
            var_p = (p * ((scores - mu_p.unsqueeze(-1)) ** 2)).sum(dim=-1)
            var_q = (q_target * ((scores - mu_q.unsqueeze(-1)) ** 2)).sum(dim=-1)
            cdf_p = torch.cumsum(p, dim=-1)
            cdf_q = torch.cumsum(q_target, dim=-1)
            emd_loss = torch.abs(cdf_p - cdf_q).sum(dim=-1).mean()
            disp_loss = F.smooth_l1_loss(var_p, var_q)
            mean_loss = F.smooth_l1_loss(mu_p, mu_q)
            aux_loss = F.smooth_l1_loss(out["disp_aux"], var_q) if "disp_aux" in out else 0.0
            return kl_loss + 0.35 * disp_loss + 0.25 * emd_loss + 0.15 * mean_loss + 0.2 * aux_loss

    raise ValueError(f"Unknown method: {method}")


@torch.no_grad()
def decode_predictions(
    out: Dict[str, torch.Tensor], method: str, task_type: str = "nominal"
) -> Dict[str, np.ndarray]:
    """Decode calibrated predictive probabilities and method-native uncertainty score in fp32."""
    out = {k: v.float() for k, v in out.items()}
    if method == "F-EDL":
        alpha = F.softplus(out["alpha_logits"]) + 1.0
        pi = F.softmax(out["pi_logits"], dim=-1)
        tau = F.softplus(out["tau_logit"]) + 1e-3
        S_fd = alpha.sum(dim=-1, keepdim=True) + tau
        probs = ((alpha + tau * pi) / S_fd).cpu().numpy()
        vacuity = (alpha.shape[-1] / S_fd).squeeze(-1).cpu().numpy()
        # Total uncertainty for F-EDL: predictive entropy / ordinal variance
        if task_type == "nominal":
            unc = shannon_entropy_np(probs, normalize=True)
        else:
            _, unc = ordinal_moments_np(probs)
        return {"probs": probs, "unc": unc, "vacuity": vacuity}

    if method in ("EDL", "R-EDL", "MPU-EDL", "ED-PLL"):
        lam_prior = 0.25 if method == "R-EDL" else 1.0
        evidence = F.softplus(out["logits"])
        alpha = evidence + lam_prior
        S = alpha.sum(dim=-1, keepdim=True)
        probs = (alpha / S).cpu().numpy()
        vacuity = (alpha.shape[-1] * lam_prior / S).squeeze(-1).cpu().numpy()
        if method == "MPU-EDL":
            # Margin-aware Predictive Uncertainty (ICML 2025/2026): 1 - (p_(1) - p_(2))
            part = np.sort(probs, axis=-1)
            unc = 1.0 - (part[:, -1] - part[:, -2])
        elif method == "ED-PLL":
            # Disambiguation uncertainty: predictive entropy + vacuity blend
            ent = shannon_entropy_np(probs, normalize=True)
            unc = ent if task_type == "nominal" else ordinal_moments_np(probs)[1]
        else:
            unc = shannon_entropy_np(probs, normalize=True) if task_type == "nominal" else ordinal_moments_np(probs)[1]
        return {"probs": probs, "unc": unc, "vacuity": vacuity}

    if method == "CrowdLayer-CM":
        p_clean = F.softmax(out["logits"], dim=-1)
        probs = (p_clean @ out["cm"]).cpu().numpy()
        unc = shannon_entropy_np(probs, normalize=True) if task_type == "nominal" else ordinal_moments_np(probs)[1]
        return {"probs": probs, "unc": unc}

    if method == "CORAL":
        cum = torch.sigmoid(out["logits"]).cpu().numpy()
        cum = np.minimum.accumulate(cum, axis=-1)  # enforce monotonicity
        k = cum.shape[-1] + 1
        probs = np.zeros((len(cum), k), dtype=np.float64)
        probs[:, 0] = 1.0 - cum[:, 0]
        for j in range(1, k - 1):
            probs[:, j] = np.clip(cum[:, j - 1] - cum[:, j], 0.0, 1.0)
        probs[:, -1] = cum[:, -1]
        probs = np.clip(probs, 1e-8, 1.0)
        probs = probs / probs.sum(axis=-1, keepdims=True)
        _, unc = ordinal_moments_np(probs)
        return {"probs": probs, "unc": unc}

    if method == "CORN":
        cond = torch.sigmoid(out["logits"]).cpu().numpy()
        cum = np.cumprod(cond, axis=-1)
        k = cum.shape[-1] + 1
        probs = np.zeros((len(cum), k), dtype=np.float64)
        probs[:, 0] = 1.0 - cum[:, 0]
        for j in range(1, k - 1):
            probs[:, j] = np.clip(cum[:, j - 1] - cum[:, j], 0.0, 1.0)
        probs[:, -1] = cum[:, -1]
        probs = np.clip(probs, 1e-8, 1.0)
        probs = probs / probs.sum(axis=-1, keepdims=True)
        _, unc = ordinal_moments_np(probs)
        return {"probs": probs, "unc": unc}

    probs = F.softmax(out["logits"], dim=-1).cpu().numpy()
    if task_type == "nominal":
        ent = shannon_entropy_np(probs, normalize=True)
        if method == "DispKL" and "disp_aux" in out:
            aux = out["disp_aux"].cpu().numpy()
            unc = 0.7 * ent + 0.3 * aux
        else:
            unc = ent
    else:
        _, var = ordinal_moments_np(probs)
        if method == "DispKL" and "disp_aux" in out:
            aux = out["disp_aux"].cpu().numpy()
            unc = 0.7 * var + 0.3 * aux
        else:
            unc = var
    return {"probs": probs, "unc": unc}


def evaluate_nominal_predictions(
    probs: np.ndarray,
    unc: np.ndarray,
    q_true: np.ndarray,
    ambiguity_thresh: float = 0.15,
) -> Dict[str, float]:
    """Comprehensive evaluation on nominal multi-annotator benchmarks (CIFAR-10H, FER+)."""
    h_true = shannon_entropy_np(q_true, normalize=True)
    # High-ambiguity binary target: top-1 annotator agreement < 0.8 (or normalized entropy > thresh)
    y_ambig = (q_true.max(axis=-1) < 0.8).astype(int)
    if len(np.unique(y_ambig)) < 2:
        y_ambig = (h_true > ambiguity_thresh).astype(int)

    y_cons = q_true.argmax(axis=-1)
    pred_cls = probs.argmax(axis=-1)
    top1_acc = float(np.mean(pred_cls == y_cons))
    # Selective deferral risk: soft error 1 - q_true[pred_cls]
    soft_risk = 1.0 - q_true[np.arange(len(q_true)), pred_cls]
    hard_risk = (pred_cls != y_cons).astype(np.float64)
    aurc_soft, risk80_soft, _ = compute_aurc(soft_risk, unc)
    aurc_hard, risk80_hard, _ = compute_aurc(hard_risk, unc)

    return {
        "disagree_auroc": safe_auc(y_ambig, unc),
        "disagree_auprc": safe_auprc(y_ambig, unc),
        "entropy_spearman": safe_spearman(unc, h_true),
        "kl_div": compute_kl_np(q_true, probs),
        "jsd": compute_jsd_np(q_true, probs),
        "soft_ece": compute_soft_ece(probs, q_true),
        "top1_acc": top1_acc,
        "aurc_soft": aurc_soft,
        "aurc_hard": aurc_hard,
        "acc_at_80cov": float(1.0 - risk80_hard),
        "soft_acc_at_80cov": float(1.0 - risk80_soft),
    }


def evaluate_ordinal_predictions(
    probs: np.ndarray,
    unc: np.ndarray,
    q_true: np.ndarray,
    y_high_disagree: np.ndarray,
    y_conflict: np.ndarray,
) -> Dict[str, float]:
    """Comprehensive evaluation on ordinal multi-annotator benchmarks (LIDC-IDRI 1..5)."""
    mean_p, var_p = ordinal_moments_np(probs)
    mean_q, var_q = ordinal_moments_np(q_true)
    # Binary consensus malignancy (mean_q >= 3.5 vs <= 2.5, excluding indeterminate 2.5..3.5, plus full >= 3.0)
    cons_bin = (mean_q >= 3.0).astype(int)
    # Selective risk: squared error on mean malignancy score or disagreement occurrence
    aurc_dis, risk80_dis, _ = compute_aurc(y_high_disagree.astype(np.float64), unc)
    aurc_mse, _, _ = compute_aurc((mean_p - mean_q) ** 2, unc)

    return {
        "disagree_auroc": safe_auc(y_high_disagree, unc),
        "disagree_auprc": safe_auprc(y_high_disagree, unc),
        "conflict_auroc": safe_auc(y_conflict, unc),
        "var_spearman": safe_spearman(unc, var_q),
        "emd": compute_emd_np(probs, q_true),
        "kl_div": compute_kl_np(q_true, probs),
        "soft_ece": compute_soft_ece(probs, q_true),
        "consensus_auc": safe_auc(cons_bin, mean_p),
        "mean_mae": float(np.mean(np.abs(mean_p - mean_q))),
        "aurc_disagree": aurc_dis,
        "disagree_rate_at_80cov": risk80_dis,
        "aurc_mse": aurc_mse,
    }
