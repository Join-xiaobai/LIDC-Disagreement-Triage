"""Experiment 5 (GPU-Ready): Single-GPU Latency, Lambda Sensitivity Sweep, and Curve Data.

Run on a single GPU once available to populate all `[TBD: GPU]` placeholders in the
CVIU manuscript and Supplementary Material:
  1. Exact single-GPU inference latency (ms/sample, median over 200 synced runs)
     across all 9 LIDC architectures, key MGA-Net objectives, and 3 natural backbones.
  2. 5-seed dispersion-weight sensitivity sweep (lambda_disp in {0.10, 0.20, 0.60, 1.00})
     on LIDC-IDRI Swin-Tiny MGA-Net (complementing verified 0.00 Soft-KL & 0.35 DispKL).
  3. Per-sample test-set probabilities and uncertainties on LIDC-IDRI (and optionally
     CIFAR-10H) for Hard-CE, EDL, R-EDL, F-EDL, Soft-KL, and DispKL to plot 600 DPI
     Reliability Diagrams and Selective Risk-Coverage Curves (Fig. S1).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)

import exp2_natural_benchmarks as exp2
import exp3_lidc_mganet_sota as exp3
import objectives as obj


def benchmark_gpu_latency(model: torch.nn.Module, inputs: tuple, passes: int = 1, warmup: int = 40, iters: int = 200) -> float:
    model.eval()
    times_ms = []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=True):
        for _ in range(warmup):
            for _ in range(passes):
                _ = model(*inputs)
        torch.cuda.synchronize()
        for _ in range(iters):
            t0 = time.perf_counter()
            for _ in range(passes):
                _ = model(*inputs)
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times_ms))


def run_latency_suite(device: torch.device) -> Dict[str, object]:
    out = {"gpu_name": torch.cuda.get_device_name(device), "lidc_architectures_ms": {}, "lidc_objectives_ms": {}, "natural_backbones_ms": {}}
    views = torch.randn(1, 3, 3, 64, 64, device=device)
    masks = torch.ones(1, 3, 1, 64, 64, device=device)
    vol = torch.randn(1, 2, 32, 32, 32, device=device)
    rad = torch.randn(1, 38, device=device)
    lidc_in = (views, masks, vol, rad)

    for arch in [
        "radiomics_38", "3d_resnetlite", "25d_resnet34d", "25d_convnextv2",
        "25d_dinov3", "25d_swin_tiny", "mga_visual_ring", "mga_visual_3d", "mga_full",
    ]:
        m = exp3.MGANet(arch_mode=arch, method="DispKL", rad_dim=38, num_classes=5).to(device)
        ms = benchmark_gpu_latency(m, lidc_in, passes=1)
        out["lidc_architectures_ms"][arch] = round(ms, 3)
        print(f"[Latency Arch] {arch:16s}: {ms:.3f} ms/sample", flush=True)
        del m
        torch.cuda.empty_cache()

    for meth, p in [
        ("Hard-CE", 1), ("Soft-KL", 1), ("CORAL", 1), ("CORN", 1),
        ("EDL", 1), ("R-EDL", 1), ("F-EDL", 1), ("MPU-EDL", 1),
        ("ED-PLL", 1), ("DispKL", 1), ("MC-Dropout", 15), ("Deep-Ensemble", 5),
    ]:
        m = exp3.MGANet(arch_mode="mga_full", method=meth if meth != "Deep-Ensemble" else "Hard-CE", rad_dim=38, num_classes=5).to(device)
        ms = benchmark_gpu_latency(m, lidc_in, passes=p)
        out["lidc_objectives_ms"][meth] = round(ms, 3)
        print(f"[Latency Obj ] {meth:16s} (passes={p:2d}): {ms:.3f} ms/sample", flush=True)
        del m
        torch.cuda.empty_cache()

    for key, bb, nc in [
        ("cifar10h_dinov3", "convnext_tiny.dinov3_lvd1689m", 10),
        ("cifar10h_resnet34d", "resnet34d.ra2_in1k", 10),
        ("ferplus_convnextv2", "convnextv2_tiny.fcmae_ft_in22k_in1k", 8),
    ]:
        x = torch.randn(1, 3, 96, 96, device=device)
        m = exp2.VisionMultiAnnotatorNet(bb, nc, "DispKL", freeze_early=True).to(device)
        ms = benchmark_gpu_latency(m, (x,), passes=1)
        out["natural_backbones_ms"][key] = round(ms, 3)
        print(f"[Latency Nat ] {key:20s}: {ms:.3f} ms/sample", flush=True)
        del m
        torch.cuda.empty_cache()
    return out


def make_custom_dispkl_loss(lambda_disp: float):
    orig_fn = obj.compute_method_loss

    def wrapped(out, method, q_target, task_type="nominal", epoch_frac=1.0):
        if method != "DispKL" or task_type != "ordinal":
            return orig_fn(out, method, q_target, task_type=task_type, epoch_frac=epoch_frac)
        out_f = {k: v.float() for k, v in out.items()}
        q = q_target.float()
        logits = out_f["logits"]
        log_p = F.log_softmax(logits, dim=-1)
        p = torch.exp(log_p)
        kl_loss = F.kl_div(log_p, q, reduction="batchmean")
        k = q.shape[-1]
        scores = torch.arange(1, k + 1, device=logits.device, dtype=logits.dtype)[None, :]
        mu_p = (p * scores).sum(dim=-1)
        mu_q = (q * scores).sum(dim=-1)
        var_p = (p * ((scores - mu_p.unsqueeze(-1)) ** 2)).sum(dim=-1)
        var_q = (q * ((scores - mu_q.unsqueeze(-1)) ** 2)).sum(dim=-1)
        cdf_p = torch.cumsum(p, dim=-1)
        cdf_q = torch.cumsum(q, dim=-1)
        emd_loss = torch.abs(cdf_p - cdf_q).sum(dim=-1).mean()
        disp_loss = F.smooth_l1_loss(var_p, var_q)
        mean_loss = F.smooth_l1_loss(mu_p, mu_q)
        aux_loss = F.smooth_l1_loss(out_f["disp_aux"], var_q) if "disp_aux" in out_f else 0.0
        return kl_loss + lambda_disp * disp_loss + 0.25 * emd_loss + 0.15 * mean_loss + 0.2 * aux_loss

    return wrapped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2-root", default="/root/autodl-tmp/missseq-select/topic64-lidc/v2_overhaul")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--cifar-root", default="")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 102, 202, 302, 402])
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0.10, 0.20, 0.60, 1.00])
    parser.add_argument("--epochs", type=int, default=28)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA GPU is required for exp5."
    device = torch.device("cuda")

    json_path = os.path.join(args.out_dir, "exp5_cviu_sensitivity_latency.json")
    npz_path = os.path.join(args.out_dir, "exp5_curves_data.npz")

    def save_summary():
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)

    summary: Dict[str, object] = {}
    summary["gpu_latency"] = run_latency_suite(device)
    save_summary()

    ndf = pd.read_csv(os.path.join(args.v2_root, "data", "nodules_v2.csv"))
    rdf = pd.read_csv(os.path.join(args.v2_root, "data", "lidc_ct_radiomics_v2.csv"))
    rad_cols = [c for c in rdf.columns if c.startswith("rad_")]
    df = ndf.merge(rdf, on=["nodule_id", "patient_id", "series_instance_uid"], how="inner")
    df = df[df["num_readers"] >= 2].reset_index(drop=True)
    tr_df = df[df["split"] == "train"].reset_index(drop=True)
    cal_df = df[df["split"] == "cal"].reset_index(drop=True)
    te_df = df[df["split"] == "test"].reset_index(drop=True)

    crop_cache = {}
    for p in df["crop_path"].unique():
        z = np.load(p)
        crop_cache[p] = (z["hu_64"], z["mask_64"])

    # 1. Lambda sensitivity sweep on LIDC-IDRI
    summary["lambda_sweep_lidc"] = {}
    orig_compute_loss = exp3.compute_method_loss
    for lam in args.lambdas:
        exp3.compute_method_loss = make_custom_dispkl_loss(lam)
        s_m = []
        for s in args.seeds:
            res = exp3.train_eval_lidc_run(
                tr_df, cal_df, te_df, rad_cols, "mga_full", "DispKL", s, device,
                epochs=args.epochs, batch_size=16, crop_cache=crop_cache,
            )
            s_m.append(res["metrics"])
        agg = {
            mk: {"mean": float(np.mean([m[mk] for m in s_m])), "std": float(np.std([m[mk] for m in s_m]))}
            for mk in ["disagree_auroc", "conflict_auroc", "var_spearman", "emd", "aurc_disagree", "soft_ece"]
        }
        summary["lambda_sweep_lidc"][f"{lam:.2f}"] = agg
        save_summary()
        print(
            f"[Lambda={lam:.2f}] DisAUROC={agg['disagree_auroc']['mean']:.4f}±{agg['disagree_auroc']['std']:.4f} | "
            f"Conf={agg['conflict_auroc']['mean']:.4f} | VarRho={agg['var_spearman']['mean']:.4f} | "
            f"EMD={agg['emd']['mean']:.4f} | AURC={agg['aurc_disagree']['mean']:.4f}",
            flush=True,
        )
    exp3.compute_method_loss = orig_compute_loss

    # 2. Per-sample curve data on LIDC-IDRI (mean over 5 seeds)
    q_te_lidc = np.stack([exp3.parse_ratings_to_dist(v) for v in te_df["malignancy_ratings"].values])
    y_dis_lidc = te_df["malignancy_high_disagreement"].values.astype(int)
    curves_payload = {"lidc_q_true": q_te_lidc, "lidc_y_dis": y_dis_lidc}
    summary["curves_lidc_sanity"] = {}
    for meth in ["Hard-CE", "EDL", "R-EDL", "F-EDL", "Soft-KL", "DispKL"]:
        p_runs, u_runs, m_runs = [], [], []
        for s in args.seeds:
            res = exp3.train_eval_lidc_run(
                tr_df, cal_df, te_df, rad_cols, "mga_full", meth, s, device,
                epochs=args.epochs, batch_size=16, crop_cache=crop_cache,
            )
            p_runs.append(res["probs"])
            u_runs.append(res["unc"])
            m_runs.append(res["metrics"])
        curves_payload[f"lidc_{meth}_probs"] = np.mean(p_runs, axis=0)
        curves_payload[f"lidc_{meth}_unc"] = np.mean(u_runs, axis=0)
        summary["curves_lidc_sanity"][meth] = {
            "disagree_auroc_mean": float(np.mean([m["disagree_auroc"] for m in m_runs])),
            "soft_ece_mean": float(np.mean([m["soft_ece"] for m in m_runs])),
            "aurc_disagree_mean": float(np.mean([m["aurc_disagree"] for m in m_runs])),
        }
        np.savez_compressed(npz_path, **curves_payload)
        save_summary()
        print(f"[Curves LIDC] Saved {meth} (DisAUROC={summary['curves_lidc_sanity'][meth]['disagree_auroc_mean']:.4f})", flush=True)

    # Optional CIFAR-10H curves if cifar_root is provided
    if args.cifar_root and os.path.isdir(args.cifar_root):
        imgs, probs = exp2.load_cifar10h(args.cifar_root)
        rng = np.random.default_rng(2026)
        y_cons = probs.argmax(axis=1)
        tr_i, cal_i, te_i = [], [], []
        for c in range(10):
            idx = np.where(y_cons == c)[0]
            rng.shuffle(idx)
            tr_i.append(idx[: int(0.7 * len(idx))])
            cal_i.append(idx[int(0.7 * len(idx)) : int(0.8 * len(idx))])
            te_i.append(idx[int(0.8 * len(idx)) :])
        tr_i, cal_i, te_i = np.concatenate(tr_i), np.concatenate(cal_i), np.concatenate(te_i)
        curves_payload["cifar_q_true"] = probs[te_i]
        summary["curves_cifar_sanity"] = {}
        for meth in ["Hard-CE", "EDL", "R-EDL", "F-EDL", "Soft-KL", "DispKL"]:
            res = exp2.train_one_run(
                imgs[tr_i], probs[tr_i], imgs[cal_i], probs[cal_i], imgs[te_i], probs[te_i],
                "convnext_tiny.dinov3_lvd1689m", meth, 42, 96, 20, 128, False, device,
            )
            curves_payload[f"cifar_{meth}_probs"] = res["probs"]
            curves_payload[f"cifar_{meth}_unc"] = res["unc"]
            summary["curves_cifar_sanity"][meth] = {
                "disagree_auroc": float(res["metrics"]["disagree_auroc"]),
                "soft_ece": float(res["metrics"]["soft_ece"]),
                "aurc_soft": float(res["metrics"]["aurc_soft"]),
            }
            np.savez_compressed(npz_path, **curves_payload)
            save_summary()
            print(f"[Curves CIFAR-10H] Saved {meth} (DisAUROC={res['metrics']['disagree_auroc']:.4f})", flush=True)

    save_summary()
    np.savez_compressed(npz_path, **curves_payload)
    print("Exp5 completed cleanly.", flush=True)


if __name__ == "__main__":
    main()
