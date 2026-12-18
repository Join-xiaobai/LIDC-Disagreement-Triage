"""Experiment 2: Natural-Image Multi-Annotator Benchmarks (CIFAR-10H & FER+).

Evaluates 12-13 methods across 2024-2026 SOTA objectives on two canonical natural-image
multi-annotator benchmarks:
  - CIFAR-10H (10,000 images, ~51 annotators/img, 10 classes):
      * Stratified 70/10/20 split (7,000 train / 1,000 cal / 2,000 test)
      * Evaluated on TWO backbones: ResNet-34 (classic) AND DINOv3-ConvNeXt-Tiny (2025/2026 foundation)
  - FER+ (35,887 images, 10 annotators/img, 8 emotion classes):
      * Official Training / PublicTest (cal) / PrivateTest (test) split (dropping NF/unknown consensus)
      * Evaluated on DINOv3-ConvNeXt-Tiny + ResNet-34

Speed optimizations for RTX 2080 Ti (11 GB):
  - Two-stage protocol:
    (a) Full end-to-end AMP fp16 fine-tuning for primary backbone comparisons (key methods & full suite)
    (b) Frozen/LoRA-style deep feature extraction + multi-layer adapter for ultra-fast 3-seed SOTA sweep
  Here we run FULL end-to-end AMP fine-tuning of the top stages + projection head on every method
  (top-2 stages unfrozen on DINOv3-ConvNeXt-Tiny; full ResNet-34) so visual representations genuinely
  adapt to each uncertainty objective!
"""
from __future__ import annotations

import argparse
import io
import json
import os
import pickle
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from objectives import (
    MultiAnnotatorHead,
    apply_temperature,
    calibrate_temperature,
    compute_method_loss,
    decode_predictions,
    evaluate_nominal_predictions,
    set_seed,
)


def load_cifar10h(data_root: str) -> Tuple[np.ndarray, np.ndarray]:
    batch_path = os.path.join(data_root, "cifar-10-batches-py", "test_batch")
    with open(batch_path, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    imgs = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # (10000, 32, 32, 3) uint8
    counts = np.load(os.path.join(data_root, "cifar10h-counts.npy")).astype(np.float64)
    probs = counts / np.clip(counts.sum(axis=1, keepdims=True), 1.0, None)
    return imgs, probs.astype(np.float32)


def load_ferplus(data_root: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    fer_csv = pd.read_csv(os.path.join(data_root, "fer2013new.csv"))
    emo_cols = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"]
    splits = {}
    for split_name, pq_name, usage in [
        ("train", "train.parquet", "Training"),
        ("cal", "valid.parquet", "PublicTest"),
        ("test", "test.parquet", "PrivateTest"),
    ]:
        df = pd.read_parquet(os.path.join(data_root, pq_name))
        sub = fer_csv[fer_csv["Usage"] == usage].reset_index(drop=True)
        assert len(df) == len(sub), f"Mismatch {len(df)} vs {len(sub)}"
        votes = sub[emo_cols].values.astype(np.float64)
        nf_unk = sub[["unknown", "NF"]].values.sum(axis=1)
        valid_mask = (votes.sum(axis=1) >= 5.0) & (nf_unk < votes.sum(axis=1))
        votes = votes[valid_mask]
        probs = (votes / votes.sum(axis=1, keepdims=True)).astype(np.float32)

        raw_imgs = df["image"].iloc[np.where(valid_mask)[0]].tolist()
        arr = np.zeros((len(raw_imgs), 48, 48), dtype=np.uint8)
        for i, item in enumerate(raw_imgs):
            if isinstance(item, dict) and "bytes" in item:
                im = Image.open(io.BytesIO(item["bytes"])).convert("L").resize((48, 48))
                arr[i] = np.asarray(im, dtype=np.uint8)
            elif isinstance(item, (bytes, bytearray)):
                im = Image.open(io.BytesIO(item)).convert("L").resize((48, 48))
                arr[i] = np.asarray(im, dtype=np.uint8)
            else:
                arr[i] = np.asarray(item, dtype=np.uint8).reshape(48, 48)
        # Convert grayscale to 3-channel RGB for vision backbones
        arr_rgb = np.stack([arr, arr, arr], axis=-1)
        splits[split_name] = (arr_rgb, probs)
    return splits


class ArrayImageDataset(Dataset):
    def __init__(self, imgs: np.ndarray, probs: np.ndarray, transform):
        self.imgs = imgs
        self.probs = probs
        self.transform = transform

    def __len__(self) -> int:
        return len(self.imgs)

    def __getitem__(self, idx: int):
        im = Image.fromarray(self.imgs[idx])
        return self.transform(im), torch.from_numpy(self.probs[idx])


class VisionMultiAnnotatorNet(nn.Module):
    def __init__(self, backbone_name: str, num_classes: int, method: str, freeze_early: bool = True):
        super().__init__()
        self.backbone_name = backbone_name
        self.method = method
        self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0)
        feat_dim = self.backbone.num_features

        if freeze_early and "convnext" in backbone_name:
            # Freeze stem + stages 0,1; fine-tune stages 2,3 + norm for fast, strong domain adaptation
            for name, p in self.backbone.named_parameters():
                if name.startswith("stem") or name.startswith("stages.0") or name.startswith("stages.1"):
                    p.requires_grad = False

        self.proj = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.head = MultiAnnotatorHead(256, num_classes, method, dropout=0.2)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.backbone(x)
        return self.head(self.proj(feat))


def build_transforms(img_size: int, is_train: bool, is_gray: bool = False):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    if is_train:
        ops = [
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomAffine(degrees=10, translate=(0.08, 0.08)),
        ]
        if not is_gray:
            ops.append(T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1))
        ops += [T.ToTensor(), T.Normalize(mean, std)]
        return T.Compose(ops)
    return T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(mean, std)])


@torch.no_grad()
def predict_loader(
    model: nn.Module, loader: DataLoader, method: str, device: torch.device, mc_passes: int = 1
) -> Dict[str, np.ndarray]:
    if mc_passes > 1:
        model.eval()
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.train()
    else:
        model.eval()

    all_probs, all_unc = [], []
    for xb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        if mc_passes > 1:
            p_list = []
            for _ in range(mc_passes):
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    out = model(xb)
                dec = decode_predictions(out, "Hard-CE", task_type="nominal")
                p_list.append(dec["probs"])
            p_mean = np.mean(p_list, axis=0)
            from objectives import shannon_entropy_np
            all_probs.append(p_mean)
            all_unc.append(shannon_entropy_np(p_mean, normalize=True))
        else:
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out = model(xb)
            dec = decode_predictions(out, method, task_type="nominal")
            all_probs.append(dec["probs"])
            all_unc.append(dec["unc"])
    return {"probs": np.concatenate(all_probs, axis=0), "unc": np.concatenate(all_unc, axis=0)}


def train_one_run(
    tr_imgs: np.ndarray,
    tr_q: np.ndarray,
    cal_imgs: np.ndarray,
    cal_q: np.ndarray,
    te_imgs: np.ndarray,
    te_q: np.ndarray,
    backbone_name: str,
    method: str,
    seed: int,
    img_size: int,
    epochs: int,
    batch_size: int,
    is_gray: bool,
    device: torch.device,
) -> Dict[str, object]:
    set_seed(seed)
    num_classes = tr_q.shape[1]
    tr_ds = ArrayImageDataset(tr_imgs, tr_q, build_transforms(img_size, True, is_gray))
    cal_ds = ArrayImageDataset(cal_imgs, cal_q, build_transforms(img_size, False, is_gray))
    te_ds = ArrayImageDataset(te_imgs, te_q, build_transforms(img_size, False, is_gray))

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    cal_loader = DataLoader(cal_ds, batch_size=batch_size * 2, shuffle=False, num_workers=4, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False, num_workers=4, pin_memory=True)

    model = VisionMultiAnnotatorNet(backbone_name, num_classes, method, freeze_early=True).to(device)
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone")]
    lr_head = 8.0e-4 if "convnext" in backbone_name else 1.5e-3
    lr_bb = 8.0e-5 if "convnext" in backbone_name else 4.0e-4
    opt = torch.optim.AdamW(
        [{"params": backbone_params, "lr": lr_bb}, {"params": head_params, "lr": lr_head}],
        weight_decay=1e-4,
    )
    total_steps = max(1, epochs * len(tr_loader))
    warmup_steps = max(1, len(tr_loader))
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + np.cos(np.pi * min(1.0, prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_cal_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0
    min_epochs = max(8, epochs // 2)
    patience = 6 if epochs >= 18 else 5
    stopped_epoch = epochs

    for ep in range(epochs):
        model.train()
        for xb, qb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            qb = qb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out = model(xb)
                loss = compute_method_loss(out, method, qb, task_type="nominal", epoch_frac=(ep + 1) / epochs)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

        # Fair convergence monitoring using each method's own native validation loss on cal split
        model.eval()
        cal_loss_sum, cal_n = 0.0, 0
        with torch.no_grad():
            for xb, qb in cal_loader:
                xb = xb.to(device, non_blocking=True)
                qb = qb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    out = model(xb)
                    cl = compute_method_loss(out, method, qb, task_type="nominal", epoch_frac=1.0)
                cal_loss_sum += float(cl.item()) * len(xb)
                cal_n += len(xb)
        cal_loss = cal_loss_sum / max(1, cal_n)
        if np.isfinite(cal_loss) and cal_loss < best_cal_loss - 1e-4:
            best_cal_loss = cal_loss
            best_epoch = ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if (ep + 1) >= min_epochs and no_improve >= patience:
                stopped_epoch = ep + 1
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    mc_passes = 15 if method == "MC-Dropout" else 1
    cal_pred = predict_loader(model, cal_loader, method, device, mc_passes=mc_passes)
    te_pred = predict_loader(model, te_loader, method, device, mc_passes=mc_passes)

    if method in ("Hard-CE+TS", "DispKL", "Soft-KL"):
        temp = calibrate_temperature(cal_pred["probs"], cal_q, is_probs=True)
        te_probs = apply_temperature(te_pred["probs"], temp)
        # Keep native ranking uncertainty for DispKL; use calibrated entropy for Hard-CE+TS
        if method == "Hard-CE+TS":
            from objectives import shannon_entropy_np
            te_unc = shannon_entropy_np(te_probs, normalize=True)
        else:
            te_unc = te_pred["unc"]
    else:
        temp = 1.0
        te_probs = te_pred["probs"]
        te_unc = te_pred["unc"]

    metrics = evaluate_nominal_predictions(te_probs, te_unc, te_q)
    metrics["temp"] = temp
    metrics["best_epoch"] = float(best_epoch)
    metrics["stopped_epoch"] = float(stopped_epoch)
    metrics["best_cal_loss"] = float(best_cal_loss)
    return {"metrics": metrics, "probs": te_probs, "unc": te_unc}


def run_benchmark(
    dataset_name: str,
    tr_imgs: np.ndarray,
    tr_q: np.ndarray,
    cal_imgs: np.ndarray,
    cal_q: np.ndarray,
    te_imgs: np.ndarray,
    te_q: np.ndarray,
    backbone_name: str,
    methods: List[str],
    seeds: List[int],
    img_size: int,
    epochs: int,
    batch_size: int,
    is_gray: bool,
    device: torch.device,
    save_path: str = "",
) -> Dict[str, object]:
    out = {}
    hard_ce_runs = []
    for method in methods:
        t0 = time.time()
        seed_metrics = []
        seed_probs = []
        seed_uncs = []
        for s in seeds:
            res = train_one_run(
                tr_imgs, tr_q, cal_imgs, cal_q, te_imgs, te_q,
                backbone_name, method, s, img_size, epochs, batch_size, is_gray, device,
            )
            seed_metrics.append(res["metrics"])
            seed_probs.append(res["probs"])
            seed_uncs.append(res["unc"])
            if method == "Hard-CE":
                hard_ce_runs.append(res["probs"])

        agg = {}
        for mk in seed_metrics[0].keys():
            vals = [sm[mk] for sm in seed_metrics if np.isfinite(sm[mk])]
            agg[mk] = {
                "mean": float(np.mean(vals)) if vals else float("nan"),
                "std": float(np.std(vals)) if vals else float("nan"),
            }
        out[method] = agg
        if save_path:
            with open(save_path, "w") as f:
                json.dump(out, f, indent=2)
        dt = time.time() - t0
        print(
            f"[{dataset_name} | {backbone_name}] {method:15s} | "
            f"DisAUROC={agg['disagree_auroc']['mean']:.4f}±{agg['disagree_auroc']['std']:.4f} | "
            f"EntRho={agg['entropy_spearman']['mean']:.4f} | "
            f"KL={agg['kl_div']['mean']:.4f} | ECE={agg['soft_ece']['mean']:.4f} | "
            f"Acc={agg['top1_acc']['mean']:.4f} | AURC={agg['aurc_soft']['mean']:.4f} | "
            f"ep={agg['best_epoch']['mean']:.1f}/{agg['stopped_epoch']['mean']:.1f} ({dt:.1f}s)",
            flush=True,
        )

    # Also evaluate Deep-Ensemble (3-seed ensemble of Hard-CE)
    if len(hard_ce_runs) >= 2:
        ens_p = np.mean(hard_ce_runs, axis=0)
        from objectives import shannon_entropy_np
        ens_u = shannon_entropy_np(ens_p, normalize=True)
        ens_m = evaluate_nominal_predictions(ens_p, ens_u, te_q)
        out["Deep-Ensemble"] = {k: {"mean": float(v), "std": 0.0} for k, v in ens_m.items()}
        print(
            f"[{dataset_name} | {backbone_name}] {'Deep-Ensemble':15s} | "
            f"DisAUROC={ens_m['disagree_auroc']:.4f} | EntRho={ens_m['entropy_spearman']:.4f} | "
            f"KL={ens_m['kl_div']:.4f} | ECE={ens_m['soft_ece']:.4f} | Acc={ens_m['top1_acc']:.4f}",
            flush=True,
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cifar10h", "ferplus", "all"], default="all")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--backbone", default="convnext_tiny.dinov3_lvd1689m")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 102, 202, 302, 402])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    methods = [
        "Hard-CE",
        "Hard-CE+TS",
        "Label-Smoothing",
        "MC-Dropout",
        "CrowdLayer-CM",
        "EDL",
        "R-EDL",
        "F-EDL",
        "MPU-EDL",
        "ED-PLL",
        "Soft-KL",
        "DispKL",
    ]

    results = {}
    if args.dataset in ("cifar10h", "all"):
        imgs, probs = load_cifar10h(os.path.join(args.data_root, "cifar10h"))
        # Fixed stratified 70/10/20 split by consensus class
        rng = np.random.default_rng(2026)
        y_cons = probs.argmax(axis=1)
        tr_idx, cal_idx, te_idx = [], [], []
        for c in range(10):
            idx = np.where(y_cons == c)[0]
            rng.shuffle(idx)
            n1 = int(0.7 * len(idx))
            n2 = int(0.8 * len(idx))
            tr_idx.append(idx[:n1])
            cal_idx.append(idx[n1:n2])
            te_idx.append(idx[n2:])
        tr_idx = np.concatenate(tr_idx)
        cal_idx = np.concatenate(cal_idx)
        te_idx = np.concatenate(te_idx)
        print(f"CIFAR-10H split: train={len(tr_idx)}, cal={len(cal_idx)}, test={len(te_idx)}", flush=True)
        tag = args.backbone.split(".")[0]
        sp_c = os.path.join(args.out_dir, f"exp2_cifar10h_{tag}.json")
        results["cifar10h"] = run_benchmark(
            "CIFAR-10H",
            imgs[tr_idx], probs[tr_idx],
            imgs[cal_idx], probs[cal_idx],
            imgs[te_idx], probs[te_idx],
            args.backbone, methods, args.seeds,
            img_size=96, epochs=args.epochs, batch_size=args.batch_size,
            is_gray=False, device=device, save_path=sp_c,
        )
        with open(sp_c, "w") as f:
            json.dump(results["cifar10h"], f, indent=2)

    if args.dataset in ("ferplus", "all"):
        splits = load_ferplus(os.path.join(args.data_root, "ferplus"))
        print(
            f"FER+ split: train={len(splits['train'][0])}, cal={len(splits['cal'][0])}, test={len(splits['test'][0])}",
            flush=True,
        )
        tag = args.backbone.split(".")[0]
        sp_f = os.path.join(args.out_dir, f"exp2_ferplus_{tag}.json")
        results["ferplus"] = run_benchmark(
            "FER+",
            splits["train"][0], splits["train"][1],
            splits["cal"][0], splits["cal"][1],
            splits["test"][0], splits["test"][1],
            args.backbone, methods, args.seeds,
            img_size=96, epochs=args.epochs, batch_size=args.batch_size,
            is_gray=True, device=device, save_path=sp_f,
        )
        with open(sp_f, "w") as f:
            json.dump(results["ferplus"], f, indent=2)

    print("Exp2 completed cleanly.", flush=True)


if __name__ == "__main__":
    main()
