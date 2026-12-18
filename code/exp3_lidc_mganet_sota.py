"""Experiment 3: Upgraded LIDC-IDRI Volumetric CT Suite (MGA-Net + 2025-2026 SOTA + LOMO + External).

Solves the pure-CT visual bottleneck and benchmarks against 2024-2026 SOTA:
  Part A — Visual Architecture & Cross-Modal Fusion Upgrade (3 seeds, exact patient-level split):
    1. Radiomics-38 (Tabular MLP, DispKL)
    2. 3D ResNetLite (Vanilla 3D CNN, DispKL)
    3. 2.5D ResNet34d (Legacy 2.5D CNN, DispKL)
    4. 2.5D Swin-Tiny (Hierarchical ViT, DispKL)
    5. 2.5D ConvNeXt-V2-Tiny (FCMAE pretrained, DispKL)
    6. 2.5D DINOv3-ConvNeXt-Tiny (2025/2026 LVD-1689M foundation encoder, DispKL)
    7. MGA-Net (Ours): Multi-Scale Gated Cross-Modal Attention Fusion combining
       2.5D DINOv3-ConvNeXt-Tiny (Tri-planar + Mask-Guided Core/Boundary-Ring) +
       3D Multi-Scale Volumetric CNN + 3D Morphological Priors (Radiomics-38).
       Also includes component ablation (Visual-Only -> +MaskRing -> +3D -> Full MGA-Net).
  Part B — Full 2024-2026 SOTA Uncertainty Objective Benchmark on MGA-Net (3 seeds):
    Hard-CE, Hard-CE+TS, CORAL, CORN, MC-Dropout, Deep-Ensemble, CrowdLayer-CM,
    EDL, R-EDL (ICLR'24), F-EDL (NeurIPS'24/25), MPU-EDL (ICML'25/26),
    ED-PLL (CVPR'26), Soft-KL, DispKL (Ours) + patient-clustered bootstrap p-values.
  Part C — 4-Vendor Leave-One-Manufacturer-Out (LOMO) + Zero-Shot External Validation
    on SPIE-AAPM LUNGx (73 nodules) & NSCLC-Radiomics-Interobserver1 (21 tumors).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from objectives import (
    MultiAnnotatorHead,
    apply_temperature,
    calibrate_temperature,
    compute_method_loss,
    decode_predictions,
    evaluate_ordinal_predictions,
    ordinal_moments_np,
    patient_clustered_bootstrap_diff,
    safe_auc,
    safe_spearman,
    set_seed,
)


def parse_ratings_to_dist(val) -> np.ndarray:
    if isinstance(val, str):
        arr = ast.literal_eval(val)
    else:
        arr = list(val)
    counts = np.zeros(5, dtype=np.float32)
    for r in arr:
        idx = int(round(float(r))) - 1
        if 0 <= idx < 5:
            counts[idx] += 1.0
    s = counts.sum()
    return counts / s if s > 0 else np.ones(5, dtype=np.float32) / 5.0


def hu_to_3windows(sl: np.ndarray) -> np.ndarray:
    """Lung [-1000,400], Soft-tissue [-160,240], High-contrast [-600,200] -> [3, H, W] in [0,1]."""
    w1 = np.clip((sl + 1000.0) / 1400.0, 0.0, 1.0)
    w2 = np.clip((sl + 160.0) / 400.0, 0.0, 1.0)
    w3 = np.clip((sl + 600.0) / 800.0, 0.0, 1.0)
    return np.stack([w1, w2, w3], axis=0).astype(np.float32)


def load_crop_views(npz_path: str, augment: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return:
       - views_25d: (3, 3, 64, 64) orthogonal axial/coronal/sagittal 3-window slices
       - ring_25d:  (3, 3, 64, 64) mask-guided core/boundary-ring contextual slices
       - vol_3d:    (2, 32, 32, 32) downsampled 3D HU + consensus mask tensor
    """
    z = np.load(npz_path)
    hu = z["hu_64"].astype(np.float32)
    mask = z["mask_64"].astype(np.float32)

    if augment:
        if np.random.rand() < 0.5:
            hu = hu[::-1].copy()
            mask = mask[::-1].copy()
        if np.random.rand() < 0.5:
            hu = hu[:, ::-1].copy()
            mask = mask[:, ::-1].copy()
        if np.random.rand() < 0.5:
            hu = hu[:, :, ::-1].copy()
            mask = mask[:, :, ::-1].copy()
        krot = np.random.randint(0, 4)
        if krot > 0:
            hu = np.rot90(hu, krot, axes=(1, 2)).copy()
            mask = np.rot90(mask, krot, axes=(1, 2)).copy()
        hu = hu + np.random.normal(0.0, 12.0, size=hu.shape).astype(np.float32)

    mid = hu.shape[0] // 2
    ax = hu_to_3windows(hu[mid])
    co = hu_to_3windows(hu[:, mid, :])
    sa = hu_to_3windows(hu[:, :, mid])
    views = np.stack([ax, co, sa], axis=0)  # (3, 3, 64, 64)

    # Mask-guided boundary-ring encoding: [lung HU, masked core HU, dilated rim - core]
    # Pure numpy 3x3 morphological dilation on 2D slices for zero external overhead
    def ring_channels(sl_hu, sl_m):
        w_lung = np.clip((sl_hu + 1000.0) / 1400.0, 0.0, 1.0)
        pad = np.pad(sl_m, 2, mode="constant")
        dil = np.maximum.reduce(
            [pad[i : i + 64, j : j + 64] for i in range(5) for j in range(5)]
        )
        rim = np.clip(dil - sl_m, 0.0, 1.0)
        return np.stack([w_lung * sl_m, w_lung * rim, sl_m], axis=0).astype(np.float32)

    r_ax = ring_channels(hu[mid], mask[mid])
    r_co = ring_channels(hu[:, mid, :], mask[:, mid, :])
    r_sa = ring_channels(hu[:, :, mid], mask[:, :, mid])
    rings = np.stack([r_ax, r_co, r_sa], axis=0)  # (3, 3, 64, 64)

    # 3D volume (2, 32, 32, 32)
    hu_ds = np.clip((hu[::2, ::2, ::2] + 1000.0) / 1400.0, 0.0, 1.0)
    m_ds = mask[::2, ::2, ::2]
    vol3d = np.stack([hu_ds, m_ds], axis=0).astype(np.float32)
    return views, rings, vol3d


class LIDCMultiModalDataset(Dataset):
    def __init__(
        self,
        crop_paths: List[str],
        rad_feats: np.ndarray,
        targets: Optional[np.ndarray] = None,
        augment: bool = False,
        crop_cache: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
        use_images: bool = True,
    ):
        self.crop_paths = crop_paths
        self.rad_feats = rad_feats.astype(np.float32)
        self.targets = targets.astype(np.float32) if targets is not None else None
        self.augment = augment
        self.crop_cache = crop_cache
        self.use_images = use_images

    def __len__(self) -> int:
        return len(self.crop_paths)

    def __getitem__(self, idx: int):
        if not self.use_images:
            views = np.zeros((3, 3, 4, 4), dtype=np.float32)
            masks_25d = np.zeros((3, 1, 4, 4), dtype=np.float32)
            vol3d = np.zeros((2, 4, 4, 4), dtype=np.float32)
        else:
            p = self.crop_paths[idx]
            if self.crop_cache is not None and p in self.crop_cache:
                hu_i16, m_u8 = self.crop_cache[p]
            else:
                z = np.load(p)
                hu_i16, m_u8 = z["hu_64"], z["mask_64"]
            hu = hu_i16.astype(np.float32)
            mask = m_u8.astype(np.float32)
            if self.augment:
                if np.random.rand() < 0.5:
                    hu, mask = hu[::-1].copy(), mask[::-1].copy()
                if np.random.rand() < 0.5:
                    hu, mask = hu[:, ::-1].copy(), mask[:, ::-1].copy()
                if np.random.rand() < 0.5:
                    hu, mask = hu[:, :, ::-1].copy(), mask[:, :, ::-1].copy()
                krot = np.random.randint(0, 4)
                if krot > 0:
                    hu = np.rot90(hu, krot, axes=(1, 2)).copy()
                    mask = np.rot90(mask, krot, axes=(1, 2)).copy()
                hu = hu + np.random.normal(0.0, 12.0, size=hu.shape).astype(np.float32)
            mid = hu.shape[0] // 2
            views = np.stack(
                [hu_to_3windows(hu[mid]), hu_to_3windows(hu[:, mid, :]), hu_to_3windows(hu[:, :, mid])],
                axis=0,
            )
            masks_25d = np.stack([mask[mid], mask[:, mid, :], mask[:, :, mid]], axis=0)[:, None, :, :].astype(np.float32)
            vol3d = np.stack(
                [np.clip((hu[::2, ::2, ::2] + 1000.0) / 1400.0, 0.0, 1.0), mask[::2, ::2, ::2]],
                axis=0,
            ).astype(np.float32)

        item = (
            torch.from_numpy(views),
            torch.from_numpy(masks_25d),
            torch.from_numpy(vol3d),
            torch.from_numpy(self.rad_feats[idx]),
        )
        if self.targets is not None:
            return item + (torch.from_numpy(self.targets[idx]),)
        return item


class ResBlock3D(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_c)
        self.conv2 = nn.Conv3d(out_c, out_c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_c)
        self.short = (
            nn.Sequential(nn.Conv3d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm3d(out_c))
            if (stride != 1 or in_c != out_c)
            else nn.Identity()
        )

    def forward(self, x):
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.gelu(h + self.short(x))


class Branch3DEncoder(nn.Module):
    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(2, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(24),
            nn.GELU(),
            ResBlock3D(24, 48, stride=2),
            ResBlock3D(48, 96, stride=2),
            ResBlock3D(96, out_dim, stride=2),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
        )

    def forward(self, x):
        return self.net(x)


class MGANet(nn.Module):
    """Multi-Scale Gated Cross-Modal Attention Network for 3D Volumetric Multi-Annotator Ambiguity."""

    def __init__(
        self,
        arch_mode: str,
        method: str,
        rad_dim: int = 38,
        num_classes: int = 5,
        backbone_name: str = "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k",
    ):
        super().__init__()
        self.arch_mode = arch_mode
        self.method = method
        self.backbone_name = backbone_name
        d_model = 192

        self.use_25d = arch_mode in (
            "25d_resnet34d",
            "25d_swin_tiny",
            "25d_convnextv2",
            "25d_dinov3",
            "mga_visual_ring",
            "mga_visual_3d",
            "mga_full",
        )
        self.use_ring = arch_mode in ("mga_visual_ring", "mga_visual_3d", "mga_full")
        self.use_3d = arch_mode in ("3d_resnetlite", "mga_visual_3d", "mga_full")
        self.use_rad = arch_mode in ("radiomics_38", "mga_full")

        if self.use_25d:
            bb_map = {
                "25d_resnet34d": "resnet34d.ra2_in1k",
                "25d_swin_tiny": "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k",
                "25d_convnextv2": "convnextv2_tiny.fcmae_ft_in22k_in1k",
                "25d_dinov3": "convnext_tiny.dinov3_lvd1689m",
            }
            bb = bb_map.get(arch_mode, backbone_name)
            self.bb_actual = bb
            self.backbone = timm.create_model(bb, pretrained=True, num_classes=0)
            # Freeze early stages of large pretrained backbones to prevent overfitting on 1,313 nodules
            if "convnext" in bb:
                for n, p in self.backbone.named_parameters():
                    if n.startswith("stem") or n.startswith("stages.0") or n.startswith("stages.1"):
                        p.requires_grad = False
            elif "swin" in bb:
                for n, p in self.backbone.named_parameters():
                    if n.startswith("patch_embed") or n.startswith("layers.0") or n.startswith("layers.1"):
                        p.requires_grad = False
            fdim = self.backbone.num_features
            self.proj_25d = nn.Sequential(nn.Linear(fdim, d_model), nn.LayerNorm(d_model), nn.GELU())
            self.view_attn = nn.Linear(d_model, 1)

        if self.use_ring:
            self.ring_enc = nn.Sequential(
                nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(128, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )

        if self.use_3d:
            self.enc_3d = Branch3DEncoder(out_dim=d_model)

        if self.use_rad:
            self.rad_enc = nn.Sequential(
                nn.Linear(rad_dim, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.30),
                nn.Linear(128, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(0.20),
            )

        n_tokens = int(self.use_25d) + int(self.use_ring) + int(self.use_3d) + int(self.use_rad)
        if n_tokens > 1:
            self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.20, batch_first=True)
            self.gate_proj = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
            self.fusion_norm = nn.LayerNorm(d_model)
            self.mod_attn = nn.Linear(d_model, 1)

        self.head = MultiAnnotatorHead(d_model, num_classes, method, dropout=0.2)

    def _resize_for_bb(self, x: torch.Tensor) -> torch.Tensor:
        if "swin" in getattr(self, "bb_actual", ""):
            return F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        return F.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False)

    def forward(self, views, masks_25d, vol3d, rad) -> Dict[str, torch.Tensor]:
        tokens = []
        if self.use_25d:
            B, V, C, H, W = views.shape
            xv = self._resize_for_bb(views.view(B * V, C, H, W))
            fv = self.proj_25d(self.backbone(xv)).view(B, V, -1)
            w = F.softmax(self.view_attn(fv), dim=1)
            tokens.append((fv * w).sum(dim=1))

        if self.use_ring:
            # Fast GPU morphological boundary ring: [lung_HU * mask, lung_HU * (dilate(mask) - mask), mask]
            B, V, _, H, W = masks_25d.shape
            m_flat = masks_25d.view(B * V, 1, H, W)
            wl_flat = views[:, :, 0:1, :, :].reshape(B * V, 1, H, W)
            dil = F.max_pool2d(m_flat, kernel_size=5, stride=1, padding=2)
            rim = torch.clamp(dil - m_flat, 0.0, 1.0)
            ring_in = torch.cat([wl_flat * m_flat, wl_flat * rim, m_flat], dim=1)
            fr = self.ring_enc(ring_in).view(B, V, -1).mean(dim=1)
            tokens.append(fr)

        if self.use_3d:
            tokens.append(self.enc_3d(vol3d))

        if self.use_rad:
            tokens.append(self.rad_enc(rad))

        if len(tokens) == 1:
            fused = tokens[0]
        else:
            if self.training and len(tokens) >= 3:
                # Light modality dropout prevents tabular/auxiliary shortcut overfitting before visual branches adapt
                drop_mask = torch.rand(len(tokens), device=tokens[0].device) > 0.15
                if not drop_mask.any():
                    drop_mask[0] = True
                tokens = [t * (1.0 if keep else 0.0) for t, keep in zip(tokens, drop_mask)]
            seq = torch.stack(tokens, dim=1)  # (B, M, D)
            attn_out, _ = self.cross_attn(seq, seq, seq)
            g = self.gate_proj(torch.cat([seq, attn_out], dim=-1))
            fused_seq = self.fusion_norm(g * attn_out + (1.0 - g) * seq)
            mw = F.softmax(self.mod_attn(fused_seq), dim=1)
            fused = (fused_seq * mw).sum(dim=1)

        return self.head(fused)


@torch.no_grad()
def predict_lidc_loader(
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
    for batch in loader:
        views, rings, vol3d, rad = [t.to(device, non_blocking=True) for t in batch[:4]]
        if mc_passes > 1:
            plist = []
            for _ in range(mc_passes):
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    out = model(views, rings, vol3d, rad)
                plist.append(decode_predictions(out, "Hard-CE", task_type="ordinal")["probs"])
            pm = np.mean(plist, axis=0)
            _, var = ordinal_moments_np(pm)
            all_probs.append(pm)
            all_unc.append(var)
        else:
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out = model(views, rings, vol3d, rad)
            dec = decode_predictions(out, method, task_type="ordinal")
            all_probs.append(dec["probs"])
            all_unc.append(dec["unc"])
    return {"probs": np.concatenate(all_probs, axis=0), "unc": np.concatenate(all_unc, axis=0)}


def train_eval_lidc_run(
    tr_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    te_df: pd.DataFrame,
    rad_cols: List[str],
    arch_mode: str,
    method: str,
    seed: int,
    device: torch.device,
    epochs: int = 24,
    batch_size: int = 32,
    extra_eval_dfs: Optional[Dict[str, pd.DataFrame]] = None,
    save_ckpt_path: Optional[str] = None,
    crop_cache: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
) -> Dict[str, object]:
    set_seed(seed)
    scaler_rad = StandardScaler()
    X_tr_rad = scaler_rad.fit_transform(np.nan_to_num(tr_df[rad_cols].values.astype(np.float32)))
    X_cal_rad = scaler_rad.transform(np.nan_to_num(cal_df[rad_cols].values.astype(np.float32)))
    X_te_rad = scaler_rad.transform(np.nan_to_num(te_df[rad_cols].values.astype(np.float32)))

    q_tr = np.stack([parse_ratings_to_dist(v) for v in tr_df["malignancy_ratings"].values])
    q_cal = np.stack([parse_ratings_to_dist(v) for v in cal_df["malignancy_ratings"].values])
    q_te = np.stack([parse_ratings_to_dist(v) for v in te_df["malignancy_ratings"].values])

    use_images = arch_mode != "radiomics_38"
    tr_ds = LIDCMultiModalDataset(tr_df["crop_path"].tolist(), X_tr_rad, q_tr, augment=True, crop_cache=crop_cache, use_images=use_images)
    cal_ds = LIDCMultiModalDataset(cal_df["crop_path"].tolist(), X_cal_rad, q_cal, augment=False, crop_cache=crop_cache, use_images=use_images)
    te_ds = LIDCMultiModalDataset(te_df["crop_path"].tolist(), X_te_rad, q_te, augment=False, crop_cache=crop_cache, use_images=use_images)

    nw = 0 if not use_images else 2
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=nw, pin_memory=True, drop_last=True)
    cal_loader = DataLoader(cal_ds, batch_size=batch_size * 2, shuffle=False, num_workers=nw, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False, num_workers=nw, pin_memory=True)

    model = MGANet(arch_mode=arch_mode, method=method, rad_dim=len(rad_cols), num_classes=5).to(device)
    bb_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone")]
    rad_head_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and (n.startswith("rad_enc") or n.startswith("head"))
    ]
    other_vis_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and not n.startswith("backbone") and not n.startswith("rad_enc") and not n.startswith("head")
    ]
    is_mga = arch_mode.startswith("mga_")
    lr_rad_head = 1.5e-3 if arch_mode == "radiomics_38" else (4.0e-4 if is_mga else 8.0e-4)
    lr_other_vis = 6.0e-4 if is_mga else 8.0e-4
    lr_bb = 8.0e-5 if (is_mga or "swin" in getattr(model, "bb_actual", "")) else 1.5e-4
    opt = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": lr_bb, "weight_decay": 2e-4},
            {"params": other_vis_params, "lr": lr_other_vis, "weight_decay": 5e-4},
            {"params": rad_head_params, "lr": lr_rad_head, "weight_decay": 1e-2 if is_mga else 2e-4},
        ],
    )
    ep_eff = 100 if arch_mode == "radiomics_38" else epochs
    warmup_ep = 2 if (arch_mode != "radiomics_38" and ep_eff >= 10) else 0
    def ep_lr_lambda(ep_idx: int) -> float:
        if warmup_ep > 0 and ep_idx < warmup_ep:
            return float(ep_idx + 1) / float(warmup_ep + 1)
        prog = float(ep_idx - warmup_ep) / float(max(1, ep_eff - warmup_ep))
        return 0.5 * (1.0 + np.cos(np.pi * min(1.0, prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=ep_lr_lambda)
    amp_scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    y_te_dis = te_df["malignancy_high_disagreement"].values.astype(int)
    y_te_conf = te_df["malignancy_direct_conflict"].values.astype(int)

    best_cal_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0
    min_epochs = 30 if arch_mode == "radiomics_38" else max(14, ep_eff // 2)
    patience = 15 if arch_mode == "radiomics_38" else 6
    stopped_epoch = ep_eff

    for ep in range(ep_eff):
        model.train()
        for views, rings, vol3d, rad, qb in tr_loader:
            views = views.to(device, non_blocking=True)
            rings = rings.to(device, non_blocking=True)
            vol3d = vol3d.to(device, non_blocking=True)
            rad = rad.to(device, non_blocking=True)
            qb = qb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out = model(views, rings, vol3d, rad)
                loss = compute_method_loss(out, method, qb, task_type="ordinal", epoch_frac=(ep + 1) / ep_eff)
            amp_scaler.scale(loss).backward()
            amp_scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            amp_scaler.step(opt)
            amp_scaler.update()
        sched.step()

        # Fair convergence monitoring via each method's own native validation loss on cal split
        model.eval()
        cal_loss_sum, cal_n = 0.0, 0
        with torch.no_grad():
            for views, rings, vol3d, rad, qb in cal_loader:
                views = views.to(device, non_blocking=True)
                rings = rings.to(device, non_blocking=True)
                vol3d = vol3d.to(device, non_blocking=True)
                rad = rad.to(device, non_blocking=True)
                qb = qb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    out = model(views, rings, vol3d, rad)
                    cl = compute_method_loss(out, method, qb, task_type="ordinal", epoch_frac=1.0)
                cal_loss_sum += float(cl.item()) * len(rad)
                cal_n += len(rad)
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
    if save_ckpt_path:
        torch.save(
            {
                "state_dict": model.state_dict(),
                "scaler_mean": scaler_rad.mean_,
                "scaler_scale": scaler_rad.scale_,
                "rad_cols": rad_cols,
                "backbone_name": getattr(model, "bb_actual", model.backbone_name),
            },
            save_ckpt_path,
        )

    mc_passes = 15 if method == "MC-Dropout" else 1
    cal_pred = predict_lidc_loader(model, cal_loader, method, device, mc_passes=mc_passes)
    te_pred = predict_lidc_loader(model, te_loader, method, device, mc_passes=mc_passes)

    if method in ("Hard-CE+TS", "Soft-KL", "DispKL"):
        temp = calibrate_temperature(cal_pred["probs"], q_cal, is_probs=True)
        te_probs = apply_temperature(te_pred["probs"], temp)
        te_unc = ordinal_moments_np(te_probs)[1] if method == "Hard-CE+TS" else te_pred["unc"]
    else:
        temp = 1.0
        te_probs = te_pred["probs"]
        te_unc = te_pred["unc"]

    metrics = evaluate_ordinal_predictions(te_probs, te_unc, q_te, y_te_dis, y_te_conf)
    metrics["temp"] = temp
    metrics["best_epoch"] = float(best_epoch)
    metrics["stopped_epoch"] = float(stopped_epoch)
    metrics["best_cal_loss"] = float(best_cal_loss)

    extra_out = {}
    if extra_eval_dfs:
        for ename, edf in extra_eval_dfs.items():
            X_e_rad = scaler_rad.transform(np.nan_to_num(edf[rad_cols].values.astype(np.float32)))
            eds = LIDCMultiModalDataset(edf["crop_path"].tolist(), X_e_rad, targets=None, augment=False, crop_cache=crop_cache, use_images=use_images)
            eloader = DataLoader(eds, batch_size=16, shuffle=False, num_workers=2)
            epred = predict_lidc_loader(model, eloader, method, device, mc_passes=mc_passes)
            ep_probs = apply_temperature(epred["probs"], temp) if method in ("Hard-CE+TS", "Soft-KL", "DispKL") else epred["probs"]
            ep_mean, ep_var = ordinal_moments_np(ep_probs)
            ep_unc = ep_var if method == "Hard-CE+TS" else epred["unc"]
            extra_out[ename] = {"probs": ep_probs, "mean": ep_mean, "unc": ep_unc}

    return {"metrics": metrics, "probs": te_probs, "unc": te_unc, "extra": extra_out}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2-root", default="./data/ct_cache")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 102, 202, 302, 402])
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--reuse-parta-json", default="")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load exact leakage-free LIDC cohort (R>=2: 1880 nodules)
    ndf = pd.read_csv(os.path.join(args.v2_root, "data", "nodules_v2.csv"))
    rdf = pd.read_csv(os.path.join(args.v2_root, "data", "lidc_ct_radiomics_v2.csv"))
    rad_cols = [c for c in rdf.columns if c.startswith("rad_")]
    df = ndf.merge(rdf, on=["nodule_id", "patient_id", "series_instance_uid"], how="inner")
    df = df[df["num_readers"] >= 2].reset_index(drop=True)

    tr_df = df[df["split"] == "train"].reset_index(drop=True)
    cal_df = df[df["split"] == "cal"].reset_index(drop=True)
    te_df = df[df["split"] == "test"].reset_index(drop=True)
    print(f"LIDC R>=2: train={len(tr_df)}, cal={len(cal_df)}, test={len(te_df)}, rad_cols={len(rad_cols)}", flush=True)

    # External cohorts
    lungx_df = pd.read_csv(os.path.join(args.v2_root, "external", "lungx", "lungx_radiomics_v2.csv"))
    nsclc_df = pd.read_csv(os.path.join(args.v2_root, "external", "nsclc_interobs", "nsclc_interobs_radiomics_v2.csv"))
    extra_dfs = {"lungx": lungx_df, "nsclc_interobs": nsclc_df}

    # Preload ALL LIDC + External crops ONCE into RAM (~270 MB total) to eliminate repeated disk I/O!
    t_cache = time.time()
    all_paths = list(dict.fromkeys(
        df["crop_path"].tolist() + lungx_df["crop_path"].tolist() + nsclc_df["crop_path"].tolist()
    ))
    crop_cache = {}
    for p in all_paths:
        z = np.load(p)
        crop_cache[p] = (z["hu_64"], z["mask_64"])
    print(f"Preloaded {len(crop_cache)} volumetric crops into RAM in {time.time()-t_cache:.1f}s", flush=True)

    master = {"part_a_arch_upgrade": {}, "part_b_sota_objectives": {}, "part_c_lomo": {}, "part_c_external": {}, "bootstrap_tests": {}}

    # =========================================================================
    # PART A: Visual Backbone Upgrade & MGA-Net Architecture Ablation (DispKL)
    # =========================================================================
    print("\n=== PART A: Visual Backbone Upgrade & MGA-Net Ablation ===", flush=True)
    reuse_parta = {}
    if args.reuse_parta_json and os.path.exists(args.reuse_parta_json):
        with open(args.reuse_parta_json) as f:
            reuse_parta = json.load(f).get("part_a_arch_upgrade", {})
        print(f"Loaded {len(reuse_parta)} prior PartA entries from {args.reuse_parta_json}", flush=True)

    arch_list = [
        "radiomics_38",
        "3d_resnetlite",
        "25d_resnet34d",
        "25d_swin_tiny",
        "25d_convnextv2",
        "25d_dinov3",
        "mga_visual_ring",
        "mga_visual_3d",
        "mga_full",
    ]
    must_run_archs = {"radiomics_38", "25d_swin_tiny", "mga_visual_ring", "mga_visual_3d", "mga_full"}
    arch_unc_store = {}
    for arch in arch_list:
        if reuse_parta and (arch not in must_run_archs) and (arch in reuse_parta):
            master["part_a_arch_upgrade"][arch] = reuse_parta[arch]
            agg = reuse_parta[arch]
            print(
                f"[PartA-REUSED] {arch:16s} | DisAUROC={agg['disagree_auroc']['mean']:.4f}±{agg['disagree_auroc']['std']:.4f} | "
                f"ConfAUROC={agg['conflict_auroc']['mean']:.4f} | ConsAUC={agg['consensus_auc']['mean']:.4f}",
                flush=True,
            )
            continue
        t0 = time.time()
        s_metrics, s_uncs = [], []
        for si, s in enumerate(args.seeds):
            ckpt = os.path.join(args.out_dir, "mganet_dispkl_seed42.pt") if (arch == "mga_full" and si == 0) else None
            bs_arch = 16 if (arch == "25d_swin_tiny" or arch.startswith("mga_")) else 32
            res = train_eval_lidc_run(
                tr_df, cal_df, te_df, rad_cols, arch, "DispKL", s, device,
                epochs=args.epochs, batch_size=bs_arch, save_ckpt_path=ckpt, crop_cache=crop_cache,
            )
            s_metrics.append(res["metrics"])
            s_uncs.append(res["unc"])
        arch_unc_store[arch] = np.mean(s_uncs, axis=0)
        agg = {
            mk: {"mean": float(np.mean([m[mk] for m in s_metrics])), "std": float(np.std([m[mk] for m in s_metrics]))}
            for mk in s_metrics[0].keys()
        }
        master["part_a_arch_upgrade"][arch] = agg
        print(
            f"[PartA] {arch:16s} | DisAUROC={agg['disagree_auroc']['mean']:.4f}±{agg['disagree_auroc']['std']:.4f} | "
            f"ConfAUROC={agg['conflict_auroc']['mean']:.4f} | VarRho={agg['var_spearman']['mean']:.4f} | "
            f"EMD={agg['emd']['mean']:.4f} | ECE={agg['soft_ece']['mean']:.4f} | ConsAUC={agg['consensus_auc']['mean']:.4f} | "
            f"ep={agg['best_epoch']['mean']:.1f}/{agg['stopped_epoch']['mean']:.1f} ({time.time()-t0:.1f}s)",
            flush=True,
        )
        with open(os.path.join(args.out_dir, "exp3_lidc_master.json"), "w") as f:
            json.dump(master, f, indent=2)

    # =========================================================================
    # PART B: Full 2024-2026 SOTA Uncertainty Objective Benchmark on MGA-Net
    # =========================================================================
    print("\n=== PART B: 2024-2026 SOTA Uncertainty Objective Benchmark (MGA-Net) ===", flush=True)
    methods = [
        "Hard-CE",
        "Hard-CE+TS",
        "CORAL",
        "CORN",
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
    method_unc_store = {}
    hard_ce_probs = []
    ext_accum = {m: {"lungx_mean": [], "lungx_unc": [], "nsclc_unc": []} for m in ["Hard-CE", "EDL", "F-EDL", "ED-PLL", "Soft-KL", "DispKL"]}

    for method in methods:
        t0 = time.time()
        s_metrics, s_uncs = [], []
        for s in args.seeds:
            do_ext = extra_dfs if method in ext_accum else None
            res = train_eval_lidc_run(
                tr_df, cal_df, te_df, rad_cols, "mga_full", method, s, device,
                epochs=args.epochs, batch_size=16, extra_eval_dfs=do_ext, crop_cache=crop_cache,
            )
            s_metrics.append(res["metrics"])
            s_uncs.append(res["unc"])
            if method == "Hard-CE":
                hard_ce_probs.append(res["probs"])
            if do_ext:
                ext_accum[method]["lungx_mean"].append(res["extra"]["lungx"]["mean"])
                ext_accum[method]["lungx_unc"].append(res["extra"]["lungx"]["unc"])
                ext_accum[method]["nsclc_unc"].append(res["extra"]["nsclc_interobs"]["unc"])

        method_unc_store[method] = np.mean(s_uncs, axis=0)
        agg = {
            mk: {"mean": float(np.mean([m[mk] for m in s_metrics])), "std": float(np.std([m[mk] for m in s_metrics]))}
            for mk in s_metrics[0].keys()
        }
        master["part_b_sota_objectives"][method] = agg
        print(
            f"[PartB] {method:14s} | DisAUROC={agg['disagree_auroc']['mean']:.4f}±{agg['disagree_auroc']['std']:.4f} | "
            f"ConfAUROC={agg['conflict_auroc']['mean']:.4f} | VarRho={agg['var_spearman']['mean']:.4f} | "
            f"EMD={agg['emd']['mean']:.4f} | ECE={agg['soft_ece']['mean']:.4f} | AURC={agg['aurc_disagree']['mean']:.4f} | "
            f"ep={agg['best_epoch']['mean']:.1f}/{agg['stopped_epoch']['mean']:.1f} ({time.time()-t0:.1f}s)",
            flush=True,
        )
        with open(os.path.join(args.out_dir, "exp3_lidc_master.json"), "w") as f:
            json.dump(master, f, indent=2)

    # Deep-Ensemble (3-seed Hard-CE MGA-Net)
    if len(hard_ce_probs) >= 2:
        ens_p = np.mean(hard_ce_probs, axis=0)
        _, ens_u = ordinal_moments_np(ens_p)
        q_te = np.stack([parse_ratings_to_dist(v) for v in te_df["malignancy_ratings"].values])
        ens_m = evaluate_ordinal_predictions(
            ens_p, ens_u, q_te,
            te_df["malignancy_high_disagreement"].values.astype(int),
            te_df["malignancy_direct_conflict"].values.astype(int),
        )
        master["part_b_sota_objectives"]["Deep-Ensemble"] = {k: {"mean": float(v), "std": 0.0} for k, v in ens_m.items()}
        method_unc_store["Deep-Ensemble"] = ens_u

    # Patient-clustered bootstrap significance tests (DispKL vs key baselines & MGA-Net vs Radiomics-38 / 3D ResNetLite)
    pids_te = te_df["patient_id"].values
    y_te_dis = te_df["malignancy_high_disagreement"].values.astype(int)
    for base in ["Hard-CE", "CORAL", "EDL", "R-EDL", "F-EDL", "MPU-EDL", "ED-PLL", "Soft-KL", "Deep-Ensemble"]:
        if base in method_unc_store:
            master["bootstrap_tests"][f"DispKL_vs_{base}"] = patient_clustered_bootstrap_diff(
                pids_te, y_te_dis, method_unc_store["DispKL"], method_unc_store[base], n_boot=1000, seed=42
            )
    for arch_base in ["radiomics_38", "3d_resnetlite", "25d_resnet34d", "25d_swin_tiny", "25d_dinov3"]:
        if arch_base in arch_unc_store:
            master["bootstrap_tests"][f"MGANet_vs_{arch_base}"] = patient_clustered_bootstrap_diff(
                pids_te, y_te_dis, arch_unc_store["mga_full"], arch_unc_store[arch_base], n_boot=1000, seed=42
            )

    # External validation summaries (LUNGx 73 nodules & NSCLC-Interobs 21 tumors)
    y_lungx_mal = lungx_df["pathology_malignant"].values.astype(int)
    y_nsclc_spatial_dis = 1.0 - nsclc_df["seg_mean_pairwise_dice"].values.astype(float)
    for method, acc in ext_accum.items():
        lm = np.mean(acc["lungx_mean"], axis=0)
        lu = np.mean(acc["lungx_unc"], axis=0)
        nu = np.mean(acc["nsclc_unc"], axis=0)
        # On LUNGx: pathology discrimination AUC + selective prediction (risk = binary error on pathology)
        lungx_auc = safe_auc(y_lungx_mal, lm)
        # Uncertainty separation of error cases on LUNGx
        pred_err = ((lm >= 3.0).astype(int) != y_lungx_mal).astype(int)
        lungx_err_auc = safe_auc(pred_err, lu)
        # On NSCLC-Interobs: zero-shot correlation of predicted semantic uncertainty with 5-observer spatial disagreement (1-Dice)
        nsclc_rho = safe_spearman(nu, y_nsclc_spatial_dis)
        master["part_c_external"][method] = {
            "lungx_pathology_auc": lungx_auc,
            "lungx_error_detection_auc": lungx_err_auc,
            "nsclc_spatial_disagreement_spearman": nsclc_rho,
            "nsclc_mean_unc": float(np.mean(nu)),
        }
        print(
            f"[External] {method:10s} | LUNGx PathAUC={lungx_auc:.4f}, ErrDetAUC={lungx_err_auc:.4f} | "
            f"NSCLC SpatialDis Rho={nsclc_rho:.4f}",
            flush=True,
        )

    # =========================================================================
    # PART C: 4-Vendor Leave-One-Manufacturer-Out (LOMO) Cross-Scanner Generalization
    # =========================================================================
    print("\n=== PART C: 4-Vendor LOMO Generalization (MGA-Net: DispKL vs EDL vs F-EDL vs Hard-CE) ===", flush=True)
    vendors = sorted(df["idc_manufacturer"].dropna().unique().tolist())
    for v in vendors:
        master["part_c_lomo"][v] = {}
        te_v = df[df["idc_manufacturer"] == v].reset_index(drop=True)
        rest = df[df["idc_manufacturer"] != v].reset_index(drop=True)
        # Patient-level 85/15 train/cal split of non-heldout vendors
        uniq_p = rest["patient_id"].unique()
        rng = np.random.default_rng(42)
        rng.shuffle(uniq_p)
        n_cal = max(1, int(0.15 * len(uniq_p)))
        cal_p = set(uniq_p[:n_cal])
        cal_v = rest[rest["patient_id"].isin(cal_p)].reset_index(drop=True)
        tr_v = rest[~rest["patient_id"].isin(cal_p)].reset_index(drop=True)

        for method in ["Hard-CE", "EDL", "F-EDL", "DispKL"]:
            s_m = []
            for s in args.seeds:
                res = train_eval_lidc_run(
                    tr_v, cal_v, te_v, rad_cols, "mga_full", method, s, device,
                    epochs=args.epochs, batch_size=16, crop_cache=crop_cache,
                )
                s_m.append(res["metrics"])
            master["part_c_lomo"][v][method] = {
                mk: {"mean": float(np.mean([m[mk] for m in s_m])), "std": float(np.std([m[mk] for m in s_m]))}
                for mk in ["disagree_auroc", "conflict_auroc", "var_spearman", "emd", "soft_ece", "consensus_auc", "best_epoch", "stopped_epoch"]
            }
        print(
            f"[LOMO {v:18s} n={len(te_v):4d}] "
            + " | ".join(
                f"{m}={master['part_c_lomo'][v][m]['disagree_auroc']['mean']:.4f}"
                for m in ["Hard-CE", "EDL", "F-EDL", "DispKL"]
            ),
            flush=True,
        )
        with open(os.path.join(args.out_dir, "exp3_lidc_master.json"), "w") as f:
            json.dump(master, f, indent=2)

    out_path = os.path.join(args.out_dir, "exp3_lidc_master.json")
    with open(out_path, "w") as f:
        json.dump(master, f, indent=2)
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
