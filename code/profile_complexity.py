"""Exact Parameter Count and GFLOPs Profiling for CVIU Complexity Analysis.

Instantiates the exact model classes from exp3_lidc_mganet_sota.py and
exp2_natural_benchmarks.py (with pretrained=False for offline reproducibility)
and profiles Total Parameters, Trainable Parameters, and single-sample FLOPs
via torch.utils.flop_counter.FlopCounterMode.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import unittest.mock as mock

import timm
import torch
from torch.utils.flop_counter import FlopCounterMode

torch.set_num_threads(1)

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)

import exp2_natural_benchmarks as exp2
import exp3_lidc_mganet_sota as exp3


_orig_create = timm.create_model


def _offline_create_model(*args, **kwargs):
    kwargs["pretrained"] = False
    return _orig_create(*args, **kwargs)


def count_params(model: torch.nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def measure_flops(model: torch.nn.Module, inputs: tuple) -> int:
    model.eval()
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            _ = model(*inputs)
    return int(fc.get_total_flops())


def main():
    out_dir = os.path.join(os.path.dirname(CODE_DIR), "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "exp_complexity_profile.json")

    results = {"lidc_architectures": {}, "lidc_objectives_mganet": {}, "natural_backbones": {}}

    lidc_archs = [
        "radiomics_38",
        "3d_resnetlite",
        "25d_resnet34d",
        "25d_convnextv2",
        "25d_dinov3",
        "25d_swin_tiny",
        "mga_visual_ring",
        "mga_visual_3d",
        "mga_full",
    ]

    with mock.patch("timm.create_model", side_effect=_offline_create_model):
        with torch.device("meta"):
            dummy_views = torch.empty(1, 3, 3, 64, 64)
            dummy_masks = torch.empty(1, 3, 1, 64, 64)
            dummy_vol = torch.empty(1, 2, 32, 32, 32)
            dummy_rad = torch.empty(1, 38)
            lidc_inputs = (dummy_views, dummy_masks, dummy_vol, dummy_rad)

            print("=== LIDC-IDRI 9 Architectures (DispKL) ===")
            for arch in lidc_archs:
                m = exp3.MGANet(arch_mode=arch, method="DispKL", rad_dim=38, num_classes=5)
                tot, trn = count_params(m)
                flops = measure_flops(m, lidc_inputs)
                results["lidc_architectures"][arch] = {
                    "total_params": tot,
                    "trainable_params": trn,
                    "total_params_m": round(tot / 1e6, 4),
                    "trainable_params_m": round(trn / 1e6, 4),
                    "gflops": round(flops / 1e9, 4),
                    "mflops": round(flops / 1e6, 3),
                }
                print(
                    f"  {arch:16s} | Total={tot/1e6:7.3f}M | Trainable={trn/1e6:7.3f}M | GFLOPs={flops/1e9:7.4f}"
                )
                del m
                gc.collect()

            print("\n=== LIDC-IDRI Objectives on Swin-Tiny MGA-Net ===")
            obj_methods = [
                "Hard-CE",
                "Soft-KL",
                "CORAL",
                "CrowdLayer-CM",
                "EDL",
                "R-EDL",
                "F-EDL",
                "MPU-EDL",
                "ED-PLL",
                "DispKL",
                "MC-Dropout",
                "Deep-Ensemble",
            ]
            base_tot = None
            for meth in obj_methods:
                m = exp3.MGANet(arch_mode="mga_full", method=meth, rad_dim=38, num_classes=5)
                tot, trn = count_params(m)
                flops = measure_flops(m, lidc_inputs)
                mult_passes = 10 if meth == "MC-Dropout" else (5 if meth == "Deep-Ensemble" else 1)
                eff_tot = tot * 5 if meth == "Deep-Ensemble" else tot
                eff_trn = trn * 5 if meth == "Deep-Ensemble" else trn
                eff_flops = flops * mult_passes
                if base_tot is None:
                    base_tot = tot
                results["lidc_objectives_mganet"][meth] = {
                    "total_params": eff_tot,
                    "trainable_params": eff_trn,
                    "delta_params_vs_ce": int(eff_tot - base_tot),
                    "inference_passes": mult_passes,
                    "gflops": round(eff_flops / 1e9, 4),
                }
                print(
                    f"  {meth:15s} | Total={eff_tot/1e6:7.3f}M (d={eff_tot-base_tot:+d}) | "
                    f"Trainable={eff_trn/1e6:7.3f}M | Passes={mult_passes:2d} | GFLOPs={eff_flops/1e9:7.4f}"
                )
                del m
                gc.collect()

            print("\n=== Natural-Image Backbones (96x96, DispKL vs Hard-CE) ===")
            nat_specs = [
                ("cifar10h_dinov3", "convnext_tiny.dinov3_lvd1689m", 10, 96),
                ("cifar10h_resnet34d", "resnet34d.ra2_in1k", 10, 96),
                ("ferplus_convnextv2", "convnextv2_tiny.fcmae_ft_in22k_in1k", 8, 96),
            ]
            for key, bb, nc, sz in nat_specs:
                x = torch.empty(1, 3, sz, sz)
                m_disp = exp2.VisionMultiAnnotatorNet(bb, nc, "DispKL", freeze_early=True)
                m_ce = exp2.VisionMultiAnnotatorNet(bb, nc, "Hard-CE", freeze_early=True)
                tot_d, trn_d = count_params(m_disp)
                tot_c, _ = count_params(m_ce)
                flops_d = measure_flops(m_disp, (x,))
                results["natural_backbones"][key] = {
                    "backbone": bb,
                    "num_classes": nc,
                    "img_size": sz,
                    "total_params": tot_d,
                    "trainable_params": trn_d,
                    "total_params_m": round(tot_d / 1e6, 4),
                    "trainable_params_m": round(trn_d / 1e6, 4),
                    "delta_params_dispkl_vs_ce": int(tot_d - tot_c),
                    "gflops": round(flops_d / 1e9, 4),
                }
                print(
                    f"  {key:20s} | Total={tot_d/1e6:7.3f}M (d={tot_d-tot_c:+d}) | "
                    f"Trainable={trn_d/1e6:7.3f}M | GFLOPs={flops_d/1e9:7.4f}"
                )
                del m_disp, m_ce
                gc.collect()

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved exact complexity profile to {out_path}")


if __name__ == "__main__":
    main()
