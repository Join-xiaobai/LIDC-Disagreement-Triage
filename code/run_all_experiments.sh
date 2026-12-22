#!/usr/bin/env bash
# End-to-end 5-seed reproduction pipeline for:
# "Breaking the Dirichlet Floor: Dispersion-Regularized Uncertainty Modeling
#  for Multi-Annotator Visual Ambiguity"
set -euo pipefail

PY="${PYTHON:-python3}"
DATA_DIR="${DATA_DIR:-./datasets}"
CT_CACHE_DIR="${CT_CACHE_DIR:-./data/ct_cache}"
OUT_DIR="${OUT_DIR:-./results}"
FIG_DIR="${FIG_DIR:-./figures}"
SEEDS="42 102 202 302 402"

mkdir -p "$OUT_DIR" "$FIG_DIR"

echo "=== [1/6] Experiment 1: Theorem 1 Verification & Controlled 6-Level SNR Sweep ==="
"$PY" -u code/exp1_theory_dirichlet_snr.py "$OUT_DIR"

echo "=== [2/6] Experiment 2: Natural-Image Multi-Annotator Benchmarks (5 seeds) ==="
"$PY" -u code/exp2_natural_benchmarks.py \
  --dataset cifar10h --data-root "$DATA_DIR" --out-dir "$OUT_DIR" \
  --backbone convnext_tiny.dinov3_lvd1689m --seeds $SEEDS --epochs 20 --batch-size 128

"$PY" -u code/exp2_natural_benchmarks.py \
  --dataset cifar10h --data-root "$DATA_DIR" --out-dir "$OUT_DIR" \
  --backbone resnet34d.ra2_in1k --seeds $SEEDS --epochs 24 --batch-size 128

"$PY" -u code/exp2_natural_benchmarks.py \
  --dataset ferplus --data-root "$DATA_DIR" --out-dir "$OUT_DIR" \
  --backbone convnextv2_tiny.fcmae_ft_in22k_in1k --seeds $SEEDS --epochs 15 --batch-size 128

echo "=== [3/6] Experiment 3: LIDC-IDRI Swin-Tiny MGA-Net + 14 SOTA + LOMO + External (5 seeds) ==="
"$PY" -u code/exp3_lidc_mganet_sota.py \
  --v2-root "$CT_CACHE_DIR" --out-dir "$OUT_DIR" \
  --seeds $SEEDS --epochs 28

echo "=== [4/6] Experiment 4: Spatial-Semantic Decoupling & Swin-Tiny Dual-Head Grad-CAM Audit ==="
"$PY" -u code/exp4_spatial_semantic_audit.py \
  --v2-root "$CT_CACHE_DIR" --out-dir "$OUT_DIR"

echo "=== [5/6] Experiment 5: Complexity, GPU Latency, Lambda Sensitivity & Calibration Curves ==="
"$PY" -u code/profile_complexity.py
"$PY" -u code/exp5_cviu_sensitivity_and_curves.py \
  --v2-root "$CT_CACHE_DIR" --out-dir "$OUT_DIR" \
  --cifar-root "$DATA_DIR/cifar-10h" --seeds $SEEDS --epochs 28

echo "=== [6/6] Regenerating Publication Figures (600 DPI PNG) ==="
"$PY" -u code/generate_cviu_figures.py --results-dir "$OUT_DIR" --out-dir "$FIG_DIR"
"$PY" -u code/generate_figS1.py --npz "$OUT_DIR/exp5_curves_data.npz" --out "$FIG_DIR/figS1_calibration_risk_coverage.png"

echo "=== All experiments and figures completed cleanly ==="
