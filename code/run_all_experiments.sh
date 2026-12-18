#!/usr/bin/env bash
# End-to-end 5-seed reproduction pipeline for:
# "Breaking the Dirichlet Floor: Dispersion-Regularized Multi-Annotator
#  Ambiguity Modeling Across Natural Images and Volumetric CT"
set -euo pipefail

PY="${PYTHON:-python3}"
DATA_DIR="${DATA_DIR:-./datasets}"
CT_CACHE_DIR="${CT_CACHE_DIR:-./data/ct_cache}"
OUT_DIR="${OUT_DIR:-./results}"
FIG_DIR="${FIG_DIR:-./figures}"
SEEDS="42 102 202 302 402"

mkdir -p "$OUT_DIR" "$FIG_DIR"

echo "=== [1/5] Experiment 1: Theorem 1 Verification & Controlled 6-Level SNR Sweep ==="
"$PY" -u code/exp1_theory_dirichlet_snr.py "$OUT_DIR"

echo "=== [2/5] Experiment 2: Natural-Image Multi-Annotator Benchmarks (5 seeds) ==="
"$PY" -u code/exp2_natural_benchmarks.py \
  --dataset cifar10h --data-root "$DATA_DIR" --out-dir "$OUT_DIR" \
  --backbone convnext_tiny.dinov3_lvd1689m --seeds $SEEDS --epochs 20 --batch-size 128

"$PY" -u code/exp2_natural_benchmarks.py \
  --dataset cifar10h --data-root "$DATA_DIR" --out-dir "$OUT_DIR" \
  --backbone resnet34d.ra2_in1k --seeds $SEEDS --epochs 24 --batch-size 128

"$PY" -u code/exp2_natural_benchmarks.py \
  --dataset ferplus --data-root "$DATA_DIR" --out-dir "$OUT_DIR" \
  --backbone convnextv2_tiny.fcmae_ft_in22k_in1k --seeds $SEEDS --epochs 15 --batch-size 128

echo "=== [3/5] Experiment 3: LIDC-IDRI Swin-Tiny MGA-Net + 14 SOTA + LOMO + External (5 seeds) ==="
"$PY" -u code/exp3_lidc_mganet_sota.py \
  --v2-root "$CT_CACHE_DIR" --out-dir "$OUT_DIR" \
  --seeds $SEEDS --epochs 28

echo "=== [4/5] Experiment 4: Spatial-Semantic Decoupling & Swin-Tiny Dual-Head Grad-CAM Audit ==="
"$PY" -u code/exp4_spatial_semantic_audit.py \
  --v2-root "$CT_CACHE_DIR" --out-dir "$OUT_DIR"

echo "=== [5/5] Regenerating All 6 Publication Figures (600 DPI PNG) ==="
"$PY" -u code/generate_cviu_figures.py --results-dir "$OUT_DIR" --out-dir "$FIG_DIR"

echo "=== All experiments and figures completed cleanly ==="
