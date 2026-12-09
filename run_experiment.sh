#!/usr/bin/env bash
set -euo pipefail

# Experiment runner for Adversarial Training for OOD Detection.
# Usage:
#   ./run_experiment.sh smoke   # Fast local end-to-end smoke test (--fast_dev_run)
#   ./run_experiment.sh full    # Full training + Baseline/ODIN comparison pipeline

STAGE="${1:-smoke}"

if [ -n "${PYTHON:-}" ]; then
  PY_BIN="$PYTHON"
elif [ -x "/opt/anaconda3/bin/python" ]; then
  PY_BIN="/opt/anaconda3/bin/python"
else
  PY_BIN="python3"
fi

DATASET="${DATASET:-cifar10}"
NET_TYPE="${NET_TYPE:-resnet}"
DATA_PATH="${DATA_PATH:-./data}"
SAVE_DIR="${SAVE_DIR:-./pre_trained_adv}"
OUT_DIR="${OUT_DIR:-./output/experiments}"
GPU="${GPU:-0}"
OOD_SETS=(svhn tin lsun gaussian uniform)

if [ "$STAGE" = "smoke" ]; then
  echo "=== [1/3] Smoke Training: ${NET_TYPE} on ${DATASET} (k_plus_1 + pgd, --fast_dev_run) ==="
  "$PY_BIN" -W error train_adv_ood.py \
    --dataset "$DATASET" \
    --net_type "$NET_TYPE" \
    --mode k_plus_1 \
    --attack pgd \
    --eps 0.03137 \
    --adv_steps 2 \
    --lambda_ood 0.5 \
    --batch_size 8 \
    --data_path "$DATA_PATH" \
    --save_dir "$SAVE_DIR" \
    --gpu "$GPU" \
    --fast_dev_run

  echo "=== [2/3] Smoke Baseline & ODIN Evaluation (--fast_dev_run) ==="
  "$PY_BIN" -W error OOD_Baseline_and_ODIN.py \
    --dataset "$DATASET" \
    --net_type "$NET_TYPE" \
    --ood_datasets "${OOD_SETS[@]}" \
    --temperature 1000.0 \
    --magnitude 0.0014 \
    --batch_size 8 \
    --data_path "$DATA_PATH" \
    --output_dir "${OUT_DIR}/baseline" \
    --gpu "$GPU" \
    --fast_dev_run

  BASELINE_JSON="${OUT_DIR}/baseline/baseline_odin_${NET_TYPE}_${DATASET}.json"
  ADV_CKPT="${SAVE_DIR}/${NET_TYPE}_${DATASET}_k_plus_1_pgd_best.pth"

  echo "=== [3/3] Smoke Adversarial OOD Evaluation & Side-by-Side Comparison ==="
  "$PY_BIN" -W error eval_adv_ood.py \
    --ckpt "$ADV_CKPT" \
    --ood_datasets "${OOD_SETS[@]}" \
    --score_method auto \
    --batch_size 8 \
    --data_path "$DATA_PATH" \
    --output_dir "${OUT_DIR}/adv_ood" \
    --compare_json "$BASELINE_JSON" \
    --gpu "$GPU" \
    --fast_dev_run

  echo "Smoke test finished. Reports written under: ${OUT_DIR}"

elif [ "$STAGE" = "full" ]; then
  EPOCHS="${EPOCHS:-100}"
  BATCH_SIZE="${BATCH_SIZE:-128}"
  PRETRAINED_CKPT="${PRETRAINED_CKPT:-./pre_trained/${NET_TYPE}_${DATASET}.pth}"

  echo "=== [1/4] Full Training: ${NET_TYPE} on ${DATASET} (mode=k_plus_1, attack=pgd) ==="
  "$PY_BIN" train_adv_ood.py \
    --dataset "$DATASET" \
    --net_type "$NET_TYPE" \
    --mode k_plus_1 \
    --attack pgd \
    --eps 0.03137 \
    --adv_steps 7 \
    --lambda_ood 0.5 \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --lr 0.1 \
    --data_path "$DATA_PATH" \
    --save_dir "$SAVE_DIR" \
    --gpu "$GPU"

  echo "=== [2/4] Full Training: ${NET_TYPE} on ${DATASET} (mode=max_entropy, attack=pgd) ==="
  "$PY_BIN" train_adv_ood.py \
    --dataset "$DATASET" \
    --net_type "$NET_TYPE" \
    --mode max_entropy \
    --attack pgd \
    --eps 0.03137 \
    --adv_steps 7 \
    --lambda_ood 0.5 \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --lr 0.1 \
    --data_path "$DATA_PATH" \
    --save_dir "$SAVE_DIR" \
    --gpu "$GPU"

  echo "=== [3/4] Baseline (MSP) & ODIN Evaluation on Pre-trained Model ==="
  "$PY_BIN" OOD_Baseline_and_ODIN.py \
    --dataset "$DATASET" \
    --net_type "$NET_TYPE" \
    --ckpt "$PRETRAINED_CKPT" \
    --ood_datasets "${OOD_SETS[@]}" \
    --temperature 1000.0 \
    --magnitude 0.0014 \
    --batch_size "$BATCH_SIZE" \
    --data_path "$DATA_PATH" \
    --output_dir "${OUT_DIR}/baseline" \
    --gpu "$GPU"

  BASELINE_JSON="${OUT_DIR}/baseline/baseline_odin_${NET_TYPE}_${DATASET}.json"
  K1_CKPT="${SAVE_DIR}/${NET_TYPE}_${DATASET}_k_plus_1_pgd_best.pth"
  ME_CKPT="${SAVE_DIR}/${NET_TYPE}_${DATASET}_max_entropy_pgd_best.pth"

  echo "=== [4/4] Unified Evaluation & Comparison Against Baseline / ODIN ==="
  "$PY_BIN" eval_adv_ood.py \
    --ckpt "$K1_CKPT" \
    --ood_datasets "${OOD_SETS[@]}" \
    --score_method auto \
    --batch_size "$BATCH_SIZE" \
    --data_path "$DATA_PATH" \
    --output_dir "${OUT_DIR}/adv_ood" \
    --run_name "adv_k_plus_1_${NET_TYPE}_${DATASET}" \
    --compare_json "$BASELINE_JSON" \
    --gpu "$GPU"

  K1_JSON="${OUT_DIR}/adv_ood/adv_k_plus_1_${NET_TYPE}_${DATASET}.json"

  "$PY_BIN" eval_adv_ood.py \
    --ckpt "$ME_CKPT" \
    --ood_datasets "${OOD_SETS[@]}" \
    --score_method auto \
    --temperature 10.0 \
    --batch_size "$BATCH_SIZE" \
    --data_path "$DATA_PATH" \
    --output_dir "${OUT_DIR}/adv_ood" \
    --run_name "adv_max_entropy_${NET_TYPE}_${DATASET}" \
    --compare_json "$BASELINE_JSON" "$K1_JSON" \
    --gpu "$GPU"

  echo "Full comparison reports written under: ${OUT_DIR}"

else
  echo "Usage: $0 [smoke|full]" >&2
  exit 1
fi
