#!/usr/bin/env bash
# =============================================================================
# run_shots_pipeline.sh
# Multi-scale shot experiment pipeline: train (if needed) + test + CSV + viz
#
# Shot 별로 학습 체크포인트가 없으면 학습 후 테스트,
# 이미 있으면 바로 테스트를 수행합니다.
#
# 출력 구조:
#   SHOTS_TEST_OUTPUT/
#     shot_N/
#       overall.csv
#       by_type.csv
#       by_status.csv
#       visualization/      <- mIoU>=0.4 AND Dice>=0.6 인 샘플만
#
# Usage:
#   bash run_shots_pipeline.sh
#   SHOTS="1 2 4" bash run_shots_pipeline.sh   # 특정 shot만 실행
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

# ============ 설정 ============
# SHOTS="${SHOTS:-1 2 4 8}"
SHOTS="${SHOTS:-16}"
OUTPUT_ROOT="./SHOTS_TEST_OUTPUT"
CFG_TRAIN="${REPO_ROOT}/method_config/CUSTOM/Train/SOFS_dataset_final_multiscale.yaml"
CFG_TEST="${REPO_ROOT}/method_config/CUSTOM/Test/SOFS_dataset_final_test.yaml"
DINO_CKPT="${REPO_ROOT}/dinov2_vitb14_pretrain.pth"
TRAIN_GPUS="${TRAIN_GPUS:-1}"     # GPU 1 단독 사용
TEST_GPU="${TEST_GPU:-1}"          # GPU 1 단독 사용
SEED=54
NUM_WORKERS=0                      # 0으로 설정해 subprocess worker RAM/swap 사용 제거
VIS_MIOU_THRESH=0.4
VIS_DICE_THRESH=0.6
# ==============================

mkdir -p "${OUTPUT_ROOT}"

for SHOT in ${SHOTS}; do
    echo ""
    echo "============================================================"
    echo "  SHOT = ${SHOT}"
    echo "============================================================"

    SHOT_DIR="${OUTPUT_ROOT}/shot_${SHOT}"
    # parser_.py appends _DATASET.name_method_shot{N}_SEED to OUTPUT_DIR.
    # LOG_BASE is what we pass to --opts OUTPUT_DIR; parser_.py appends one suffix.
    # LOG_DIR is the resulting actual directory (LOG_BASE + one suffix).
    LOG_BASE="./log_CUSTOM_DATASET_FINAL_MULTISCALE_CUSTOM_MASK_ND_SOFS_shot${SHOT}_${SEED}"
    LOG_DIR="${LOG_BASE}_CUSTOM_MASK_ND_SOFS_shot${SHOT}_${SEED}"
    CKPT_PATH="${LOG_DIR}/checkpoints/epoch_50.pth"
    LAST_CKPT="${LOG_DIR}/checkpoints/last.pth"

    # ------------------------------------------------------------------
    # 1. 학습 (체크포인트 없는 경우만)
    # ------------------------------------------------------------------
    if [[ -f "${CKPT_PATH}" ]]; then
        echo "[SKIP] shot=${SHOT} checkpoint already exists: ${CKPT_PATH}"
    elif [[ -f "${LAST_CKPT}" ]]; then
        echo "[SKIP] shot=${SHOT} last checkpoint found: ${LAST_CKPT}"
        CKPT_PATH="${LAST_CKPT}"
    else
        echo "[TRAIN] shot=${SHOT} — starting training ..."
        CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" python "${REPO_ROOT}/main.py" \
            --cfg "${CFG_TRAIN}" \
            --prior_layer_pointer 5 6 7 8 9 10 \
            --opts NUM_GPUS 1 DEVICE 0 RNG_SEED ${SEED} DATASET.shot ${SHOT} \
                   OUTPUT_DIR "${LOG_BASE}" \
                   TRAIN_SETUPS.num_workers ${NUM_WORKERS} \
            2>&1 | tee "${OUTPUT_ROOT}/train_shot_${SHOT}.log"
        echo "[TRAIN] shot=${SHOT} done."
    fi

    # ------------------------------------------------------------------
    # 2. 테스트 / 평가
    # ------------------------------------------------------------------
    mkdir -p "${SHOT_DIR}"
    VIZ_DIR="${SHOT_DIR}/visualization"

    # epoch_50.pth 우선, 없으면 last.pth
    if [[ -f "${CKPT_PATH}" ]]; then
        USE_CKPT="${CKPT_PATH}"
    elif [[ -f "${LAST_CKPT}" ]]; then
        USE_CKPT="${LAST_CKPT}"
    else
        echo "[ERROR] shot=${SHOT}: no checkpoint found after training. Skipping test."
        continue
    fi

    echo "[TEST] shot=${SHOT} ckpt=${USE_CKPT}"
    # PYTORCH_NO_CUDA_MEMORY_CACHING=1 이 아닌 max_split_size_mb 로 단편화 억제
    PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128" \
    CUDA_VISIBLE_DEVICES="${TEST_GPU}" python "${REPO_ROOT}/tools/eval_grouped_custom_mask.py" \
        --cfg "${CFG_TEST}" \
        --ckpt "${USE_CKPT}" \
        --dino_ckpt "${DINO_CKPT}" \
        --device "0" \
        --seed ${SEED} \
        --shots "${SHOT}" \
        --out_prefix "${SHOT_DIR}/metrics" \
        --num_workers ${NUM_WORKERS} \
        --vis_miou_thresh ${VIS_MIOU_THRESH} \
        --vis_dice_thresh ${VIS_DICE_THRESH} \
        --use_multiscale true \
        --multiscale_scales "2" \
        --multiscale_betas "0.5" \
        2>&1 | tee "${SHOT_DIR}/test_shot_${SHOT}.log"

    # ------------------------------------------------------------------
    # 3. 결과 파일 이름 정리 (metrics_overall.csv -> overall.csv 등)
    # ------------------------------------------------------------------
    [[ -f "${SHOT_DIR}/metrics_overall.csv" ]] && mv "${SHOT_DIR}/metrics_overall.csv" "${SHOT_DIR}/overall.csv"
    [[ -f "${SHOT_DIR}/metrics_by_type.csv" ]] && mv "${SHOT_DIR}/metrics_by_type.csv" "${SHOT_DIR}/by_type.csv"
    [[ -f "${SHOT_DIR}/metrics_by_status.csv" ]] && mv "${SHOT_DIR}/metrics_by_status.csv" "${SHOT_DIR}/by_status.csv"

    echo "[DONE] shot=${SHOT} → ${SHOT_DIR}/"
done

echo ""
echo "============================================================"
echo "  ALL SHOTS COMPLETED"
echo "  Results saved to: ${OUTPUT_ROOT}"
echo "============================================================"
ls -la "${OUTPUT_ROOT}"
