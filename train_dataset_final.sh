#!/bin/bash
# ============ 설정 ============
SHOTS=(4 8 16 32)  # shot 수 리스트
# ==============================

for SHOT in "${SHOTS[@]}"; do
  echo "=========================================="
  echo "Training with SHOT=${SHOT}"
  echo "=========================================="
  
  CUDA_VISIBLE_DEVICES=0,1 python main.py \
    --cfg method_config/CUSTOM/Train/SOFS_dataset_final_multiscale.yaml \
    --prior_layer_pointer 5 6 7 8 9 10 \
    --opts NUM_GPUS 2 DEVICE 0 RNG_SEED 54 DATASET.shot ${SHOT}
  
  echo "Finished SHOT=${SHOT}"
  echo ""
done

echo "All training completed!"


