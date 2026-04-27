#!/bin/bash
# Run QAT-Unlearning experiments on GA_GDR and GA_KLR
# Tests both small (1e-5) and large (1e-4) learning rates

export CUDA_VISIBLE_DEVICES="0,1,2,3"
PYTHON="${PYTHON:-python}"

CORPUS='books'
FORGET="../data/$CORPUS/raw/forget.txt"
RETAIN="../data/$CORPUS/raw/retain1.txt"
TARGET_DIR='muse-bench/MUSE-Books_target'
LLAMA_DIR='meta-llama/Llama-2-7b-hf'
MAX_LEN=2048
EPOCHS=5
PER_DEVICE_BATCH_SIZE=1

algos=("ga_gdr_qat" "ga_klr_qat")
lrs=("1e-5" "1e-4")
alphas=(1 20 100)

for algo in "${algos[@]}"; do
  for lr in "${lrs[@]}"; do
    for alpha in "${alphas[@]}"; do
      OUT_DIR="../ckpt/qat/${algo}_lr${lr}_alpha${alpha}"
      echo "Running: $algo lr=$lr alpha=$alpha"
      $PYTHON unlearn.py \
        --algo $algo \
        --model_dir $TARGET_DIR --tokenizer_dir $LLAMA_DIR \
        --data_file $FORGET --retain_data_file $RETAIN \
        --out_dir $OUT_DIR \
        --max_len $MAX_LEN --epochs $EPOCHS --lr $lr \
        --alpha $alpha \
        --per_device_batch_size $PER_DEVICE_BATCH_SIZE
    done
  done
done
