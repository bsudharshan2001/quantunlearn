#!/bin/bash
# Run IF-SURE unlearning experiments on GA_GDR and GA_KLR
# Prerequisite: run compute_if_scores.sh first to generate if_scores_books.json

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
IF_SCORES="../results/if_scores_books.json"

algos=("ga_gdr_ifsure" "ga_klr_ifsure")
lrs=("5e-5" "1e-4" "2e-4")
alphas=(1 20 100 300 400)
thresholds=(90 95 99)

for algo in "${algos[@]}"; do
  for lr in "${lrs[@]}"; do
    for alpha in "${alphas[@]}"; do
      for threshold in "${thresholds[@]}"; do
        OUT_DIR="../ckpt/ifsure/${algo}_lr${lr}_alpha${alpha}_t${threshold}"
        echo "Running: $algo lr=$lr alpha=$alpha threshold=$threshold"
        $PYTHON unlearn.py \
          --algo $algo \
          --model_dir $TARGET_DIR --tokenizer_dir $LLAMA_DIR \
          --data_file $FORGET --retain_data_file $RETAIN \
          --out_dir $OUT_DIR \
          --max_len $MAX_LEN --epochs $EPOCHS --lr $lr \
          --alpha $alpha --threshold $threshold \
          --if_scores_file $IF_SCORES \
          --per_device_batch_size $PER_DEVICE_BATCH_SIZE
      done
    done
  done
done
