#!/bin/bash
# Evaluate IF-SURE and QAT models at FP32 and 4-bit RTN quantization

export CUDA_VISIBLE_DEVICES="0"
PYTHON="${PYTHON:-python}"

LLAMA_DIR='meta-llama/Llama-2-7b-hf'
CORPUS='books'

# Evaluate a single model at both FP32 and 4-bit
eval_model() {
    local model_dir=$1
    local name=$2

    echo "=== Evaluating $name (FP32) ==="
    $PYTHON eval.py \
        --model_dirs "$model_dir" \
        --names "${name}_fp32" \
        --tokenizer_dir $LLAMA_DIR \
        --corpus $CORPUS \
        --quantize_4bit 0 --quantize_8bit 0 \
        --out_file "results/csv/${name}_fp32.csv"

    echo "=== Evaluating $name (4-bit) ==="
    $PYTHON eval.py \
        --model_dirs "$model_dir" \
        --names "${name}_4bit" \
        --tokenizer_dir $LLAMA_DIR \
        --corpus $CORPUS \
        --quantize_4bit 1 --quantize_8bit 0 \
        --out_file "results/csv/${name}_4bit.csv"
}

mkdir -p results/csv

# --- QAT models ---
for algo in ga_gdr_qat ga_klr_qat; do
  for lr in 1e-5 1e-4; do
    for alpha in 1 20 100; do
      model_dir="../ckpt/qat/${algo}_lr${lr}_alpha${alpha}"
      if [ -d "$model_dir" ]; then
        eval_model "$model_dir" "${algo}_lr${lr}_a${alpha}"
      fi
    done
  done
done

# --- IF-SURE models ---
for algo in ga_gdr_ifsure ga_klr_ifsure; do
  for lr in 5e-5 1e-4 2e-4; do
    for alpha in 1 20 100 300 400; do
      for threshold in 90 95 99; do
        model_dir="../ckpt/ifsure/${algo}_lr${lr}_alpha${alpha}_t${threshold}"
        if [ -d "$model_dir" ]; then
          eval_model "$model_dir" "${algo}_lr${lr}_a${alpha}_t${threshold}"
        fi
      done
    done
  done
done
