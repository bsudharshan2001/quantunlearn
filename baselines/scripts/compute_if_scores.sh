#!/bin/bash
# Compute DataInf IF scores per transformer block for IFLS
# Run this once before any IFLS unlearning experiments.

export CUDA_VISIBLE_DEVICES="0"
PYTHON="${PYTHON:-python}"

$PYTHON compute_if_scores.py \
    --model_dir muse-bench/MUSE-Books_target \
    --tokenizer_dir meta-llama/Llama-2-7b-hf \
    --forget_file ../data/books/raw/forget.txt \
    --retain_file ../data/books/raw/retain1.txt \
    --max_len 2048 \
    --max_forget_samples 100 \
    --max_retain_samples 50 \
    --reg_lambda 1e-3 \
    --output_file ../results/if_scores_books.json
