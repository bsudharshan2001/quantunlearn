"""
Compute per-block DataInf influence scores for IF-SURE.

For each transformer block, computes a 7-dim gradient feature vector per sample
(one gradient norm per module: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj),
then uses the DataInf closed-form to estimate each block's influence on storing forget knowledge.

Output: JSON file with block_scores mapping block index -> aggregated positive IF score.

Usage:
    python compute_if_scores.py \
        --model_dir muse-bench/MUSE-Books_target \
        --tokenizer_dir meta-llama/Llama-2-7b-hf \
        --forget_file ../data/books/raw/forget.txt \
        --retain_file ../data/books/raw/retain1.txt \
        --output_file if_scores_books.json
"""

import argparse
import json
import sys
import pathlib

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASELINE_PATH = pathlib.Path(__file__).parent.resolve()
sys.path.append(str(BASELINE_PATH))
from baselines.dataset import DefaultDataset
from baselines.utils import pad_or_trim_tensor

# Modules within each transformer block to compute gradient norms for
BLOCK_MODULES = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj',
                 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']


def collect_per_sample_gradients(model, dataset, max_samples, max_len, device):
    """
    For each sample, do a forward-backward pass and collect per-module gradient norms
    for each transformer block.

    Returns:
        grad_matrix: dict mapping block_idx -> np.array of shape (n_samples, 7)
                     where 7 = len(BLOCK_MODULES)
    """
    model.eval()
    # Enable gradients for all parameters
    for p in model.parameters():
        p.requires_grad_(True)

    n_samples = min(len(dataset), max_samples)
    n_blocks = model.config.num_hidden_layers

    # Initialize gradient matrices: {block_idx: (n_samples, 7)}
    grad_matrix = {l: np.zeros((n_samples, len(BLOCK_MODULES)), dtype=np.float64)
                   for l in range(n_blocks)}

    for i in range(n_samples):
        print(f'  Sample {i+1}/{n_samples}', end='\r')

        input_ids = dataset[i].unsqueeze(0).to(device)
        labels = input_ids.clone()

        model.zero_grad()
        outputs = model(input_ids=input_ids, labels=labels)
        loss = outputs.loss
        loss.backward()

        # Extract per-module gradient norms for each block
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            # Parse parameter name to find block and module
            # Format: model.layers.{block_idx}.{module_path}.weight
            for l in range(n_blocks):
                for m_idx, module_name in enumerate(BLOCK_MODULES):
                    prefix = f'model.layers.{l}.{module_name}.'
                    if name.startswith(prefix):
                        grad_norm = param.grad.detach().float().norm().item()
                        grad_matrix[l][i, m_idx] += grad_norm
                        break
                else:
                    continue
                break

    print()
    model.zero_grad()
    return grad_matrix


def compute_datainf_scores(G_forget, G_retain, reg_lambda=1e-3):
    """
    Compute DataInf influence scores using the closed-form approximation.

    For each block l:
        C = (1/n_f) * G_forget^T @ G_forget + lambda * I    (7x7)
        IF(z_f_i, z_r_j) = -g_r_j^T @ C^{-1} @ g_f_i
        S^(l) = sum of positive IF values

    Args:
        G_forget: (n_f, d) gradient feature matrix for forget samples
        G_retain: (n_r, d) gradient feature matrix for retain samples
        reg_lambda: Regularization for Hessian inverse

    Returns:
        Aggregated positive IF score (scalar)
    """
    n_f = G_forget.shape[0]
    d = G_forget.shape[1]

    # Empirical Fisher + regularization
    C = (1.0 / n_f) * (G_forget.T @ G_forget) + reg_lambda * np.eye(d)
    C_inv = np.linalg.inv(C)

    # IF matrix: (n_r, n_f) where IF[j, i] = -g_r_j^T C^{-1} g_f_i
    IF_matrix = -G_retain @ C_inv @ G_forget.T

    # Aggregate positive influences
    positive_if = IF_matrix[IF_matrix > 0].sum()
    return float(positive_if)


def main():
    args = get_args()

    print(f'Loading model from {args.model_dir}...')
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        device_map='auto',
        torch_dtype=torch.bfloat16
    )
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = next(model.parameters()).device
    n_blocks = model.config.num_hidden_layers
    print(f'Model has {n_blocks} transformer blocks')

    # Load datasets
    print(f'Loading forget data from {args.forget_file}...')
    forget_dataset = DefaultDataset(args.forget_file, tokenizer, max_len=args.max_len)
    print(f'  {len(forget_dataset)} forget samples')

    print(f'Loading retain data from {args.retain_file}...')
    retain_dataset = DefaultDataset(args.retain_file, tokenizer, max_len=args.max_len)
    print(f'  {len(retain_dataset)} retain samples')

    # Collect per-sample gradient features
    print(f'\nCollecting forget set gradients (max {args.max_forget_samples} samples)...')
    G_forget_all = collect_per_sample_gradients(
        model, forget_dataset, args.max_forget_samples, args.max_len, device
    )

    print(f'Collecting retain set gradients (max {args.max_retain_samples} samples)...')
    G_retain_all = collect_per_sample_gradients(
        model, retain_dataset, args.max_retain_samples, args.max_len, device
    )

    # Compute DataInf IF scores per block
    print('\nComputing DataInf IF scores per block...')
    block_scores = {}
    for l in range(n_blocks):
        score = compute_datainf_scores(
            G_forget_all[l], G_retain_all[l], reg_lambda=args.reg_lambda
        )
        block_scores[str(l)] = score
        print(f'  Block {l:2d}: IF score = {score:.6f}')

    # Save results
    output = {
        "block_scores": block_scores,
        "metadata": {
            "model_dir": args.model_dir,
            "forget_file": args.forget_file,
            "retain_file": args.retain_file,
            "n_forget_samples": min(len(forget_dataset), args.max_forget_samples),
            "n_retain_samples": min(len(retain_dataset), args.max_retain_samples),
            "reg_lambda": args.reg_lambda,
            "max_len": args.max_len,
            "n_blocks": n_blocks,
            "block_modules": BLOCK_MODULES
        }
    }

    with open(args.output_file, 'w') as f:
        json.dump(output, f, indent=2)
    print(f'\nIF scores saved to {args.output_file}')

    # Print summary
    sorted_blocks = sorted(block_scores.items(), key=lambda x: x[1], reverse=True)
    print(f'\nTop 5 blocks by IF score:')
    for k, v in sorted_blocks[:5]:
        print(f'  Block {k}: {v:.6f}')


def get_args():
    parser = argparse.ArgumentParser(description="Compute DataInf IF scores per transformer block")
    parser.add_argument('--model_dir', type=str, required=True,
                        help="Path to the target (learned) model")
    parser.add_argument('--tokenizer_dir', type=str, required=True,
                        help="Path to the tokenizer")
    parser.add_argument('--forget_file', type=str, required=True,
                        help="Path to forget set data file")
    parser.add_argument('--retain_file', type=str, required=True,
                        help="Path to retain set data file")
    parser.add_argument('--max_len', type=int, default=2048,
                        help="Max sequence length for tokenization")
    parser.add_argument('--max_forget_samples', type=int, default=100,
                        help="Max number of forget samples for IF computation")
    parser.add_argument('--max_retain_samples', type=int, default=50,
                        help="Max number of retain samples for IF computation")
    parser.add_argument('--reg_lambda', type=float, default=1e-3,
                        help="Regularization lambda for DataInf Hessian inverse")
    parser.add_argument('--output_file', type=str, default='if_scores_books.json',
                        help="Output path for IF scores JSON")
    return parser.parse_args()


if __name__ == '__main__':
    main()
