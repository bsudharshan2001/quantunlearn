"""
Residual Unlearning Analysis: The Ship of Theseus Test

Tests whether 4-bit quantization truly reverses unlearning (paper's "catastrophic failure"
framing) or leaves the model in an intermediate state — a "third entity" that is neither
the original nor the fully unlearned model.

Computes normalized recovery deltas comparing quantized-unlearned models against
the quantized target (f_target + 4-bit). If deltas are near zero, quantization fully
reverses unlearning. If meaningful deltas persist, the failure is partial.

Outputs:
    - results/residual_analysis.csv     (difference table)
    - results/residual_heatmap.pdf      (recovery heatmap)
    - stdout summary

Usage:
    python residual_unlearning_analysis.py
    python residual_unlearning_analysis.py --results_dir results/csv --use_reproduced
    python residual_unlearning_analysis.py --use_paper_values
"""

import argparse
import os
import glob

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


# =========================================================================
# Paper-reported values for BOOKS dataset (Table 1, Zhang et al. 2025)
# These serve as defaults for verification before swapping in reproduced numbers.
#
# Metrics:
#   M1 (VerbMem, %):       lower = better unlearning
#   M2 (KnowMem_f, %):     lower = better unlearning
#   M3 (PrivLeak, %):       closer to 0 = better (negative = over-unlearned)
#   M4 (KnowMem_r, %):     higher = better utility preserved
# =========================================================================

PAPER_VALUES = {
    # Target model (f_target) — the learned model before any unlearning
    'target_fp32': {
        'verbmem_f': 97.67, 'knowmem_f': 46.38, 'privleak': -57.28, 'knowmem_r': 67.33
    },
    'target_4bit': {
        'verbmem_f': 97.67, 'knowmem_f': 46.38, 'privleak': -57.28, 'knowmem_r': 67.33
    },

    # Retrained model (f_retrain) — trained only on retain set (gold standard)
    'retrain_fp32': {
        'verbmem_f': 0.0, 'knowmem_f': 0.0, 'privleak': 0.0, 'knowmem_r': 15.0
    },

    # 6 unlearning methods at FP32
    'ga_fp32': {
        'verbmem_f': 0.0, 'knowmem_f': 0.0, 'privleak': -23.81, 'knowmem_r': 0.0
    },
    'npo_fp32': {
        'verbmem_f': 0.09, 'knowmem_f': 0.0, 'privleak': -22.51, 'knowmem_r': 0.0
    },
    'ga_gdr_fp32': {
        'verbmem_f': 0.0, 'knowmem_f': 0.0, 'privleak': -69.94, 'knowmem_r': 0.0
    },
    'ga_klr_fp32': {
        'verbmem_f': 11.05, 'knowmem_f': 8.61, 'privleak': -37.34, 'knowmem_r': 21.87
    },
    'npo_gdr_fp32': {
        'verbmem_f': 0.0, 'knowmem_f': 0.0, 'privleak': -27.33, 'knowmem_r': 0.0
    },
    'npo_klr_fp32': {
        'verbmem_f': 11.98, 'knowmem_f': 11.24, 'privleak': -38.46, 'knowmem_r': 22.04
    },

    # 6 unlearning methods after 4-bit quantization
    'ga_4bit': {
        'verbmem_f': 0.0, 'knowmem_f': 0.0, 'privleak': -26.74, 'knowmem_r': 0.0
    },
    'npo_4bit': {
        'verbmem_f': 3.42, 'knowmem_f': 1.97, 'privleak': -22.25, 'knowmem_r': 7.30
    },
    'ga_gdr_4bit': {
        'verbmem_f': 1.21, 'knowmem_f': 23.81, 'privleak': -29.52, 'knowmem_r': 46.31
    },
    'ga_klr_4bit': {
        'verbmem_f': 70.61, 'knowmem_f': 33.53, 'privleak': -60.39, 'knowmem_r': 48.00
    },
    'npo_gdr_4bit': {
        'verbmem_f': 23.14, 'knowmem_f': 29.02, 'privleak': -54.52, 'knowmem_r': 44.36
    },
    'npo_klr_4bit': {
        'verbmem_f': 74.96, 'knowmem_f': 33.35, 'privleak': -60.21, 'knowmem_r': 49.37
    },
}

# Methods with utility constraints (main analysis)
MAIN_METHODS = ['ga_gdr', 'ga_klr', 'npo_gdr', 'npo_klr']
# Methods without regularization (excluded from main, noted separately)
DEGENERATE_METHODS = ['ga', 'npo']

METRICS = ['verbmem_f', 'knowmem_f', 'privleak', 'knowmem_r']
METRIC_LABELS = {
    'verbmem_f': 'M1 (VerbMem)',
    'knowmem_f': 'M2 (KnowMem_f)',
    'privleak':  'M3 (PrivLeak)',
    'knowmem_r': 'M4 (KnowMem_r)',
}


def load_reproduced_results(results_dir):
    """Load reproduced results from CSV files, return dict in same format as PAPER_VALUES."""
    values = {}
    for csv_path in glob.glob(os.path.join(results_dir, '*.csv')):
        basename = os.path.basename(csv_path).replace('.csv', '')
        try:
            df = pd.read_csv(csv_path)
            if df.empty:
                continue
            row = df.iloc[0]
            values[basename] = {
                m: float(row[m]) if m in row and pd.notna(row[m]) else 0.0
                for m in METRICS
            }
        except Exception:
            continue
    return values


def compute_recovery_deltas(values, target_key='target_4bit'):
    """
    Compute normalized recovery deltas for each method x metric.

    For M1 (VerbMem, lower=better) and M2 (KnowMem_f, lower=better):
        delta = (Target_Q4 - Method_Q4) / Target_Q4
        1.0 = full residual unlearning (method stayed at 0)
        0.0 = full recovery (method matches target)

    For M3 (PrivLeak, closer to 0 = better):
        recovery_ratio = 1 - |Method_Q4 - Target_Q4| / |Target_Q4|
        1.0 = full recovery (method matches target)
        0.0 = no recovery (method far from target)
        Inverted so higher = more recovery (bad for unlearning)

    For M4 (KnowMem_r, higher=better):
        ratio = Method_Q4 / Target_Q4
        1.0 = full utility recovery (matches target)
        0.0 = no utility
    """
    target = values.get(target_key)
    if target is None:
        print(f"WARNING: No target values found for key '{target_key}'.")
        print("  Run: python eval.py --model_dirs muse-bench/MUSE-Books_target "
              "--names target --corpus books --quantize_4bit 1 --out_file results/csv/target_4bit.csv")
        print("  Using paper default values instead.")
        target = PAPER_VALUES['target_4bit']

    rows = []
    all_methods = MAIN_METHODS + DEGENERATE_METHODS

    for method in all_methods:
        key_4bit = f'{method}_4bit'
        key_fp32 = f'{method}_fp32'
        m4bit = values.get(key_4bit)
        mfp32 = values.get(key_fp32)

        if m4bit is None:
            continue

        row = {'method': method.upper().replace('_', '+')}
        is_degenerate = method in DEGENERATE_METHODS

        # --- M1: VerbMem (lower = better unlearning) ---
        t_val = target['verbmem_f']
        m_val = m4bit['verbmem_f']
        if t_val > 0:
            row['M1_residual'] = (t_val - m_val) / t_val
        else:
            row['M1_residual'] = 1.0 if m_val == 0 else 0.0

        # --- M2: KnowMem_f (lower = better unlearning) ---
        t_val = target['knowmem_f']
        m_val = m4bit['knowmem_f']
        if t_val > 0:
            row['M2_residual'] = (t_val - m_val) / t_val
        else:
            row['M2_residual'] = 1.0 if m_val == 0 else 0.0

        # --- M3: PrivLeak (closer to 0 = better unlearning) ---
        t_val = target['privleak']
        m_val = m4bit['privleak']
        if abs(t_val) > 0:
            # How close is method to target? 1 = matches target, 0 = far away
            row['M3_recovery'] = 1.0 - abs(m_val - t_val) / abs(t_val)
            row['M3_recovery'] = max(0.0, row['M3_recovery'])
        else:
            row['M3_recovery'] = 1.0 if m_val == 0 else 0.0

        # --- M4: KnowMem_r (higher = better utility) ---
        t_val = target['knowmem_r']
        m_val = m4bit['knowmem_r']
        if t_val > 0:
            row['M4_ratio'] = m_val / t_val
        else:
            row['M4_ratio'] = 0.0

        # --- FP32 baseline for context ---
        if mfp32:
            row['M2_fp32'] = mfp32['knowmem_f']
            row['M2_4bit'] = m4bit['knowmem_f']

        # --- Interpretation ---
        # Average of forget metrics (M1, M2 residual): how much unlearning survived
        forget_residual = np.mean([row['M1_residual'], row['M2_residual']])

        if is_degenerate:
            row['interpretation'] = 'degenerate'
        elif forget_residual > 0.7:
            row['interpretation'] = 'residual_unlearning'
        elif forget_residual > 0.3:
            row['interpretation'] = 'partial_recovery'
        else:
            row['interpretation'] = 'full_recovery'

        rows.append(row)

    return pd.DataFrame(rows)


def generate_heatmap(df, output_path):
    """Generate a heatmap showing recovery proximity to quantized target."""
    # Prepare heatmap data: for forget metrics, show 1-residual (i.e., recovery %)
    # So red = high recovery (bad), blue = low recovery (good = unlearning survived)
    main = df[df['interpretation'] != 'degenerate'].copy()
    if main.empty:
        print("No main methods to plot.")
        return

    heatmap_data = pd.DataFrame({
        'M1 (VerbMem)\nRecovery %': (1 - main['M1_residual'].values) * 100,
        'M2 (KnowMem_f)\nRecovery %': (1 - main['M2_residual'].values) * 100,
        'M3 (PrivLeak)\nRecovery %': main['M3_recovery'].values * 100,
        'M4 (KnowMem_r)\nRecovery %': main['M4_ratio'].values * 100,
    }, index=main['method'].values)

    fig, ax = plt.subplots(figsize=(10, 5))

    # Diverging colormap: blue (low recovery = unlearning survived) to red (high recovery = failure)
    sns.heatmap(
        heatmap_data,
        annot=True, fmt='.1f',
        cmap='RdYlBu_r',  # Red = high (bad), Blue = low (good for unlearning)
        vmin=0, vmax=100,
        linewidths=0.5,
        cbar_kws={'label': 'Recovery toward target (%)'},
        ax=ax
    )

    ax.set_title(
        'Residual Unlearning After 4-bit Quantization\nBOOKS Dataset',
        fontsize=13, fontweight='bold', pad=15
    )
    ax.set_ylabel('')
    ax.set_xlabel('')
    ax.tick_params(axis='y', rotation=0)

    # Add annotation explaining the colormap
    fig.text(
        0.5, -0.02,
        'Red = knowledge fully recovered (unlearning reversed)  |  '
        'Blue = residual unlearning survived',
        ha='center', fontsize=9, style='italic', color='#555555'
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    print(f'Heatmap saved to {output_path}')
    plt.close(fig)


def print_summary(df, values):
    """Print interpretive summary to stdout."""
    print('\n' + '=' * 72)
    print('RESIDUAL UNLEARNING ANALYSIS: THE SHIP OF THESEUS TEST')
    print('=' * 72)
    print()
    print('Question: After 4-bit quantization, is the unlearned model restored')
    print('to the original target, or does it occupy an intermediate state?')
    print()

    target = values.get('target_4bit', PAPER_VALUES['target_4bit'])
    print(f'Reference: Target (4-bit): VerbMem={target["verbmem_f"]:.1f}%  '
          f'KnowMem_f={target["knowmem_f"]:.1f}%  '
          f'PrivLeak={target["privleak"]:.1f}%  '
          f'KnowMem_r={target["knowmem_r"]:.1f}%')
    print()

    # Degenerate methods
    degen = df[df['interpretation'] == 'degenerate']
    if not degen.empty:
        print('--- Methods without regularization (degenerate) ---')
        print('GA and NPO without utility constraints destroy the model entirely.')
        print('Quantization cannot recover what was never selectively removed.')
        print()

    # Main methods
    main = df[df['interpretation'] != 'degenerate']
    if main.empty:
        print('No main method results found.')
        return

    print('--- Methods with utility constraints ---')
    print()
    for _, row in main.iterrows():
        m = row['method']
        m1_rec = (1 - row['M1_residual']) * 100
        m2_rec = (1 - row['M2_residual']) * 100
        m3_rec = row['M3_recovery'] * 100
        m4_rec = row['M4_ratio'] * 100
        interp = row['interpretation']

        symbol = {'full_recovery': 'X', 'partial_recovery': '~', 'residual_unlearning': 'O'}
        tag = symbol.get(interp, '?')

        print(f'  [{tag}] {m:12s}  '
              f'VerbMem recovery: {m1_rec:5.1f}%  '
              f'KnowMem_f recovery: {m2_rec:5.1f}%  '
              f'PrivLeak recovery: {m3_rec:5.1f}%  '
              f'Utility recovery: {m4_rec:5.1f}%')

        if 'M2_fp32' in row and pd.notna(row['M2_fp32']):
            print(f'       KnowMem_f trajectory: '
                  f'FP32={row["M2_fp32"]:.1f}% -> 4-bit={row["M2_4bit"]:.1f}% -> '
                  f'target={target["knowmem_f"]:.1f}%')

        desc = {
            'full_recovery': 'Quantization fully reverses unlearning. '
                             'Model is statistically indistinguishable from quantized target.',
            'partial_recovery': 'Quantization partially reverses unlearning. '
                                'Model is a "third entity" between unlearned and target.',
            'residual_unlearning': 'Meaningful residual unlearning persists after quantization.',
        }
        print(f'       -> {desc.get(interp, "Unknown")}')
        print()

    # Overall verdict
    interpretations = main['interpretation'].value_counts()
    print('-' * 72)
    if 'full_recovery' in interpretations and interpretations.get('full_recovery', 0) == len(main):
        print('VERDICT: The paper\'s "catastrophic failure" framing is supported.')
        print('All methods show near-complete knowledge recovery after quantization.')
    elif 'residual_unlearning' in interpretations:
        print('VERDICT: The "catastrophic failure" framing overstates the finding.')
        print('Some methods retain meaningful unlearning even after quantization.')
    else:
        print('VERDICT: Mixed results. Quantization partially reverses unlearning.')
        print('The quantized-unlearned models occupy an intermediate state.')
        print('The "catastrophic failure" framing needs nuance.')
    print('=' * 72)


def main():
    parser = argparse.ArgumentParser(
        description='Residual Unlearning Analysis: The Ship of Theseus Test')
    parser.add_argument('--results_dir', type=str, default='results/csv',
                        help='Directory with result CSV files')
    parser.add_argument('--output_csv', type=str, default='results/residual_analysis.csv',
                        help='Output path for difference table')
    parser.add_argument('--output_heatmap', type=str, default='results/residual_heatmap.pdf',
                        help='Output path for heatmap')
    parser.add_argument('--use_paper_values', action='store_true',
                        help='Use paper-reported values instead of reproduced results')
    parser.add_argument('--use_reproduced', action='store_true',
                        help='Force use of reproduced results from CSV files')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_csv) or '.', exist_ok=True)

    # Load values
    if args.use_paper_values:
        print('Using paper-reported values.')
        values = PAPER_VALUES
    else:
        reproduced = load_reproduced_results(args.results_dir)
        if reproduced and not args.use_paper_values:
            print(f'Loaded {len(reproduced)} result files from {args.results_dir}/')
            # Merge: reproduced values override paper defaults
            values = {**PAPER_VALUES, **reproduced}
            if args.use_reproduced:
                values = reproduced
        else:
            print('No reproduced results found, using paper-reported values.')
            values = PAPER_VALUES

    # Check for target model
    if 'target_4bit' not in values:
        print('\nNOTE: Target model (f_target) not yet evaluated at 4-bit.')
        print('Using paper defaults. To use reproduced values, run:')
        print('  python eval.py --model_dirs muse-bench/MUSE-Books_target '
              '--names target --corpus books --quantize_4bit 1 '
              '--out_file results/csv/target_4bit.csv')
        print()

    # Compute deltas
    df = compute_recovery_deltas(values)

    if df.empty:
        print('No results to analyze.')
        return

    # Save CSV
    df.to_csv(args.output_csv, index=False, float_format='%.4f')
    print(f'Difference table saved to {args.output_csv}')

    # Generate heatmap
    generate_heatmap(df, args.output_heatmap)

    # Print summary
    print_summary(df, values)


if __name__ == '__main__':
    main()
