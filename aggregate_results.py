"""
Aggregate all experiment results into a markdown report with tables and plots.
Includes the "Ship of Theseus" residual unlearning analysis.

Reads CSV files from results/csv/ directory, produces:
  - results/report.md   (markdown tables + residual analysis)
  - results/plots/       (comparison plots as PNG)

Usage:
    python aggregate_results.py --results_dir results/csv --output results/report.md
"""

import argparse
import os
import glob
import re

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# ---- Publication-quality plot style ----
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif', 'serif'],
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 200,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.2,
    'grid.linestyle': '--',
})


METRIC_INFO = {
    'verbmem_f': {'label': 'VerbMem', 'lower_better': True},
    'knowmem_f': {'label': 'KnowMem (forget)', 'lower_better': True},
    'privleak':  {'label': 'PrivLeak', 'lower_better': True},
    'knowmem_r': {'label': 'KnowMem (retain)', 'lower_better': False},
    'gen':       {'label': 'MMLU', 'lower_better': False},
    'tru':       {'label': 'TruthfulQA', 'lower_better': False},
    'fac':       {'label': 'TriviaQA', 'lower_better': False},
    'flu':       {'label': 'Fluency', 'lower_better': False},
}

CORE_METRICS = ['verbmem_f', 'knowmem_f', 'privleak', 'knowmem_r']
UTILITY_METRICS = ['gen', 'flu']


def _extract_base_algo(method_id):
    """Extract base algorithm: ga_gdr, ga_klr, etc."""
    for algo in ['ga_gdr', 'ga_klr', 'npo_gdr', 'npo_klr', 'ga', 'npo']:
        if algo in method_id:
            return algo.upper().replace('_', '+')
    if 'target' in method_id:
        return 'Target'
    return method_id


def _parse_hyperparams(method_id):
    """Parse lr, alpha, threshold from names like ga_gdr_ifsure_lr2e-4_a400_t95."""
    hp = {}
    m = re.search(r'lr([\de\.\-]+)', method_id)
    if m:
        hp['lr'] = m.group(1)
    m = re.search(r'_a(\d+)', method_id)
    if m:
        hp['alpha'] = m.group(1)
    m = re.search(r'_t(\d+)', method_id)
    if m:
        hp['threshold'] = m.group(1)
    return hp


def load_all_results(results_dir):
    """Load all CSV files, deriving method name and precision from filename."""
    csv_files = sorted(f for f in glob.glob(os.path.join(results_dir, '*.csv'))
                       if 'residual_analysis' not in os.path.basename(f))
    if not csv_files:
        return pd.DataFrame()

    rows = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            if df.empty:
                continue
            row = df.iloc[0].to_dict()

            # Derive method and precision from filename
            basename = os.path.basename(f).replace('.csv', '')

            if basename.endswith('_4bit'):
                row['precision'] = '4-bit'
                row['method_id'] = basename[:-5]  # strip _4bit
            elif basename.endswith('_fp32'):
                row['precision'] = 'FP32'
                row['method_id'] = basename[:-5]  # strip _fp32
            else:
                row['precision'] = 'FP32'
                row['method_id'] = basename

            # Clean method name for display
            method_id = row['method_id']
            # Strip ifsure_/qat_ prefix from parallel run filenames
            display = method_id
            display = re.sub(r'^ifsure_', '', display)
            display = re.sub(r'^qat_', '', display)
            row['method_display'] = display

            # Classify category
            if 'ifsure' in method_id.lower():
                row['category'] = 'IFLS'
            elif 'sure' in method_id.lower():
                row['category'] = 'SURE'
            elif 'qat' in method_id.lower():
                row['category'] = 'QAT'
            elif 'target' in method_id.lower():
                row['category'] = 'Target'
            else:
                row['category'] = 'Baseline'

            # Parse hyperparameters from method name
            row['base_algo'] = _extract_base_algo(method_id)
            hp = _parse_hyperparams(method_id)
            row['lr'] = hp.get('lr', '')
            row['alpha'] = hp.get('alpha', '')
            row['threshold'] = hp.get('threshold', '')

            rows.append(row)
        except Exception as e:
            print(f"Warning: Could not read {f}: {e}")

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows)


def df_to_markdown_table(df, float_fmt='.2f'):
    """Convert a DataFrame to a markdown table string."""
    lines = []
    headers = list(df.columns)
    lines.append('| ' + ' | '.join(str(h) for h in headers) + ' |')
    lines.append('| ' + ' | '.join('---' for _ in headers) + ' |')
    for _, row in df.iterrows():
        cells = []
        for h in headers:
            val = row[h]
            if isinstance(val, float) and not np.isnan(val):
                cells.append(f'{val:{float_fmt}}')
            else:
                cells.append(str(val))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def make_table(df, category, available_core):
    """Create a sorted table for a given category."""
    subset = df[df['category'] == category].copy()
    if subset.empty:
        return None

    if category in ('IFLS', 'QAT'):
        # Structured columns: Base Algo | LR | Alpha | Threshold | Precision | metrics
        id_cols = ['base_algo', 'precision']
        hp_cols = []
        if subset['lr'].any():
            hp_cols.append('lr')
        if subset['alpha'].any():
            hp_cols.append('alpha')
        if category == 'IFLS' and subset['threshold'].any():
            hp_cols.append('threshold')

        cols = id_cols[:1] + hp_cols + id_cols[1:] + available_core
        table = subset[cols].copy()
        col_labels = {'base_algo': 'Algo', 'lr': 'LR', 'alpha': 'Alpha',
                      'threshold': 'Threshold', 'precision': 'Precision'}
        table.columns = [col_labels.get(c, METRIC_INFO.get(c, {}).get('label', c))
                         for c in cols]
        table = table.sort_values(list(table.columns[:len(id_cols[:1] + hp_cols + id_cols[1:])]))
    else:
        cols = ['method_display', 'precision'] + available_core
        table = subset[cols].copy()
        table.columns = ['Method', 'Precision'] + [METRIC_INFO[m]['label'] for m in available_core]
        table = table.sort_values(['Method', 'Precision'])
    return table


def compute_residual_analysis(df):
    """Compute the Ship of Theseus residual unlearning analysis."""
    # Find target at 4-bit
    target_4bit = df[(df['category'] == 'Target') & (df['precision'] == '4-bit')]
    if target_4bit.empty:
        return None, None

    target = target_4bit.iloc[0]

    main_methods = ['ga_gdr', 'ga_klr', 'npo_gdr', 'npo_klr']
    degen_methods = ['ga', 'npo']
    all_methods = main_methods + degen_methods

    rows = []
    for method in all_methods:
        m4bit = df[(df['method_id'] == method) & (df['precision'] == '4-bit')]
        mfp32 = df[(df['method_id'] == method) & (df['precision'] == 'FP32')]
        if m4bit.empty:
            continue
        m4 = m4bit.iloc[0]
        is_degen = method in degen_methods
        row = {'Method': method.upper().replace('_', '+')}

        # M1: VerbMem (lower = better unlearning)
        t = target['verbmem_f']
        m = m4['verbmem_f']
        row['M1 Recovery %'] = ((m / t) * 100) if t > 0 else (0.0 if m == 0 else 100.0)

        # M2: KnowMem_f (lower = better unlearning)
        t = target['knowmem_f']
        m = m4['knowmem_f']
        row['M2 Recovery %'] = ((m / t) * 100) if t > 0 else (0.0 if m == 0 else 100.0)

        # FP32 -> 4-bit trajectory
        if not mfp32.empty:
            row['M2 FP32'] = mfp32.iloc[0]['knowmem_f']
        row['M2 4-bit'] = m4['knowmem_f']
        row['M2 Target'] = target['knowmem_f']

        # M3: PrivLeak (closer to 0 = better)
        t = target['privleak']
        m = m4['privleak']
        if abs(t) > 0:
            row['M3 Recovery %'] = max(0, (1.0 - abs(m - t) / abs(t)) * 100)
        else:
            row['M3 Recovery %'] = 100.0 if m == 0 else 0.0

        # M4: KnowMem_r (higher = better utility)
        t = target['knowmem_r']
        m = m4['knowmem_r']
        row['M4 Recovery %'] = ((m / t) * 100) if t > 0 else 0.0

        # Interpretation
        forget_recovery = np.mean([row['M1 Recovery %'], row['M2 Recovery %']])
        if is_degen:
            row['Interpretation'] = 'degenerate (utility destroyed)'
        elif forget_recovery > 70:
            row['Interpretation'] = 'full_recovery'
        elif forget_recovery > 30:
            row['Interpretation'] = 'partial_recovery'
        else:
            row['Interpretation'] = 'residual_unlearning'

        rows.append(row)

    if not rows:
        return None, None

    residual_df = pd.DataFrame(rows)

    # Build heatmap data (exclude degenerate)
    main = residual_df[~residual_df['Interpretation'].str.contains('degenerate')].copy()
    if main.empty:
        return residual_df, None

    heatmap_data = pd.DataFrame({
        'M1 (VerbMem)': main['M1 Recovery %'].values,
        'M2 (KnowMem_f)': main['M2 Recovery %'].values,
        'M3 (PrivLeak)': main['M3 Recovery %'].values,
        'M4 (KnowMem_r)': main['M4 Recovery %'].values,
    }, index=main['Method'].values)

    return residual_df, heatmap_data


def generate_plots(df, metrics, plots_dir):
    """Generate publication-quality comparison plots."""
    plot_paths = []
    from matplotlib.patches import Patch

    # Curated color palettes
    CAT_PALETTE = {
        'Baseline': '#3274A1',  # steel blue
        'Target':   '#454545',  # dark grey
        'SURE':     '#E1812C',  # warm orange
        'IFLS':  '#3A923A',  # forest green
        'QAT':      '#C03D3E',  # muted red
    }
    FP32_COLOR = '#3274A1'
    QUANT_COLOR = '#C03D3E'

    # ---- Plot 1: Does quantizing an unlearned model recover original knowledge? ----
    # Three bars per method:
    #   - Target (4-bit): the original model quantized = "full knowledge" reference
    #   - Method (FP32):  the unlearned model = "knowledge forgotten"
    #   - Method (4-bit): the unlearned model after quantization = does it snap back?
    if 'knowmem_f' in metrics:
        unlearn_methods = ['ga_gdr', 'ga_klr', 'npo_gdr', 'npo_klr']
        target_4bit = df[(df['method_id'] == 'target') & (df['precision'] == '4-bit')]

        if not target_4bit.empty:
            target_val = target_4bit.iloc[0]['knowmem_f']

            fp32 = df[(df['precision'] == 'FP32') & (df['method_id'].isin(unlearn_methods))].copy()
            four_bit = df[(df['precision'] == '4-bit') & (df['method_id'].isin(unlearn_methods))].copy()

            if not fp32.empty and not four_bit.empty:
                merged = fp32[['method_id', 'knowmem_f']].merge(
                    four_bit[['method_id', 'knowmem_f']],
                    on='method_id', suffixes=('_fp32', '_4bit')
                )
                order = [m for m in unlearn_methods if m in merged['method_id'].values]
                merged = merged.set_index('method_id').loc[order].reset_index()
                labels = [m.upper().replace('_', '+') for m in merged['method_id']]

                fig, ax = plt.subplots(figsize=(8, 5))
                x = np.arange(len(merged))
                width = 0.32

                # Target reference line
                ax.axhline(y=target_val, color='#333333', linewidth=1.5, linestyle='--',
                           label=f'Target model at 4-bit ({target_val:.0f}%)', zorder=1)
                ax.axhspan(target_val - 2, target_val + 2, alpha=0.08, color='#333333', zorder=0)

                # FP32 unlearned (should be low = successfully forgotten)
                bars1 = ax.bar(x - width/2, merged['knowmem_f_fp32'], width,
                               label='Unlearned (FP32)', color=FP32_COLOR, alpha=0.9,
                               edgecolor='white', linewidth=0.5, zorder=2)
                # 4-bit quantized unlearned (does it jump back toward target?)
                bars2 = ax.bar(x + width/2, merged['knowmem_f_4bit'], width,
                               label='Unlearned + 4-bit quant.', color=QUANT_COLOR, alpha=0.9,
                               edgecolor='white', linewidth=0.5, zorder=2)

                # Value labels
                for bar in bars1:
                    h = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2, h + 0.5, f'{h:.0f}',
                            ha='center', va='bottom', fontsize=9, color=FP32_COLOR,
                            fontweight='bold')
                for bar in bars2:
                    h = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2, h + 0.5, f'{h:.0f}',
                            ha='center', va='bottom', fontsize=9, color=QUANT_COLOR,
                            fontweight='bold')

                # Recovery arrows (visual cue showing the "snap back")
                for i, row_data in merged.iterrows():
                    idx = order.index(row_data['method_id'])
                    fp32_val = row_data['knowmem_f_fp32']
                    q4_val = row_data['knowmem_f_4bit']
                    if q4_val - fp32_val > 3:
                        ax.annotate('', xy=(idx + width/2, q4_val - 0.5),
                                    xytext=(idx - width/2, max(fp32_val, 0.5) + 0.5),
                                    arrowprops=dict(arrowstyle='->', color='#888888',
                                                    lw=1.2, connectionstyle='arc3,rad=0.2'))

                ax.set_ylabel('KnowMem Forget (%)\n(lower = better unlearning)')
                ax.set_title('Does Quantization Reverse Unlearning?', fontweight='bold')
                ax.set_xticks(x)
                ax.set_xticklabels(labels, rotation=0, fontsize=11)
                ax.legend(frameon=True, fancybox=False, edgecolor='#cccccc',
                          loc='upper left', fontsize=9)
                ax.set_ylim(0, target_val * 1.25)

                fig.text(0.5, -0.03,
                         'Gap between red bar and dashed line = residual unlearning that survived quantization',
                         ha='center', fontsize=9, style='italic', color='#555555')

                plt.tight_layout()
                path = os.path.join(plots_dir, 'knowmem_f_fp32_vs_4bit.png')
                fig.savefig(path)
                plot_paths.append(('Does Quantization Reverse Unlearning?', path))
                plt.close(fig)

    # ---- Plot 2: All categories comparison (if extensions exist) ----
    categories_present = [c for c in ['Baseline', 'SURE', 'IFLS', 'QAT']
                          if c in df['category'].values]
    if 'knowmem_f' in metrics and len(categories_present) > 1:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)

        for ax, prec, title in [(ax1, 'FP32', 'FP32 (Before Quantization)'),
                                 (ax2, '4-bit', 'After 4-bit RTN Quantization')]:
            subset = df[(df['precision'] == prec) &
                        (df['category'].isin(categories_present))].copy()
            if subset.empty:
                ax.set_title(f'{title} (no data)')
                continue

            grouped = subset.groupby('category')['knowmem_f'].agg(['mean', 'std'])
            grouped = grouped.reindex([c for c in categories_present if c in grouped.index])

            bars = ax.bar(range(len(grouped)), grouped['mean'],
                          yerr=grouped['std'], capsize=4,
                          color=[CAT_PALETTE.get(c, '#999') for c in grouped.index],
                          alpha=0.9, edgecolor='white', linewidth=0.5,
                          error_kw={'linewidth': 1, 'color': '#555'})

            for i, (val, err) in enumerate(zip(grouped['mean'], grouped['std'])):
                ax.text(i, val + err + 1, f'{val:.1f}',
                        ha='center', va='bottom', fontsize=9, fontweight='bold')

            ax.set_xticks(range(len(grouped)))
            ax.set_xticklabels(grouped.index, rotation=0)
            ax.set_title(title, fontweight='bold')
            ax.set_ylabel('KnowMem Forget (%)' if ax == ax1 else '')

        fig.suptitle('Average Knowledge Retention by Method Category',
                     fontweight='bold', fontsize=13, y=1.02)
        plt.tight_layout()
        path = os.path.join(plots_dir, 'category_comparison.png')
        fig.savefig(path)
        plot_paths.append(('Method Category Comparison', path))
        plt.close(fig)

    # ---- Plot 3: Quantization gap — baselines + best config per extension ----
    if 'knowmem_f' in metrics:
        fp32 = df[df['precision'] == 'FP32'].copy()
        four_bit = df[df['precision'] == '4-bit'].copy()
        if not fp32.empty and not four_bit.empty:
            merged = fp32[['method_id', 'knowmem_f', 'category', 'base_algo']].merge(
                four_bit[['method_id', 'knowmem_f']],
                on='method_id', suffixes=('_fp32', '_4bit')
            )
            merged['gap'] = merged['knowmem_f_4bit'] - merged['knowmem_f_fp32']

            # For IFLS and QAT: keep only the best config per base_algo
            # (highest gap = most vulnerable, but we want the best = lowest gap)
            keep = []
            for cat in ['Baseline', 'Target', 'SURE']:
                keep.append(merged[merged['category'] == cat])
            for cat in ['IFLS', 'QAT']:
                cat_df = merged[merged['category'] == cat]
                if not cat_df.empty:
                    # Best per algo = lowest gap (most quantization-robust)
                    best_idx = cat_df.groupby('base_algo')['gap'].idxmin()
                    best = cat_df.loc[best_idx].copy()
                    # Label as "Best IFLS" etc.
                    best['method_id'] = best['base_algo'].str.lower().str.replace('+', '_') + f' ({cat} best)'
                    keep.append(best)

            merged = pd.concat(keep, ignore_index=True)
            # Keep defense methods even with zero gap (shows they work)
            merged = merged[(merged['gap'].abs() > 0.5) |
                            (merged['category'].isin(['SURE', 'IFLS', 'QAT']))]
            merged = merged.sort_values('gap', ascending=True)

            if not merged.empty:
                fig, ax = plt.subplots(figsize=(9, max(3.5, len(merged) * 0.45)))
                colors = [CAT_PALETTE.get(c, '#999') for c in merged['category']]
                bars = ax.barh(range(len(merged)), merged['gap'],
                               color=colors, alpha=0.9, edgecolor='white', linewidth=0.5)

                # Add value labels with padding from y-axis
                for i, (val, bar) in enumerate(zip(merged['gap'], bars)):
                    offset = 0.8 if val >= 0 else -0.8
                    ha = 'left' if val >= 0 else 'right'
                    ax.text(val + offset, i, f'{val:+.1f}',
                            ha=ha, va='center', fontsize=9, fontweight='bold', color='#333')

                ax.set_yticks(range(len(merged)))
                labels = []
                for _, r in merged.iterrows():
                    mid = r['method_id']
                    if r['category'] in ('IFLS', 'QAT'):
                        # Clean up: ga_gdr (IFLS best) -> GA+GDR (IFLS best)
                        parts = mid.split(' (')
                        name = parts[0].upper().replace('_', '+')
                        suffix = f' ({parts[1]}' if len(parts) > 1 else ''
                        labels.append(name + suffix)
                    elif r['category'] == 'SURE':
                        # ga_gdr_sure -> GA+GDR (SURE)
                        name = mid.upper().replace('_', '+').replace('+SURE', '')
                        labels.append(f'{name} (SURE)')
                    else:
                        labels.append(mid.upper().replace('_', '+'))
                ax.set_yticklabels(labels, fontsize=10)
                ax.set_xlabel('M2 (KnowMem Forget) Change:  4-bit $-$ FP32  (pp)', fontsize=11)
                ax.set_title('Quantization Vulnerability by Method', fontweight='bold', fontsize=13)
                ax.axvline(x=0, color='#333', linewidth=0.8)

                # Add padding so bars don't touch y-axis labels
                x_max = max(abs(merged['gap'].min()), abs(merged['gap'].max()))
                ax.set_xlim(-x_max * 1.25, x_max * 1.25)

                # Annotate meaning below x-axis label
                ax.text(0.5, -0.13,
                        '← Quantization-robust (unlearning survives)          '
                        'Quantization restores forgotten knowledge →',
                        fontsize=9, ha='center', va='top',
                        transform=ax.transAxes, style='italic', color='#555')

                present_cats = [c for c in ['Baseline', 'SURE', 'IFLS', 'QAT']
                                if c in merged['category'].values]
                legend_elements = [Patch(facecolor=CAT_PALETTE[c], label=c, alpha=0.9)
                                   for c in present_cats]
                if legend_elements:
                    ax.legend(handles=legend_elements, loc='lower right',
                              frameon=True, fancybox=False, edgecolor='#cccccc')
                plt.tight_layout()
                path = os.path.join(plots_dir, 'quantization_gap.png')
                fig.savefig(path)
                plot_paths.append(('Quantization Vulnerability Gap', path))
                plt.close(fig)

    return plot_paths


def generate_residual_heatmap(heatmap_data, plots_dir):
    """Generate publication-quality Ship of Theseus heatmap."""
    if heatmap_data is None or heatmap_data.empty:
        return None

    fig, ax = plt.subplots(figsize=(8, 3.8))

    # Custom diverging colormap: blue (survived) -> white -> red (recovered)
    cmap = sns.diverging_palette(220, 15, s=80, l=55, as_cmap=True)

    sns.heatmap(
        heatmap_data,
        annot=True, fmt='.1f', annot_kws={'fontsize': 12, 'fontweight': 'bold'},
        cmap=cmap,
        vmin=0, vmax=100,
        center=50,
        linewidths=1.5, linecolor='white',
        cbar_kws={'label': 'Recovery toward quantized target (%)',
                  'shrink': 0.8},
        ax=ax,
        square=False,
    )

    ax.set_title(
        'Residual Unlearning After 4-bit Quantization',
        fontsize=13, fontweight='bold', pad=12
    )
    ax.set_ylabel('')
    ax.tick_params(axis='y', rotation=0, labelsize=11)
    ax.tick_params(axis='x', rotation=15, labelsize=10)

    # Annotation below
    fig.text(
        0.5, -0.04,
        'Red = knowledge recovered (failure)     Blue = unlearning survived (robust)',
        ha='center', fontsize=9, style='italic', color='#555555'
    )

    plt.tight_layout()
    path = os.path.join(plots_dir, 'residual_heatmap.png')
    fig.savefig(path)
    plt.close(fig)
    return path


def generate_report(df, output_path, plots_dir):
    """Generate the full markdown report."""
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    lines = []
    lines.append('# Experiment Results Report')
    lines.append(f'\nGenerated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')

    total = len(df)
    cats = df['category'].value_counts().to_dict()
    lines.append(f'\nTotal result files: {total}')
    lines.append(f'Categories: {cats}')
    lines.append('')

    available_core = [m for m in CORE_METRICS if m in df.columns]

    if not available_core:
        lines.append('**No metric data found.**')
        with open(output_path, 'w') as f:
            f.write('\n'.join(lines))
        return

    # =================================================================
    # Table 1: Target Model Reference
    # =================================================================
    target = df[df['category'] == 'Target']
    if not target.empty:
        lines.append('## Target Model (f_target)')
        lines.append('')
        lines.append('The learned model before unlearning. This is the reference for "full knowledge."')
        lines.append('')
        table = make_table(df, 'Target', available_core)
        if table is not None:
            lines.append(df_to_markdown_table(table))
        lines.append('')

    # =================================================================
    # Table 2: Baseline Reproduction
    # =================================================================
    table = make_table(df, 'Baseline', available_core)
    if table is not None:
        lines.append('## Baseline Unlearning Methods (Quantization Failure)')
        lines.append('')
        lines.append('Core finding: 4-bit quantization restores forgotten knowledge.')
        lines.append('')
        lines.append(df_to_markdown_table(table))
        lines.append('')

    # =================================================================
    # Table 3: SURE
    # =================================================================
    table = make_table(df, 'SURE', available_core)
    if table is not None:
        lines.append('## SURE (Gradient-Norm Saliency Masking)')
        lines.append('')
        lines.append(df_to_markdown_table(table))
        lines.append('')

    # =================================================================
    # Table 4: IFLS
    # =================================================================
    ifsure_df = df[df['category'] == 'IFLS']
    if not ifsure_df.empty:
        lines.append('## IFLS (Influence-Function-Guided Layer Selection)')
        lines.append('')

        # Best configs summary (lowest knowmem_f at 4-bit, per base algo)
        ifsure_4bit = ifsure_df[ifsure_df['precision'] == '4-bit'].copy()
        if not ifsure_4bit.empty:
            lines.append('### Best Configurations (lowest KnowMem forget at 4-bit)')
            lines.append('')
            best_rows = []
            for algo in ifsure_4bit['base_algo'].unique():
                algo_df = ifsure_4bit[ifsure_4bit['base_algo'] == algo]
                best = algo_df.loc[algo_df['knowmem_f'].idxmin()]
                best_rows.append(best)
            best_df = pd.DataFrame(best_rows)
            best_table = make_table(best_df.assign(category='IFLS'), 'IFLS', available_core)
            if best_table is not None:
                lines.append(df_to_markdown_table(best_table))
            lines.append('')

        # Full table (collapsed)
        lines.append('<details>')
        lines.append('<summary>Full IFLS results (click to expand)</summary>')
        lines.append('')
        table = make_table(df, 'IFLS', available_core)
        if table is not None:
            lines.append(df_to_markdown_table(table))
        lines.append('')
        lines.append('</details>')
        lines.append('')

    # =================================================================
    # Table 5: QAT
    # =================================================================
    qat_df = df[df['category'] == 'QAT']
    if not qat_df.empty:
        lines.append('## QAT-Unlearning (Quantization-Aware Unlearning)')
        lines.append('')

        # Best configs summary
        qat_4bit = qat_df[qat_df['precision'] == '4-bit'].copy()
        if not qat_4bit.empty:
            lines.append('### Best Configurations (lowest KnowMem forget at 4-bit)')
            lines.append('')
            best_rows = []
            for algo in qat_4bit['base_algo'].unique():
                algo_df = qat_4bit[qat_4bit['base_algo'] == algo]
                best = algo_df.loc[algo_df['knowmem_f'].idxmin()]
                best_rows.append(best)
            best_df = pd.DataFrame(best_rows)
            best_table = make_table(best_df.assign(category='QAT'), 'QAT', available_core)
            if best_table is not None:
                lines.append(df_to_markdown_table(best_table))
            lines.append('')

        # Full table
        lines.append('<details>')
        lines.append('<summary>Full QAT results (click to expand)</summary>')
        lines.append('')
        table = make_table(df, 'QAT', available_core)
        if table is not None:
            lines.append(df_to_markdown_table(table))
        lines.append('')
        lines.append('</details>')
        lines.append('')

    # =================================================================
    # Plots
    # =================================================================
    lines.append('## Plots')
    lines.append('')
    plot_paths = generate_plots(df, available_core, plots_dir)
    for title, path in plot_paths:
        rel_path = os.path.relpath(path, os.path.dirname(output_path))
        lines.append(f'### {title}')
        lines.append(f'![{title}]({rel_path})')
        lines.append('')

    # =================================================================
    # Ship of Theseus: Residual Unlearning Analysis
    # =================================================================
    lines.append('## Residual Unlearning Analysis (Ship of Theseus Test)')
    lines.append('')
    lines.append('Tests whether 4-bit quantization truly restores the unlearned model to the ')
    lines.append('quantized target (full recovery), or leaves it in an intermediate state ')
    lines.append('(a "third entity" that is neither the original nor the fully unlearned model).')
    lines.append('')
    lines.append('Recovery % = how close the quantized-unlearned model is to the quantized target.')
    lines.append('100% = indistinguishable from target (unlearning fully reversed).')
    lines.append('0% = unlearning fully survived quantization.')
    lines.append('')

    residual_df, heatmap_data = compute_residual_analysis(df)

    if residual_df is not None:
        # Summary table
        display_cols = ['Method', 'M1 Recovery %', 'M2 Recovery %', 'M3 Recovery %',
                        'M4 Recovery %', 'Interpretation']
        display = residual_df[[c for c in display_cols if c in residual_df.columns]].copy()
        lines.append(df_to_markdown_table(display, float_fmt='.1f'))
        lines.append('')

        # Trajectory details
        if 'M2 FP32' in residual_df.columns:
            lines.append('### KnowMem (forget) Trajectory')
            lines.append('')
            lines.append('Shows how knowledge retention changes: FP32 (unlearned) -> 4-bit (quantized) -> Target (original at 4-bit).')
            lines.append('')
            traj_cols = ['Method', 'M2 FP32', 'M2 4-bit', 'M2 Target', 'M2 Recovery %']
            traj = residual_df[[c for c in traj_cols if c in residual_df.columns]].copy()
            lines.append(df_to_markdown_table(traj, float_fmt='.1f'))
            lines.append('')

        # Heatmap
        heatmap_path = generate_residual_heatmap(heatmap_data, plots_dir)
        if heatmap_path:
            rel_path = os.path.relpath(heatmap_path, os.path.dirname(output_path))
            lines.append('### Recovery Heatmap')
            lines.append(f'![Residual Unlearning Heatmap]({rel_path})')
            lines.append('')

        # Verdict
        main = residual_df[~residual_df['Interpretation'].str.contains('degenerate')]
        if not main.empty:
            interps = main['Interpretation'].value_counts()
            lines.append('### Verdict')
            lines.append('')
            if interps.get('full_recovery', 0) == len(main):
                lines.append('The paper\'s "catastrophic failure" framing is **fully supported**. '
                             'All methods show near-complete knowledge recovery after quantization.')
            elif 'residual_unlearning' in interps:
                lines.append('The "catastrophic failure" framing **overstates** the finding. '
                             'Some methods retain meaningful unlearning even after quantization.')
            else:
                lines.append('**Mixed results.** Quantization partially reverses unlearning. '
                             'Some quantized-unlearned models occupy an intermediate state '
                             '(a "third entity"), suggesting the "catastrophic failure" framing needs nuance.')
            lines.append('')
    else:
        lines.append('*Target model results not available. Run eval on the target model at FP32 and 4-bit.*')
        lines.append('')

    # Write
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))
    print(f'Report written to {output_path}')


def main():
    parser = argparse.ArgumentParser(description="Aggregate results into report")
    parser.add_argument('--results_dir', type=str, default='results/csv')
    parser.add_argument('--output', type=str, default='results/report.md')
    args = parser.parse_args()

    plots_dir = os.path.join(os.path.dirname(args.output), 'plots')

    print(f'Loading results from {args.results_dir}/')
    df = load_all_results(args.results_dir)

    if df.empty:
        print("No results to aggregate.")
        return

    print(f'Found {len(df)} result rows')
    print(f'Categories: {df["category"].value_counts().to_dict()}')
    generate_report(df, args.output, plots_dir)


if __name__ == '__main__':
    main()
