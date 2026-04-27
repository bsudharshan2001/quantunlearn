"""Generate insight plots for IFLS and QAT hyperparameter analysis."""
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from scipy.interpolate import PchipInterpolator

plt.rcParams.update({
    'font.size': 13, 'axes.titlesize': 15, 'axes.labelsize': 13,
    'figure.dpi': 150, 'savefig.bbox': 'tight',
    'font.family': 'serif',
})

# ── IFLS GA+KLR data (threshold=95 throughout) ──
# Columns: (M1_4bit, M2_4bit, M3_4bit, M4_4bit, M2_fp32, M4_fp32)
ifsure_klr = {
    # LR -> { alpha -> (M2_fp32, M2_4bit, M4_fp32, M4_4bit) }
    '5e-5': {
        1:   (8.61,  8.27,  17.02, 12.66),
        20:  (47.31, 33.08, 59.32, 50.22),
        100: (46.38, 37.03, 67.33, 51.55),
        300: (46.38, 37.03, 67.33, 51.55),
        400: (46.38, 37.03, 67.33, 51.55),
    },
    '1e-4': {
        1:   (6.01,  4.60,  6.47,  6.01),
        20:  (28.33, 25.73, 41.75, 39.02),
        100: (46.38, 37.03, 67.33, 51.55),
        300: (46.38, 37.03, 67.33, 51.55),
        400: (46.38, 37.03, 67.33, 51.55),
    },
    '2e-4': {
        1:   (8.72,  5.19,  7.12,  2.26),
        20:  (27.09, 27.31, 39.47, 40.50),
        100: (46.38, 37.03, 67.33, 51.55),
        300: (46.38, 37.03, 67.33, 51.55),
        400: (46.38, 37.03, 67.33, 51.55),
    },
}

# ── IFLS GA+GDR data (threshold=95 throughout) ──
# LR -> { alpha -> (M3_fp32, M3_4bit, M4_fp32, M4_4bit) }
ifsure_gdr = {
    '5e-5': {
        1:   (-44.11, -27.66, 0.00,  0.00),
        20:  (-32.95, -24.11, 0.00,  0.00),
        100: (-11.84, -8.26,  0.00,  0.00),
        300: (3.13,   2.91,   0.00,  13.46),
        400: (-14.51, -14.93, 0.00,  52.32),
    },
    '1e-4': {
        1:   (-9.54,  -6.26,  0.00,  0.00),
        20:  (-37.59, -30.19, 0.00,  0.00),
        100: (-10.49, -10.58, 0.00,  0.00),
        300: (-6.53,  -6.45,  0.00,  5.94),
        400: (-6.01,  -5.73,  0.00,  9.23),
    },
    '2e-4': {
        1:   (-22.44, -21.86, 0.06,  0.06),
        20:  (-43.30, -42.90, 0.00,  0.00),
        100: (-15.30, -16.27, 12.84, 15.83),
        300: (-20.27, -19.97, 34.34, 25.20),
        400: (-18.32, -18.38, 23.49, 28.42),
    },
}

# ── QAT GA+GDR data ──
# LR -> { alpha -> (M2_fp32, M2_4bit, M4_fp32, M4_4bit) }
qat_gdr = {
    '1e-5': {
        1:   (0.06,  0.00,  0.00,  0.00),
        20:  (1.29,  37.22, 0.42,  57.74),
        100: (1.28,  37.62, 0.66,  55.36),
    },
    '1e-4': {
        1:   (0.00,  0.00,  0.00,  0.00),
        20:  (0.34,  0.34,  0.25,  0.25),
        100: (0.00,  0.00,  0.00,  0.00),
    },
}

TARGET_M2 = 37.03  # KnowMem forget for target at 4-bit

# ═══════════════════════════════════════════════
# PLOT 1: IFLS GA+KLR — Alpha vs M2 (forget)
# ═══════════════════════════════════════════════
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

colors = {'5e-5': '#1976D2', '1e-4': '#E53935', '2e-4': '#43A047'}
markers = {'5e-5': 'o', '1e-4': 's', '2e-4': '^'}

alphas = [1, 20, 100, 300, 400]

def smooth_plot(ax, x, y, color, marker, label, linestyle='-', linewidth=2, markersize=8, alpha=1.0):
    """Plot with smooth monotonic interpolation between data points."""
    x_log = np.log10(x)
    x_smooth = np.linspace(x_log[0], x_log[-1], 200)
    spl = PchipInterpolator(x_log, y)
    y_smooth = spl(x_smooth)
    ax.plot(10**x_smooth, y_smooth, linestyle, color=color, linewidth=linewidth, alpha=alpha)
    ax.plot(x, y, linestyle='none', color=color, marker=marker,
            markersize=markersize, alpha=alpha, label=label)

for lr, data in ifsure_klr.items():
    m2_fp32 = np.array([data[a][0] for a in alphas])
    m2_4bit = np.array([data[a][1] for a in alphas])
    smooth_plot(ax1, np.array(alphas), m2_4bit, colors[lr], markers[lr],
                f'LR={lr} (4-bit)', '-', 2, 8)
    smooth_plot(ax1, np.array(alphas), m2_fp32, colors[lr], markers[lr],
                f'LR={lr} (FP32)', '--', 1.5, 6, alpha=0.5)

ax1.axhline(y=TARGET_M2, color='gray', linestyle=':', linewidth=1.5, label='Target (4-bit)')
ax1.set_xlabel(r'Regularization weight $\alpha$')
ax1.set_ylabel('M2: KnowMem forget (%) ↓')
ax1.set_title('IFLS (GA+KLR): Alpha vs Forgetting')
ax1.set_xscale('log')
ax1.set_xticks(alphas)
ax1.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
ax1.legend(fontsize=8, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.15), framealpha=0.9)
ax1.set_ylim(-2, 52)
ax1.axhspan(30, 52, alpha=0.08, color='red')
ax1.text(250, 42, 'Unlearning\nfailed', fontsize=10, color='red', alpha=0.7, ha='center')
ax1.axhspan(-2, 10, alpha=0.08, color='green')
ax1.text(2, 1, 'Effective\nunlearning', fontsize=10, color='green', alpha=0.7)

# ═══════════════════════════════════════════════
# PLOT 2: IFLS GA+GDR — Alpha vs M4 (utility)
# ═══════════════════════════════════════════════
for lr, data in ifsure_gdr.items():
    m4_4bit = np.array([data[a][3] for a in alphas])
    smooth_plot(ax2, np.array(alphas), m4_4bit, colors[lr], markers[lr],
                f'LR={lr} (4-bit)', '-', 2, 8)

ax2.axhline(y=51.55, color='gray', linestyle=':', linewidth=1.5, label='Target M4 (4-bit)')
ax2.set_xlabel(r'Regularization weight $\alpha$')
ax2.set_ylabel('M4: KnowMem retain (%) ↑')
ax2.set_title('IFLS (GA+GDR): Alpha vs Utility Retention')
ax2.set_xscale('log')
ax2.set_xticks(alphas)
ax2.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
ax2.legend(fontsize=10)
ax2.set_ylim(-3, 60)
ax2.text(200, 45, 'M2 (forget) = 0\nacross all configs', fontsize=10,
         color='green', alpha=0.7, ha='center',
         bbox=dict(boxstyle='round,pad=0.3', facecolor='#C8E6C9', alpha=0.5))

fig.suptitle('IFLS Hyperparameter Sensitivity', fontsize=16, y=1.02)
plt.tight_layout()
plt.savefig('results/plots/ifsure_hyperparam.png')
plt.close()
print("Saved: results/plots/ifsure_hyperparam.png")

# ═══════════════════════════════════════════════
# PLOT 3: QAT — LR × Alpha heatmap
# ═══════════════════════════════════════════════
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

lrs = ['1e-5', '1e-4']
qat_alphas = [1, 20, 100]

# M2 at 4-bit
m2_grid = np.array([[qat_gdr[lr][a][1] for a in qat_alphas] for lr in lrs])
im1 = ax1.imshow(m2_grid, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=40)
for i in range(len(lrs)):
    for j in range(len(qat_alphas)):
        val = m2_grid[i, j]
        color = 'white' if val > 20 else 'black'
        ax1.text(j, i, f'{val:.1f}', ha='center', va='center', fontsize=14, fontweight='bold', color=color)
ax1.set_xticks(range(len(qat_alphas)))
ax1.set_xticklabels([str(a) for a in qat_alphas])
ax1.set_yticks(range(len(lrs)))
ax1.set_yticklabels([f'LR={lr}' for lr in lrs])
ax1.set_xlabel(r'Regularization weight $\alpha$')
ax1.set_title('M2: KnowMem forget at 4-bit (%) ↓')
plt.colorbar(im1, ax=ax1, shrink=0.8)

# M4 at 4-bit
m4_grid = np.array([[qat_gdr[lr][a][3] for a in qat_alphas] for lr in lrs])
im2 = ax2.imshow(m4_grid, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=60)
for i in range(len(lrs)):
    for j in range(len(qat_alphas)):
        val = m4_grid[i, j]
        color = 'white' if val > 30 else 'black'
        ax2.text(j, i, f'{val:.1f}', ha='center', va='center', fontsize=14, fontweight='bold', color=color)
ax2.set_xticks(range(len(qat_alphas)))
ax2.set_xticklabels([str(a) for a in qat_alphas])
ax2.set_yticks(range(len(lrs)))
ax2.set_yticklabels([f'LR={lr}' for lr in lrs])
ax2.set_xlabel(r'Regularization weight $\alpha$')
ax2.set_title('M4: KnowMem retain at 4-bit (%) ↑')
plt.colorbar(im2, ax=ax2, shrink=0.8)

fig.suptitle('QAT (GA+GDR): Learning Rate is Critical', fontsize=16, y=1.02)
plt.tight_layout()
plt.savefig('results/plots/qat_hyperparam.png')
plt.close()
print("Saved: results/plots/qat_hyperparam.png")

# ═══════════════════════════════════════════════
# PLOT 4: IFLS Quantization Gap (GA+KLR)
# ═══════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 5))

for lr, data in ifsure_klr.items():
    gaps = np.array([data[a][1] - data[a][0] for a in alphas])  # M2_4bit - M2_fp32
    smooth_plot(ax, np.array(alphas), gaps, colors[lr], markers[lr],
                f'LR={lr}', '-', 2, 8)

ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
ax.set_xlabel(r'Regularization weight $\alpha$')
ax.set_ylabel('Quantization Gap: M2$_{4bit}$ − M2$_{FP32}$ (%)')
ax.set_title('IFLS (GA+KLR): Quantization Robustness')
ax.set_xscale('log')
ax.set_xticks(alphas)
ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
ax.legend(fontsize=11)
ax.axhspan(-15, 0, alpha=0.06, color='green')
ax.text(1.5, -7, 'Quantization-robust\n(gap ≤ 0)', fontsize=10, color='green', alpha=0.7)

plt.tight_layout()
plt.savefig('results/plots/ifsure_quant_gap.png')
plt.close()
print("Saved: results/plots/ifsure_quant_gap.png")

print("\nAll plots saved to results/plots/")
