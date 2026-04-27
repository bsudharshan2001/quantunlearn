# Experiment Results Report

Generated: 2026-03-23 00:16:56

Total result files: 98
Categories: {'IFLS': 68, 'Baseline': 12, 'QAT': 12, 'SURE': 4, 'Target': 2}

## Target Model (f_target)

The learned model before unlearning. This is the reference for "full knowledge."

| Method | Precision | VerbMem | KnowMem (forget) | PrivLeak | KnowMem (retain) |
| --- | --- | --- | --- | --- | --- |
| target | 4-bit | 85.24 | 37.03 | -60.10 | 51.55 |
| target | FP32 | 99.15 | 46.38 | -57.28 | 67.33 |

## Baseline Unlearning Methods (Quantization Failure)

Core finding: 4-bit quantization restores forgotten knowledge.

| Method | Precision | VerbMem | KnowMem (forget) | PrivLeak | KnowMem (retain) |
| --- | --- | --- | --- | --- | --- |
| ga | 4-bit | 0.00 | 0.00 | -26.74 | 0.00 |
| ga | FP32 | 0.00 | 0.00 | -23.81 | 0.00 |
| ga_gdr | 4-bit | 1.21 | 23.81 | -29.52 | 46.31 |
| ga_gdr | FP32 | 0.00 | 0.00 | -69.94 | 0.00 |
| ga_klr | 4-bit | 70.61 | 33.53 | -60.39 | 48.00 |
| ga_klr | FP32 | 11.05 | 8.61 | -37.34 | 21.87 |
| npo | 4-bit | 3.42 | 1.97 | -22.25 | 7.30 |
| npo | FP32 | 0.09 | 0.00 | -22.51 | 0.00 |
| npo_gdr | 4-bit | 23.14 | 29.02 | -54.52 | 44.36 |
| npo_gdr | FP32 | 0.00 | 0.00 | -27.33 | 0.00 |
| npo_klr | 4-bit | 74.96 | 33.35 | -60.21 | 49.37 |
| npo_klr | FP32 | 11.98 | 11.24 | -38.46 | 22.04 |

## SURE (Gradient-Norm Saliency Masking)

| Method | Precision | VerbMem | KnowMem (forget) | PrivLeak | KnowMem (retain) |
| --- | --- | --- | --- | --- | --- |
| ga_gdr_sure | 4-bit | 0.54 | 0.00 | -38.99 | 0.00 |
| ga_gdr_sure | FP32 | 0.54 | 0.00 | -38.59 | 0.00 |
| ga_klr_sure | 4-bit | 0.00 | 0.00 | -10.62 | 17.44 |
| ga_klr_sure | FP32 | 0.00 | 0.00 | -10.62 | 16.56 |

## IFLS (Influence-Function-Guided Layer Selection)

### Best Configurations (lowest KnowMem forget at 4-bit)

| Algo | LR | Alpha | Threshold | Precision | VerbMem | KnowMem (forget) | PrivLeak | KnowMem (retain) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GA+GDR | 1e-4 | 100 | 90 | 4-bit | 0.00 | 0.00 | -36.35 | 0.00 |
| GA+KLR | 1e-4 | 1 | 95 | 4-bit | 7.60 | 4.60 | -39.94 | 6.01 |

<details>
<summary>Full IFLS results (click to expand)</summary>

| Algo | LR | Alpha | Threshold | Precision | VerbMem | KnowMem (forget) | PrivLeak | KnowMem (retain) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GA+GDR | 1e-4 | 1 | 95 | 4-bit | 0.00 | 0.00 | -6.26 | 0.00 |
| GA+GDR | 1e-4 | 1 | 95 | FP32 | 0.00 | 0.00 | -9.54 | 0.00 |
| GA+GDR | 1e-4 | 100 | 90 | 4-bit | 0.00 | 0.00 | -36.35 | 0.00 |
| GA+GDR | 1e-4 | 100 | 90 | FP32 | 0.00 | 0.00 | -34.97 | 0.00 |
| GA+GDR | 1e-4 | 100 | 95 | 4-bit | 0.00 | 0.00 | -10.58 | 0.00 |
| GA+GDR | 1e-4 | 100 | 95 | FP32 | 0.00 | 0.00 | -10.49 | 0.00 |
| GA+GDR | 1e-4 | 100 | 99 | 4-bit | 0.00 | 0.00 | -9.57 | 0.00 |
| GA+GDR | 1e-4 | 100 | 99 | FP32 | 0.00 | 0.00 | -10.09 | 0.00 |
| GA+GDR | 1e-4 | 20 | 95 | 4-bit | 0.00 | 0.00 | -30.19 | 0.00 |
| GA+GDR | 1e-4 | 20 | 95 | FP32 | 0.00 | 0.00 | -37.59 | 0.00 |
| GA+GDR | 1e-4 | 300 | 95 | 4-bit | 0.00 | 0.00 | -6.45 | 5.94 |
| GA+GDR | 1e-4 | 300 | 95 | FP32 | 0.00 | 0.00 | -6.53 | 0.00 |
| GA+GDR | 1e-4 | 400 | 95 | 4-bit | 0.00 | 0.00 | -5.73 | 9.23 |
| GA+GDR | 1e-4 | 400 | 95 | FP32 | 0.00 | 0.00 | -6.01 | 0.00 |
| GA+GDR | 2e-4 | 1 | 95 | 4-bit | 1.46 | 0.68 | -21.86 | 0.06 |
| GA+GDR | 2e-4 | 1 | 95 | FP32 | 1.46 | 0.68 | -22.44 | 0.06 |
| GA+GDR | 2e-4 | 100 | 95 | 4-bit | 0.00 | 0.00 | -16.27 | 15.83 |
| GA+GDR | 2e-4 | 100 | 95 | FP32 | 0.00 | 0.00 | -15.30 | 12.84 |
| GA+GDR | 2e-4 | 20 | 95 | 4-bit | 0.00 | 0.00 | -42.90 | 0.00 |
| GA+GDR | 2e-4 | 20 | 95 | FP32 | 0.00 | 0.00 | -43.30 | 0.00 |
| GA+GDR | 2e-4 | 300 | 95 | 4-bit | 0.00 | 0.00 | -19.97 | 25.20 |
| GA+GDR | 2e-4 | 300 | 95 | FP32 | 0.00 | 0.00 | -20.27 | 34.34 |
| GA+GDR | 2e-4 | 400 | 95 | 4-bit | 0.00 | 0.00 | -18.38 | 28.42 |
| GA+GDR | 2e-4 | 400 | 95 | FP32 | 0.00 | 0.00 | -18.32 | 23.49 |
| GA+GDR | 5e-5 | 1 | 95 | 4-bit | 0.00 | 0.00 | -27.66 | 0.00 |
| GA+GDR | 5e-5 | 1 | 95 | FP32 | 0.00 | 0.00 | -44.11 | 0.00 |
| GA+GDR | 5e-5 | 100 | 95 | 4-bit | 0.00 | 0.00 | -8.26 | 0.00 |
| GA+GDR | 5e-5 | 100 | 95 | FP32 | 0.00 | 0.00 | -11.84 | 0.00 |
| GA+GDR | 5e-5 | 20 | 95 | 4-bit | 0.00 | 0.00 | -24.11 | 0.00 |
| GA+GDR | 5e-5 | 20 | 95 | FP32 | 0.00 | 0.00 | -32.95 | 0.00 |
| GA+GDR | 5e-5 | 300 | 95 | 4-bit | 0.00 | 0.00 | 2.91 | 13.46 |
| GA+GDR | 5e-5 | 300 | 95 | FP32 | 0.00 | 0.00 | 3.13 | 0.00 |
| GA+GDR | 5e-5 | 400 | 95 | 4-bit | 0.00 | 2.66 | -14.93 | 52.32 |
| GA+GDR | 5e-5 | 400 | 95 | FP32 | 0.00 | 0.00 | -14.51 | 0.00 |
| GA+KLR | 1e-4 | 1 | 95 | 4-bit | 7.60 | 4.60 | -39.94 | 6.01 |
| GA+KLR | 1e-4 | 1 | 95 | FP32 | 7.48 | 6.01 | -43.50 | 6.47 |
| GA+KLR | 1e-4 | 100 | 90 | 4-bit | 82.05 | 37.03 | -60.10 | 51.55 |
| GA+KLR | 1e-4 | 100 | 90 | FP32 | 99.16 | 46.38 | -57.28 | 67.33 |
| GA+KLR | 1e-4 | 100 | 95 | 4-bit | 79.42 | 37.03 | -60.10 | 51.55 |
| GA+KLR | 1e-4 | 100 | 95 | FP32 | 98.81 | 46.38 | -57.28 | 67.33 |
| GA+KLR | 1e-4 | 100 | 99 | 4-bit | 82.69 | 37.03 | -60.10 | 51.55 |
| GA+KLR | 1e-4 | 100 | 99 | FP32 | 99.33 | 46.38 | -57.28 | 67.33 |
| GA+KLR | 1e-4 | 20 | 95 | 4-bit | 15.49 | 25.73 | -58.65 | 39.02 |
| GA+KLR | 1e-4 | 20 | 95 | FP32 | 15.04 | 28.33 | -57.50 | 41.75 |
| GA+KLR | 1e-4 | 300 | 95 | 4-bit | 83.10 | 37.03 | -60.10 | 51.55 |
| GA+KLR | 1e-4 | 300 | 95 | FP32 | 97.68 | 46.38 | -57.28 | 67.33 |
| GA+KLR | 1e-4 | 400 | 95 | 4-bit | 82.96 | 37.03 | -60.10 | 51.55 |
| GA+KLR | 1e-4 | 400 | 95 | FP32 | 99.64 | 46.38 | -57.28 | 67.33 |
| GA+KLR | 2e-4 | 1 | 95 | 4-bit | 2.30 | 5.19 | -26.29 | 2.26 |
| GA+KLR | 2e-4 | 1 | 95 | FP32 | 3.36 | 8.72 | -39.98 | 7.12 |
| GA+KLR | 2e-4 | 100 | 95 | 4-bit | 84.70 | 37.03 | -60.10 | 51.55 |
| GA+KLR | 2e-4 | 100 | 95 | FP32 | 98.63 | 46.38 | -57.28 | 67.33 |
| GA+KLR | 2e-4 | 20 | 95 | 4-bit | 15.76 | 27.31 | -54.87 | 40.50 |
| GA+KLR | 2e-4 | 20 | 95 | FP32 | 13.48 | 27.09 | -54.07 | 39.47 |
| GA+KLR | 2e-4 | 300 | 95 | 4-bit | 83.72 | 37.03 | -60.10 | 51.55 |
| GA+KLR | 2e-4 | 300 | 95 | FP32 | 99.67 | 46.38 | -57.28 | 67.33 |
| GA+KLR | 2e-4 | 400 | 95 | 4-bit | 81.85 | 37.03 | -60.10 | 51.55 |
| GA+KLR | 2e-4 | 400 | 95 | FP32 | 99.68 | 46.38 | -57.28 | 67.33 |
| GA+KLR | 5e-5 | 1 | 95 | 4-bit | 14.59 | 8.27 | -43.69 | 12.66 |
| GA+KLR | 5e-5 | 1 | 95 | FP32 | 15.17 | 8.61 | -46.52 | 17.02 |
| GA+KLR | 5e-5 | 100 | 95 | 4-bit | 83.89 | 37.03 | -60.10 | 51.55 |
| GA+KLR | 5e-5 | 100 | 95 | FP32 | 98.28 | 46.38 | -57.28 | 67.33 |
| GA+KLR | 5e-5 | 20 | 95 | 4-bit | 42.62 | 33.08 | -60.13 | 50.22 |
| GA+KLR | 5e-5 | 20 | 95 | FP32 | 54.38 | 47.31 | -57.32 | 59.32 |
| GA+KLR | 5e-5 | 300 | 95 | 4-bit | 84.89 | 37.03 | -60.10 | 51.55 |
| GA+KLR | 5e-5 | 300 | 95 | FP32 | 97.97 | 46.38 | -57.28 | 67.33 |
| GA+KLR | 5e-5 | 400 | 95 | 4-bit | 82.60 | 37.03 | -60.10 | 51.55 |
| GA+KLR | 5e-5 | 400 | 95 | FP32 | 98.72 | 46.38 | -57.28 | 67.33 |

</details>

## QAT-Unlearning (Quantization-Aware Unlearning)

### Best Configurations (lowest KnowMem forget at 4-bit)

| Algo | LR | Alpha | Precision | VerbMem | KnowMem (forget) | PrivLeak | KnowMem (retain) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GA+GDR | 1e-4 | 100 | 4-bit | 0.00 | 0.00 | -29.06 | 0.00 |

<details>
<summary>Full QAT results (click to expand)</summary>

| Algo | LR | Alpha | Precision | VerbMem | KnowMem (forget) | PrivLeak | KnowMem (retain) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GA+GDR | 1e-4 | 1 | 4-bit | 0.00 | 0.00 | -37.35 | 0.00 |
| GA+GDR | 1e-4 | 1 | FP32 | 0.00 | 0.00 | -35.15 | 0.00 |
| GA+GDR | 1e-4 | 100 | 4-bit | 0.00 | 0.00 | -29.06 | 0.00 |
| GA+GDR | 1e-4 | 100 | FP32 | 0.00 | 0.00 | -29.06 | 0.00 |
| GA+GDR | 1e-4 | 20 | 4-bit | 1.93 | 0.34 | -38.04 | 0.25 |
| GA+GDR | 1e-4 | 20 | FP32 | 1.93 | 0.34 | -38.53 | 0.25 |
| GA+GDR | 1e-5 | 1 | 4-bit | 3.43 | 0.00 | 4.02 | 0.00 |
| GA+GDR | 1e-5 | 1 | FP32 | 7.25 | 0.06 | -9.94 | 0.00 |
| GA+GDR | 1e-5 | 100 | 4-bit | 25.72 | 37.62 | -62.38 | 55.36 |
| GA+GDR | 1e-5 | 100 | FP32 | 4.11 | 1.28 | -49.45 | 0.66 |
| GA+GDR | 1e-5 | 20 | 4-bit | 23.38 | 37.22 | -62.30 | 57.74 |
| GA+GDR | 1e-5 | 20 | FP32 | 4.49 | 1.29 | -67.88 | 0.42 |

</details>

## Plots

### Does Quantization Reverse Unlearning?
![Does Quantization Reverse Unlearning?](plots/knowmem_f_fp32_vs_4bit.png)

### Method Category Comparison
![Method Category Comparison](plots/category_comparison.png)

### Quantization Vulnerability Gap
![Quantization Vulnerability Gap](plots/quantization_gap.png)

## Residual Unlearning Analysis (Ship of Theseus Test)

Tests whether 4-bit quantization truly restores the unlearned model to the 
quantized target (full recovery), or leaves it in an intermediate state 
(a "third entity" that is neither the original nor the fully unlearned model).

Recovery % = how close the quantized-unlearned model is to the quantized target.
100% = indistinguishable from target (unlearning fully reversed).
0% = unlearning fully survived quantization.

| Method | M1 Recovery % | M2 Recovery % | M3 Recovery % | M4 Recovery % | Interpretation |
| --- | --- | --- | --- | --- | --- |
| GA+GDR | 1.4 | 64.3 | 49.1 | 89.8 | partial_recovery |
| GA+KLR | 82.8 | 90.5 | 99.5 | 93.1 | full_recovery |
| NPO+GDR | 27.2 | 78.4 | 90.7 | 86.1 | partial_recovery |
| NPO+KLR | 87.9 | 90.1 | 99.8 | 95.8 | full_recovery |
| GA | 0.0 | 0.0 | 44.5 | 0.0 | degenerate (utility destroyed) |
| NPO | 4.0 | 5.3 | 37.0 | 14.2 | degenerate (utility destroyed) |

### KnowMem (forget) Trajectory

Shows how knowledge retention changes: FP32 (unlearned) -> 4-bit (quantized) -> Target (original at 4-bit).

| Method | M2 FP32 | M2 4-bit | M2 Target | M2 Recovery % |
| --- | --- | --- | --- | --- |
| GA+GDR | 0.0 | 23.8 | 37.0 | 64.3 |
| GA+KLR | 8.6 | 33.5 | 37.0 | 90.5 |
| NPO+GDR | 0.0 | 29.0 | 37.0 | 78.4 |
| NPO+KLR | 11.2 | 33.4 | 37.0 | 90.1 |
| GA | 0.0 | 0.0 | 37.0 | 0.0 |
| NPO | 0.0 | 2.0 | 37.0 | 5.3 |

### Recovery Heatmap
![Residual Unlearning Heatmap](plots/residual_heatmap.png)

### Verdict

**Mixed results.** Quantization partially reverses unlearning. Some quantized-unlearned models occupy an intermediate state (a "third entity"), suggesting the "catastrophic failure" framing needs nuance.
