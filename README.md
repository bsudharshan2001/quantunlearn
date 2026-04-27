# Quantization-aware Unlearning

Reproducibility study and extension of **"Catastrophic Failure of LLM Unlearning via Quantization"** (Zhang et al., ICLR 2025) [[paper]](https://openreview.net/forum?id=lHSeDYamnz).

The original paper shows that 4-bit post-training quantization can restore "forgotten" knowledge in unlearned LLMs (knowledge retention rises from ~21% to ~83%) and proposes **SURE** (Saliency-based Unlearning with a laRge lEarning rate) to mitigate the failure.

This repo:

1. Reproduces the six-method unlearning study on the MUSE BOOKS corpus (GA, GA+GDR, GA+KLR, NPO, NPO+GDR, NPO+KLR), evaluating each at FP32 and 4-bit RTN.
2. Reproduces the SURE mitigation result (`ga_gdr_sure`, `ga_klr_sure`).
3. Adds two extensions:
   - **IFLS** replaces SURE's gradient-norm saliency with influence-function-guided layer selection using the DataInf approximation (Askari et al., 2025).
   - **QAT-Unlearning** as a sanity-check baseline that interleaves quantization noise during unlearning instead of selecting layers.
4. Includes a "Ship of Theseus" residual-unlearning analysis that measures how much knowledge persists outside the layers SURE/IFLS chose to update.

The associated reproducibility report is in a separate repo.

## Original codebase

[`zzwjames/FailureLLMUnlearning`](https://github.com/zzwjames/FailureLLMUnlearning). Bibtex:

```bibtex
@inproceedings{zhang2025catastrophic,
  title     = {Catastrophic Failure of {LLM} Unlearning via Quantization},
  author    = {Zhang, Zhiwei and Wang, Fali and Li, Xiaomin and Wu, Zongyu and Tang, Xianfeng and Liu, Hui and He, Qi and Yin, Wenpeng and Wang, Suhang},
  booktitle = {ICLR},
  year      = {2025}
}
```

## Setup

Tested on Python 3.10, PyTorch 2.x, CUDA 12.x.

```bash
conda env create -f environment.yml
conda activate quantunlearn
```

The `LLama_factory/` directory is a vendored copy of [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) used for the fluency / MMLU / TruthfulQA / TriviaQA evaluators that `eval.py` imports.

## Data

Datasets are pulled from HuggingFace and saved to `data/`:

```bash
python load_data.py
```

This populates `data/books/` and `data/news/` with the forget / retain / holdout splits and the knowmem and verbmem evaluation files.

## Reproducing the full study

`run_all.sh` is the master driver. It parallelizes across 4 GPUs and takes ~34 wall-clock hours end to end.

```bash
# Full run
nohup bash run_all.sh > logs/run_all.log 2>&1 &

# Skip phases
bash run_all.sh --skip-baselines     # only run extensions
bash run_all.sh --skip-extensions    # only run baseline reproductions
bash run_all.sh --only-aggregate     # only re-aggregate existing CSVs
```

Optional ntfy push notifications:

```bash
export NTFY_TOPIC="my-topic"
```

If the conda env's python is not on `PATH`, set `PYTHON` explicitly:

```bash
PYTHON=/path/to/python bash run_all.sh
```

## Running pieces individually

All scripts live in `baselines/scripts/`:

| Script | What it does |
|---|---|
| `unlearn_books.sh` | Six-method baseline reproduction on MUSE BOOKS |
| `unlearn_news.sh` | Same six methods on MUSE NEWS |
| `compute_if_scores.sh` | Computes per-block DataInf influence scores into `results/if_scores_books.json` (run once before IFLS) |
| `unlearn_ifsure.sh` | IFLS sweep over learning rate, alpha, threshold |
| `unlearn_qat.sh` | QAT-Unlearning sweep |
| `eval_extensions.sh` | Evaluates IFLS and QAT checkpoints at FP32 and 4-bit |

Each unlearned checkpoint is evaluated with `eval.py` on four metrics: VerbMem-Forget, PrivLeak, KnowMem-Forget, KnowMem-Retain (utility), at both FP32 and 4-bit.

## Aggregating results

```bash
python aggregate_results.py --results_dir results/csv --output results/report.md
```

This produces a markdown report with tables and PNG plots in `results/plots/`, plus the residual-unlearning analysis (`residual_unlearning_analysis.py`).

## Layout

```
.
├── baselines/
│   ├── baselines/              # Algo implementations (GA, NPO, SURE, IFLS, QAT, ...)
│   ├── scripts/                # Bash drivers for each experiment
│   ├── compute_if_scores.py    # DataInf influence-function scoring
│   └── unlearn.py              # Unlearning entrypoint
├── LLama_factory/              # Vendored LLaMA-Factory (utility evaluators)
├── metrics/                    # MUSE metric implementations
├── results/
│   ├── csv/                    # Per-experiment eval CSVs (FP32 + 4-bit)
│   ├── tables/                 # Generated LaTeX tables (.tex + .pdf)
│   ├── plots/                  # PNG plots
│   ├── if_scores_books.json    # Per-block IF scores (output of compute_if_scores)
│   ├── residual_analysis.csv
│   ├── residual_heatmap.pdf
│   └── report.md
├── eval.py                     # Multi-metric evaluator (FP32 / 4-bit / 8-bit)
├── aggregate_results.py        # Builds report.md with tables + plots
├── residual_unlearning_analysis.py
├── load_data.py
└── run_all.sh                  # Top-level driver
```

`ckpt/`, `data/`, `temp/`, and `logs/` are produced by the scripts and gitignored. Reproducing them takes ~600 GB of disk for `ckpt/` alone.

## Hardware

Experiments were run on 4x NVIDIA RTX Pro 6000 Blackwell GPUs (96 GB each).

## Acknowledgements

Built on top of:

- [`zzwjames/FailureLLMUnlearning`](https://github.com/zzwjames/FailureLLMUnlearning) (the paper being reproduced)
- [`jaechan-repo/muse_bench`](https://github.com/jaechan-repo/muse_bench) (MUSE benchmark and metrics)
- [`hiyouga/LLaMA-Factory`](https://github.com/hiyouga/LLaMA-Factory) (utility evaluators, vendored under `LLama_factory/`)
- [`jinzhuoran/RWKU`](https://github.com/jinzhuoran/RWKU) (Gen / Tru / Fac / Flu eval code)

## Author

Sudharshan Balaji, University of South Florida (`sudharshanbalaji@usf.edu`)
