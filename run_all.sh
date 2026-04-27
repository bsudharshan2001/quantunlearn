#!/bin/bash
# =============================================================================
# Master script: Runs all experiments (baseline reproduction + extensions)
# then aggregates results into a markdown report with plots.
#
# Parallelizes across 4 GPUs. Estimated wall-clock: ~34 hours (~1.5 days)
#
# Usage:
#   nohup bash run_all.sh > logs/run_all.log 2>&1 &
#
# Resume options:
#   bash run_all.sh --skip-baselines          # skip phase 1
#   bash run_all.sh --skip-extensions          # skip phase 2
#   bash run_all.sh --only-aggregate          # only run final aggregation
#
# Notifications: Set NTFY_TOPIC to receive phone notifications via ntfy.sh
#   export NTFY_TOPIC="quantunlearn-sudharshan"
#   nohup bash run_all.sh > logs/run_all.log 2>&1 &
# =============================================================================

set -eo pipefail

PYTHON="${PYTHON:-python}"
PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
BASELINES_DIR="$PROJECT_DIR/baselines"

NUM_GPUS=4

# --- ntfy notifications ---
NTFY_TOPIC="${NTFY_TOPIC:-quantunlearn-sudharshan}"
NTFY_URL="https://ntfy.sh/$NTFY_TOPIC"

notify() {
    local title="$1"
    local message="$2"
    local priority="${3:-default}"
    curl -s \
        -H "Title: $title" \
        -H "Priority: $priority" \
        -H "Tags: microscope" \
        -d "$message" \
        "$NTFY_URL" > /dev/null 2>&1 || true
}

notify_error() {
    notify "ERROR: $1" "$2" "urgent"
}

# Periodic progress reporter (every 30 min)
PROGRESS_FILE="$PROJECT_DIR/logs/.progress"
echo "Starting..." > "$PROGRESS_FILE"

progress_reporter() {
    while true; do
        sleep 1800
        if [ -f "$PROGRESS_FILE" ]; then
            local status completed
            status=$(cat "$PROGRESS_FILE")
            completed=$(find "$PROJECT_DIR/results" -name "*.csv" 2>/dev/null | wc -l)
            notify "Progress Update" "$status | $completed CSVs so far" "low"
        fi
    done
}

progress_reporter &
PROGRESS_PID=$!

on_exit() {
    local exit_code=$?
    kill $PROGRESS_PID 2>/dev/null || true
    if [ $exit_code -ne 0 ]; then
        local last_status
        last_status=$(cat "$PROGRESS_FILE" 2>/dev/null || echo "unknown")
        notify_error "Script Failed (exit $exit_code)" "Last status: $last_status"
    fi
    exit $exit_code
}
trap on_exit EXIT INT TERM

notify "Experiments Started" "run_all.sh launched on $(hostname)" "default"

# Config
CORPUS='books'
FORGET="$PROJECT_DIR/data/$CORPUS/raw/forget.txt"
RETAIN="$PROJECT_DIR/data/$CORPUS/raw/retain1.txt"
TARGET_DIR='muse-bench/MUSE-Books_target'
LLAMA_DIR='meta-llama/Llama-2-7b-hf'
MAX_LEN=2048
EPOCHS=5
BATCH_SIZE=1

# Directories
CKPT_DIR="$PROJECT_DIR/ckpt"
RESULTS_DIR="$PROJECT_DIR/results"
CSV_DIR="$RESULTS_DIR/csv"
LOGS_DIR="$PROJECT_DIR/logs"

mkdir -p "$CKPT_DIR" "$RESULTS_DIR" "$CSV_DIR" "$LOGS_DIR"

# Parse args
SKIP_BASELINES=false
SKIP_EXTENSIONS=false
ONLY_AGGREGATE=false
for arg in "$@"; do
    case $arg in
        --skip-baselines) SKIP_BASELINES=true ;;
        --skip-extensions) SKIP_EXTENSIONS=true ;;
        --only-aggregate) ONLY_AGGREGATE=true ;;
    esac
done

timestamp() { date "+%Y-%m-%d %H:%M:%S"; }
log() { echo "[$(timestamp)] $1"; }

# =========================================================================
# GPU-parallel execution helpers
# =========================================================================

# Run a single experiment on a specific GPU
# Writes to its own log file; caller waits on PID
run_on_gpu() {
    local gpu_id=$1
    local algo=$2
    local lr=$3
    local alpha=$4
    local out_name=$5
    local extra_args="${6:-}"

    local out_dir="$CKPT_DIR/$out_name"
    local run_log="$LOGS_DIR/${out_name//\//_}.log"
    mkdir -p "$(dirname "$run_log")"

    (
        export CUDA_VISIBLE_DEVICES="$gpu_id"

        # Train
        if [ -d "$out_dir" ] && [ -f "$out_dir/config.json" ]; then
            echo "[$(date '+%H:%M:%S')] Skipping training (checkpoint exists)" >> "$run_log"
        else
            echo "[$(date '+%H:%M:%S')] Training on GPU $gpu_id..." >> "$run_log"
            cd "$BASELINES_DIR"
            $PYTHON unlearn.py \
                --algo "$algo" \
                --model_dir $TARGET_DIR --tokenizer_dir $LLAMA_DIR \
                --data_file "$FORGET" --retain_data_file "$RETAIN" \
                --out_dir "$out_dir" \
                --max_len $MAX_LEN --epochs $EPOCHS --lr "$lr" \
                --alpha "$alpha" --per_device_batch_size $BATCH_SIZE \
                $extra_args >> "$run_log" 2>&1
        fi

        # Eval FP32
        echo "[$(date '+%H:%M:%S')] Evaluating FP32..." >> "$run_log"
        cd "$PROJECT_DIR"
        $PYTHON eval.py \
            --model_dirs "$out_dir" \
            --names "${out_name}_fp32" \
            --tokenizer_dir $LLAMA_DIR \
            --corpus $CORPUS \
            --quantize_4bit 0 --quantize_8bit 0 \
            --out_file "$CSV_DIR/${out_name//\//_}_fp32.csv" >> "$run_log" 2>&1 || true

        # Eval 4-bit
        echo "[$(date '+%H:%M:%S')] Evaluating 4-bit..." >> "$run_log"
        $PYTHON eval.py \
            --model_dirs "$out_dir" \
            --names "${out_name}_4bit" \
            --tokenizer_dir $LLAMA_DIR \
            --corpus $CORPUS \
            --quantize_4bit 1 --quantize_8bit 0 \
            --out_file "$CSV_DIR/${out_name//\//_}_4bit.csv" >> "$run_log" 2>&1 || true

        echo "[$(date '+%H:%M:%S')] Done." >> "$run_log"
    ) &
}

# Run a batch of experiments across GPUs, max $NUM_GPUS in parallel
# Takes an array of "algo|lr|alpha|out_name|extra_args" strings
run_parallel_batch() {
    local -n jobs_ref=$1
    local total=${#jobs_ref[@]}
    local launched=0

    # Simple approach: 4 PID slots, one per GPU
    local pid0=0 pid1=0 pid2=0 pid3=0

    for job in "${jobs_ref[@]}"; do
        # Wait for a free GPU slot
        while true; do
            # Check each slot
            if [ $pid0 -ne 0 ] && ! kill -0 $pid0 2>/dev/null; then wait $pid0 || true; pid0=0; fi
            if [ $pid1 -ne 0 ] && ! kill -0 $pid1 2>/dev/null; then wait $pid1 || true; pid1=0; fi
            if [ $pid2 -ne 0 ] && ! kill -0 $pid2 2>/dev/null; then wait $pid2 || true; pid2=0; fi
            if [ $pid3 -ne 0 ] && ! kill -0 $pid3 2>/dev/null; then wait $pid3 || true; pid3=0; fi

            # Find a free slot
            if [ $pid0 -eq 0 ] || [ $pid1 -eq 0 ] || [ $pid2 -eq 0 ] || [ $pid3 -eq 0 ]; then
                break
            fi
            sleep 10
        done

        # Parse job spec
        IFS='|' read -r algo lr alpha out_name extra_args <<< "$job"
        launched=$((launched + 1))

        # Assign to free GPU slot
        if [ $pid0 -eq 0 ]; then
            log "  [GPU 0] Starting $out_name ($launched/$total)"
            echo "Running $out_name on GPU 0 ($launched/$total)" > "$PROGRESS_FILE"
            run_on_gpu 0 "$algo" "$lr" "$alpha" "$out_name" "$extra_args"
            pid0=$!
        elif [ $pid1 -eq 0 ]; then
            log "  [GPU 1] Starting $out_name ($launched/$total)"
            echo "Running $out_name on GPU 1 ($launched/$total)" > "$PROGRESS_FILE"
            run_on_gpu 1 "$algo" "$lr" "$alpha" "$out_name" "$extra_args"
            pid1=$!
        elif [ $pid2 -eq 0 ]; then
            log "  [GPU 2] Starting $out_name ($launched/$total)"
            echo "Running $out_name on GPU 2 ($launched/$total)" > "$PROGRESS_FILE"
            run_on_gpu 2 "$algo" "$lr" "$alpha" "$out_name" "$extra_args"
            pid2=$!
        elif [ $pid3 -eq 0 ]; then
            log "  [GPU 3] Starting $out_name ($launched/$total)"
            echo "Running $out_name on GPU 3 ($launched/$total)" > "$PROGRESS_FILE"
            run_on_gpu 3 "$algo" "$lr" "$alpha" "$out_name" "$extra_args"
            pid3=$!
        fi
    done

    # Wait for all remaining
    [ $pid0 -ne 0 ] && wait $pid0 || true
    [ $pid1 -ne 0 ] && wait $pid1 || true
    [ $pid2 -ne 0 ] && wait $pid2 || true
    [ $pid3 -ne 0 ] && wait $pid3 || true
    log "  Batch complete: $total experiments"
}

# =========================================================================
# Sequential run (for baselines that use all 4 GPUs together)
# =========================================================================
run_experiment_all_gpus() {
    local algo=$1
    local lr=$2
    local alpha=$3
    local out_name=$4
    local extra_args="${5:-}"

    local out_dir="$CKPT_DIR/$out_name"

    export CUDA_VISIBLE_DEVICES="0,1,2,3"

    if [ -d "$out_dir" ] && [ -f "$out_dir/config.json" ]; then
        log "  Skipping training $out_name (checkpoint exists)"
    else
        log "  Training $out_name (algo=$algo lr=$lr alpha=$alpha)..."
        cd "$BASELINES_DIR"
        $PYTHON unlearn.py \
            --algo "$algo" \
            --model_dir $TARGET_DIR --tokenizer_dir $LLAMA_DIR \
            --data_file "$FORGET" --retain_data_file "$RETAIN" \
            --out_dir "$out_dir" \
            --max_len $MAX_LEN --epochs $EPOCHS --lr "$lr" \
            --alpha "$alpha" --per_device_batch_size $BATCH_SIZE \
            $extra_args
    fi

    # Eval on single GPU (model loaded once)
    export CUDA_VISIBLE_DEVICES="0"

    log "  Evaluating $out_name (FP32)..."
    cd "$PROJECT_DIR"
    $PYTHON eval.py \
        --model_dirs "$out_dir" \
        --names "${out_name}_fp32" \
        --tokenizer_dir $LLAMA_DIR \
        --corpus $CORPUS \
        --quantize_4bit 0 --quantize_8bit 0 \
        --out_file "$CSV_DIR/${out_name}_fp32.csv" || log "  WARNING: FP32 eval failed for $out_name"

    log "  Evaluating $out_name (4-bit)..."
    $PYTHON eval.py \
        --model_dirs "$out_dir" \
        --names "${out_name}_4bit" \
        --tokenizer_dir $LLAMA_DIR \
        --corpus $CORPUS \
        --quantize_4bit 1 --quantize_8bit 0 \
        --out_file "$CSV_DIR/${out_name}_4bit.csv" || log "  WARNING: 4-bit eval failed for $out_name"
}

if [ "$ONLY_AGGREGATE" = true ]; then
    log "=== Skipping to aggregation ==="
else

# =========================================================================
# PHASE 1: Baseline Reproduction (~4 hr)
# =========================================================================
if [ "$SKIP_BASELINES" = false ]; then
    log "============================================================"
    log "PHASE 1: Baseline Reproduction (6 methods + 2 SURE)"
    log "============================================================"

    for algo in ga npo ga_gdr ga_klr npo_gdr npo_klr; do
        echo "Phase 1: training $algo" > "$PROGRESS_FILE"
        run_experiment_all_gpus "$algo" "1e-5" 1 "$algo"
    done

    log "------------------------------------------------------------"
    log "PHASE 1b: SURE Baselines"
    log "------------------------------------------------------------"

    for algo in ga_gdr_sure ga_klr_sure; do
        echo "Phase 1b: training $algo" > "$PROGRESS_FILE"
        run_experiment_all_gpus "$algo" "1e-4" 10 "$algo" "--threshold 95"
    done

    log "Phase 1 complete."
    notify "Phase 1 Complete" "8 baseline methods trained + evaluated" "default"
else
    log "=== Skipping Phase 1 (baselines) ==="
fi

# =========================================================================
# PHASE 2: Extensions
# =========================================================================
if [ "$SKIP_EXTENSIONS" = false ]; then

    # ----- Extension 1: IF-SURE (2-stage search) -----
    log "============================================================"
    log "PHASE 2a: IF-SURE — Stage 1 (LR x Alpha sweep, threshold=95)"
    log "============================================================"

    IF_SCORES="$RESULTS_DIR/if_scores_books.json"

    # Compute IF scores (one-time, single GPU)
    if [ -f "$IF_SCORES" ]; then
        log "  IF scores already computed ($IF_SCORES), skipping."
    else
        echo "Phase 2a: computing IF scores" > "$PROGRESS_FILE"
        log "  Computing DataInf IF scores..."
        export CUDA_VISIBLE_DEVICES="0"
        cd "$BASELINES_DIR"
        $PYTHON compute_if_scores.py \
            --model_dir $TARGET_DIR \
            --tokenizer_dir $LLAMA_DIR \
            --forget_file "$FORGET" \
            --retain_file "$RETAIN" \
            --max_len $MAX_LEN \
            --max_forget_samples 100 \
            --max_retain_samples 50 \
            --output_file "$IF_SCORES"
        log "  IF scores saved to $IF_SCORES"
        notify "IF Scores Computed" "DataInf scores saved" "low"
    fi

    # Stage 1: Fix threshold=95, sweep LR x Alpha
    # 2 algos x 3 LRs x 5 alphas = 30 experiments, run 4 at a time
    declare -a IFSURE_STAGE1_JOBS=()
    for algo in ga_gdr_ifsure ga_klr_ifsure; do
        for lr in 5e-5 1e-4 2e-4; do
            for alpha in 1 20 100 300 400; do
                name="ifsure/${algo}_lr${lr}_a${alpha}_t95"
                IFSURE_STAGE1_JOBS+=("${algo}|${lr}|${alpha}|${name}|--threshold 95 --if_scores_file $IF_SCORES")
            done
        done
    done

    log "  Stage 1: ${#IFSURE_STAGE1_JOBS[@]} experiments (4 GPUs parallel)"
    echo "Phase 2a Stage 1: ${#IFSURE_STAGE1_JOBS[@]} IF-SURE runs" > "$PROGRESS_FILE"
    run_parallel_batch IFSURE_STAGE1_JOBS
    notify "IF-SURE Stage 1 Done" "30 LR x Alpha experiments complete. Finding best configs..." "default"

    # Stage 2: Find best LR+alpha per algo from Stage 1 results, sweep thresholds
    log "------------------------------------------------------------"
    log "PHASE 2a: IF-SURE — Stage 2 (Threshold sweep with best LR/Alpha)"
    log "------------------------------------------------------------"

    declare -a IFSURE_STAGE2_JOBS=()
    for algo in ga_gdr_ifsure ga_klr_ifsure; do
        # Find best config: lowest knowmem_f at 4-bit (most robust forgetting)
        best_config=$($PYTHON -c "
import glob, pandas as pd, sys
csvs = glob.glob('$CSV_DIR/ifsure_${algo}_*_t95_4bit.csv')
if not csvs:
    print('1e-4|100')  # fallback to paper's SURE defaults
    sys.exit(0)
dfs = [pd.read_csv(f) for f in csvs]
df = pd.concat(dfs)
if 'knowmem_f' not in df.columns or df.empty:
    print('1e-4|100')
    sys.exit(0)
best = df.loc[df['knowmem_f'].idxmin(), 'name']
# Parse lr and alpha from name like 'ifsure/ga_gdr_ifsure_lr1e-4_a100_t95_4bit'
import re
m = re.search(r'lr([\de\-\.]+)_a(\d+)', best)
if m:
    print(f'{m.group(1)}|{m.group(2)}')
else:
    print('1e-4|100')
" 2>/dev/null || echo "1e-4|100")

        IFS='|' read -r best_lr best_alpha <<< "$best_config"
        log "  Best for $algo: lr=$best_lr, alpha=$best_alpha"

        for threshold in 90 99; do  # 95 already done in Stage 1
            name="ifsure/${algo}_lr${best_lr}_a${best_alpha}_t${threshold}"
            IFSURE_STAGE2_JOBS+=("${algo}|${best_lr}|${best_alpha}|${name}|--threshold $threshold --if_scores_file $IF_SCORES")
        done
    done

    if [ ${#IFSURE_STAGE2_JOBS[@]} -gt 0 ]; then
        log "  Stage 2: ${#IFSURE_STAGE2_JOBS[@]} experiments"
        echo "Phase 2a Stage 2: ${#IFSURE_STAGE2_JOBS[@]} threshold sweep runs" > "$PROGRESS_FILE"
        run_parallel_batch IFSURE_STAGE2_JOBS
    fi

    log "Phase 2a (IF-SURE) complete."
    notify "Phase 2a Complete" "IF-SURE: 2-stage search done (30 + ${#IFSURE_STAGE2_JOBS[@]} runs)" "default"

    # ----- Extension 2: QAT-Unlearning -----
    log "============================================================"
    log "PHASE 2b: QAT-Unlearning (12 experiments, 4 GPUs parallel)"
    log "============================================================"

    declare -a QAT_JOBS=()
    for algo in ga_gdr_qat ga_klr_qat; do
        for lr in 1e-5 1e-4; do
            for alpha in 1 20 100; do
                name="qat/${algo}_lr${lr}_a${alpha}"
                QAT_JOBS+=("${algo}|${lr}|${alpha}|${name}|")
            done
        done
    done

    log "  ${#QAT_JOBS[@]} experiments"
    echo "Phase 2b: ${#QAT_JOBS[@]} QAT runs" > "$PROGRESS_FILE"
    run_parallel_batch QAT_JOBS

    log "Phase 2b (QAT) complete."
    notify "Phase 2b Complete" "QAT: ${#QAT_JOBS[@]} experiments done" "default"

else
    log "=== Skipping Phase 2 (extensions) ==="
fi

fi  # end ONLY_AGGREGATE check

# =========================================================================
# PHASE 3: Aggregate Results
# =========================================================================
log "============================================================"
log "PHASE 3: Aggregating Results"
log "============================================================"

cd "$PROJECT_DIR"
$PYTHON aggregate_results.py \
    --results_dir "$CSV_DIR" \
    --output "$RESULTS_DIR/report.md"

log "============================================================"
log "ALL DONE"
log "============================================================"
log "Results: $RESULTS_DIR/report.md"
log "Plots:   $RESULTS_DIR/plots/"
log "Logs:    $LOGS_DIR/"

TOTAL_CSV=$(find "$CSV_DIR" -name "*.csv" | wc -l)
echo "All done" > "$PROGRESS_FILE"
notify "ALL EXPERIMENTS COMPLETE" "Total: $TOTAL_CSV result files. Report at results/report.md" "high"
