#!/bin/bash
#SBATCH -J b0-g128-excl-2pass
#SBATCH -o b0-g128-excl-2pass.log%j
#SBATCH -e b0-g128-excl-2pass.err%j
#SBATCH -c 2
#SBATCH -N 1
#SBATCH --gres=gpu:L40:1
#SBATCH -p gpu
#SBATCH -t 03:30:00

set -eo pipefail

ROOT_DIR="."


echo "Date        = $(date)"
echo "Hostname    = $(hostname -s)"
echo "Working Dir = $(pwd)"
echo "Job ID      = ${SLURM_JOB_ID:-local}"

source ~/.bashrc
mamba activate cap
export PYTHONPATH=$PWD:$PYTHONPATH

python -V
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
nvidia-smi

stdoutFile="b0-g128-excl-2pass.log$SLURM_JOB_ID"
stderrFile="b0-g128-excl-2pass.err$SLURM_JOB_ID"
resultsFile="results_$SLURM_JOB_ID.txt"

MODEL=efficientnet_b0
MODEL_SHORT_NAME=enb0
AGE=18
GRID_SIZE=128
SECOND_PASS_GRIDS=(64 32 16 8 4)
TRAIN_CSV=train_cn18.csv
VALIDATION_CSV=val_cn18.csv
TEST_CSV=synthetic_csv/test_all.csv
CHECKPOINT_DIR=best_models_bin/static_shuffle_exclude_two_pass
OUTPUT_DIR=eval_outputs_binary/static_shuffle_exclude_two_pass

for required_file in \
    predictor/train_binary.py \
    predictor/test_binary.py \
    "synthetic_csv/$TRAIN_CSV" \
    "synthetic_csv/$VALIDATION_CSV" \
    "$TEST_CSV"
do
    if [[ ! -f "$required_file" ]]; then
        echo "ERROR: Required file not found: $required_file" >&2
        exit 1
    fi
done

mkdir -p "$CHECKPOINT_DIR" "$OUTPUT_DIR"

# Protect all feature-overlapping tiles in pass one; shuffle them in pass two.
FEATURES=(right_eye nose mouth forehead cheek left_eye)
FEATURE_SUFFIX="_excluderight_eye-nose-mouth-forehead-cheek-left_eye"
EXCLUDE_ARGS=(--exclude-features "${FEATURES[@]}")
RUN_COUNT=${#SECOND_PASS_GRIDS[@]}
run_index=0

for SECOND_PASS_GRID in "${SECOND_PASS_GRIDS[@]}"; do
    run_index=$((run_index + 1))
    second_pass_suffix="_p2g${SECOND_PASS_GRID}"
    second_pass_args=(--second-pass-grid "$SECOND_PASS_GRID")
    checkpoint="$CHECKPOINT_DIR/${MODEL_SHORT_NAME}_train_cn18_g${GRID_SIZE}${second_pass_suffix}${FEATURE_SUFFIX}.pt"
    echo
    echo "[$run_index/$RUN_COUNT] Features: ${FEATURES[*]}"
    echo "Training $MODEL at first-pass g$GRID_SIZE, second-pass g$SECOND_PASS_GRID..."
    python predictor/train_binary.py \
        -g "$GRID_SIZE" \
        -t "$TRAIN_CSV" \
        -v "$VALIDATION_CSV" \
        --checkpoint_dir "$CHECKPOINT_DIR" \
        --model "$MODEL" \
        --no-increment-shuffle-seed \
        "${second_pass_args[@]}" \
        "${EXCLUDE_ARGS[@]}"

    if [[ ! -f "$checkpoint" ]]; then
        echo "ERROR: Expected checkpoint not found: $checkpoint" >&2
        exit 1
    fi

    echo "Testing checkpoint: $checkpoint"
    python predictor/test_binary.py \
        -g "$GRID_SIZE" \
        --age "$AGE" \
        --model "$MODEL" \
        --checkpoint "$checkpoint" \
        --test_csv "$TEST_CSV" \
        --output_dir "$OUTPUT_DIR" \
        "${second_pass_args[@]}" \
        "${EXCLUDE_ARGS[@]}"
done

echo
echo "Completed all $RUN_COUNT g$GRID_SIZE train-and-test combinations."

awk 1 "$stdoutFile" "$stderrFile" > "$resultsFile"
rm -f "$stdoutFile" "$stderrFile"
