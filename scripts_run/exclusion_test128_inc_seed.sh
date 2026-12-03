#!/bin/bash
#SBATCH -J b0-g128-inc-excl
#SBATCH -o b0-g128-inc-excl.log%j
#SBATCH -e b0-g128-inc-excl.err%j
#SBATCH -c 2
#SBATCH -N 1
#SBATCH --gres=gpu:L40:1
#SBATCH -p gpu
#SBATCH -t 16:00:00

set -eo pipefail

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

stdoutFile="b0-g128-inc-excl.log${SLURM_JOB_ID:-local_$$}"
stderrFile="b0-g128-inc-excl.err${SLURM_JOB_ID:-local_$$}"

MODEL=efficientnet_b0
MODEL_SHORT_NAME=enb0
AGE=18
GRID_SIZE=128
TRAIN_CSV=train_cn18.csv
VALIDATION_CSV=val_cn18.csv
TEST_CSV=synthetic_csv/test_all.csv
RUN_ID="g${GRID_SIZE}_${SLURM_JOB_ID:-local_$$}"
CHECKPOINT_DIR="best_models_bin/move_shuffle_inc_exclude_facecrop/${RUN_ID}"
OUTPUT_DIR="eval_outputs_binary/move_shuffle_inc_exclude_facecrop/${RUN_ID}"
resultsFile="results_${RUN_ID}.txt"
FACE_SUFFIX="_face"
FEATURES=(right_eye left_eye nose mouth forehead cheek)
COMBINATION_COUNT=$((1 << ${#FEATURES[@]}))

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
echo "Checkpoint directory = $CHECKPOINT_DIR"
echo "Evaluation directory = $OUTPUT_DIR"

for ((mask = 0; mask < COMBINATION_COUNT; mask++)); do
    selected_features=()
    for ((bit = 0; bit < ${#FEATURES[@]}; bit++)); do
        if ((mask & (1 << bit))); then
            selected_features+=("${FEATURES[bit]}")
        fi
    done

    exclude_args=()
    checkpoint_suffix=""
    if ((${#selected_features[@]} > 0)); then
        exclude_args=(--exclude-features "${selected_features[@]}")
        joined_features=$(IFS=-; echo "${selected_features[*]}")
        checkpoint_suffix="_exclude${joined_features}"
    fi

    checkpoint="$CHECKPOINT_DIR/${MODEL_SHORT_NAME}_train_cn18_g${GRID_SIZE}${FACE_SUFFIX}${checkpoint_suffix}.pt"
    echo
    echo "[$((mask + 1))/$COMBINATION_COUNT] Features excluded: ${selected_features[*]:-none}"
    echo "Training $MODEL at g$GRID_SIZE with an incrementing shuffle seed..."
    python predictor/train_binary.py \
        -g "$GRID_SIZE" \
        -t "$TRAIN_CSV" \
        -v "$VALIDATION_CSV" \
        --checkpoint_dir "$CHECKPOINT_DIR" \
        --model "$MODEL" \
        --face-crop \
        --increment-shuffle-seed \
        "${exclude_args[@]}"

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
        --face-crop \
        "${exclude_args[@]}"
done

echo "Completed all $COMBINATION_COUNT g$GRID_SIZE incrementing-seed combinations."

awk 1 "$stdoutFile" "$stderrFile" > "$resultsFile"
rm -f "$stdoutFile" "$stderrFile"
