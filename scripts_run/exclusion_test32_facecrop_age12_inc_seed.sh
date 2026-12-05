#!/bin/bash
#SBATCH -J b0-g32-age12-inc-excl-facecrop
#SBATCH -o b0-g32-age12-inc-excl-facecrop.log%j
#SBATCH -e b0-g32-age12-inc-excl-facecrop.err%j
#SBATCH -c 2
#SBATCH -N 1
#SBATCH --gres=gpu:L40:1
#SBATCH -p gpu
#SBATCH -t 10:00:00

set -eo pipefail

ROOT_DIR="."

echo "Date        = $(date)"
echo "Hostname    = $(hostname -s)"
echo "Working Dir = $(pwd)"
echo "Job ID      = ${SLURM_JOB_ID:-local}"

source ~/.bashrc
mamba activate cap
export MPLBACKEND=Agg
export PYTHONPATH=$PWD:$PYTHONPATH

python -V
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
nvidia-smi

stdoutFile="b0-g32-age12-inc-excl-facecrop.log${SLURM_JOB_ID:-local_$$}"
stderrFile="b0-g32-age12-inc-excl-facecrop.err${SLURM_JOB_ID:-local_$$}"

MODEL=efficientnet_b0
MODEL_SHORT_NAME=enb0
AGE=12
GRID_SIZE=32
SECOND_PASS_GRID=${SECOND_PASS_GRID:-1}
TRAIN_CSV=train_cn12.csv
VALIDATION_CSV=val_cn12.csv
TEST_CSV=synthetic_csv/test_all.csv
FACE_SUFFIX="_face"
RUN_ID="g${GRID_SIZE}_${SLURM_JOB_ID:-local_$$}"
CHECKPOINT_DIR="best_models_bin/move_shuffle_inc_exclude_facecrop_age12/${RUN_ID}"
OUTPUT_DIR="eval_outputs_binary/move_shuffle_inc_exclude_facecrop_age12/${RUN_ID}"
resultsFile="results_facecrop_age12_inc_${RUN_ID}.txt"
SECOND_PASS_SUFFIX=""
if ((SECOND_PASS_GRID > 1)); then
    SECOND_PASS_SUFFIX="_p2g${SECOND_PASS_GRID}"
    CHECKPOINT_DIR+="$SECOND_PASS_SUFFIX"
    OUTPUT_DIR+="$SECOND_PASS_SUFFIX"
fi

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

# Codes: re=right_eye, n=nose, m=mouth, f=forehead, c=cheek.
# left_eye is intentionally omitted.
FEATURES=(re n m f c)
FEATURE_NAMES=(right_eye nose mouth forehead cheek)
COMBINATION_COUNT=$((1 << ${#FEATURES[@]}))

for ((mask = 0; mask < COMBINATION_COUNT; mask++)); do
    selected_codes=()
    selected_features=()
    for ((bit = 0; bit < ${#FEATURES[@]}; bit++)); do
        if ((mask & (1 << bit))); then
            selected_codes+=("${FEATURES[bit]}")
            selected_features+=("${FEATURE_NAMES[bit]}")
        fi
    done

    exclude_args=()
    second_pass_args=()
    second_pass_suffix=""
    checkpoint_suffix=""
    if ((${#selected_features[@]} > 0)); then
        exclude_args=(--exclude-features "${selected_codes[@]}")
        joined_features=$(IFS=-; echo "${selected_features[*]}")
        checkpoint_suffix="_exclude${joined_features}"
        if ((SECOND_PASS_GRID > 1)); then
            second_pass_args=(--second-pass-grid "$SECOND_PASS_GRID")
            second_pass_suffix="$SECOND_PASS_SUFFIX"
        fi
    fi

    checkpoint="$CHECKPOINT_DIR/${MODEL_SHORT_NAME}_train_cn12_g${GRID_SIZE}${second_pass_suffix}${FACE_SUFFIX}${checkpoint_suffix}.pt"
    echo
    echo "[$((mask + 1))/$COMBINATION_COUNT] Features excluded: ${selected_codes[*]:-none}"
    echo "Training $MODEL at g$GRID_SIZE with an incrementing shuffle seed..."
    python predictor/train_binary.py \
        -g "$GRID_SIZE" \
        -t "$TRAIN_CSV" \
        -v "$VALIDATION_CSV" \
        --checkpoint_dir "$CHECKPOINT_DIR" \
        --model "$MODEL" \
        --increment-shuffle-seed \
        --face-crop \
        --disable-tqdm \
        "${second_pass_args[@]}" \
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
        --disable-tqdm \
        "${second_pass_args[@]}" \
        "${exclude_args[@]}"
done

echo "Completed all $COMBINATION_COUNT g$GRID_SIZE incrementing-seed combinations."

awk 1 "$stdoutFile" "$stderrFile" > "$resultsFile"
rm -f "$stdoutFile" "$stderrFile"
