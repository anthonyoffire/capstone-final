#!/bin/bash
#SBATCH -J b0-excl-facecrop
#SBATCH -o b0-excl-facecrop-rerun-%A_%a.log
#SBATCH -e b0-excl-facecrop-rerun-%A_%a.err
#SBATCH -c 2
#SBATCH -N 1
#SBATCH --gres=gpu:L40:1
#SBATCH -p gpu
#SBATCH -t 04:00:00
#SBATCH --array=0-1%1

set -eo pipefail

echo "Date        = $(date)"
echo "Hostname    = $(hostname -s)"
echo "Working Dir = $(pwd)"
echo "Job ID      = ${SLURM_JOB_ID:-local}"
echo "Array Task  = ${SLURM_ARRAY_TASK_ID:-unset}"

source ~/.bashrc
mamba activate cap
export PYTHONPATH=$PWD:$PYTHONPATH

python -V
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
nvidia-smi

MODEL=efficientnet_b0
MODEL_SHORT_NAME=enb0
AGE=18
TRAIN_CSV=train_cn18.csv
VALIDATION_CSV=val_cn18.csv
TEST_CSV=synthetic_csv/test_all.csv
FACE_SUFFIX="_face10pct"
CHECKPOINT_DIR=best_models_bin/static_shuffle_exclude_facecrop
OUTPUT_DIR=eval_outputs_binary/static_shuffle_exclude_facecrop
ALL_FEATURES=(right_eye nose mouth forehead cheek left_eye)

# Both single-pass and two-pass runs use all six facial features.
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

RUNS=()
for grid in 16 32 64 128; do
    feature_list=$(IFS=,; echo "${ALL_FEATURES[*]}")
    RUNS+=("single|$grid|1|$feature_list")
done

for grid in 16 32 64 128; do
    case "$grid" in
        16) second_pass_grids=(8 4) ;;
        32) second_pass_grids=(16 8 4) ;;
        64) second_pass_grids=(32 16 8 4) ;;
        128) second_pass_grids=(64 32 16 8 4) ;;
    esac
    feature_list=$(IFS=,; echo "${ALL_FEATURES[*]}")
    for second_pass_grid in "${second_pass_grids[@]}"; do
        RUNS+=("two-pass|$grid|$second_pass_grid|$feature_list")
    done
done

EXPECTED_RUN_COUNT=18
RUN_COUNT=${#RUNS[@]}
if ((RUN_COUNT != EXPECTED_RUN_COUNT)); then
    echo "ERROR: Expected $EXPECTED_RUN_COUNT runs but configured $RUN_COUNT." >&2
    exit 1
fi

CHUNK_SIZE=9
CHUNK_COUNT=$(((RUN_COUNT + CHUNK_SIZE - 1) / CHUNK_SIZE))
if ((CHUNK_COUNT != 2)); then
    echo "ERROR: Expected 2 array tasks but configured $CHUNK_COUNT." >&2
    exit 1
fi

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]] \
    || ((SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= CHUNK_COUNT)); then
    echo "ERROR: Submit this script as a Slurm array job (tasks 0-$((CHUNK_COUNT - 1)))." >&2
    exit 1
fi

FIRST_RUN=$((SLURM_ARRAY_TASK_ID * CHUNK_SIZE))
LAST_RUN=$((FIRST_RUN + CHUNK_SIZE))
if ((LAST_RUN > RUN_COUNT)); then
    LAST_RUN=$RUN_COUNT
fi

echo "Models in this job = $((LAST_RUN - FIRST_RUN))"
for ((run_index = FIRST_RUN; run_index < LAST_RUN; run_index++)); do
    IFS='|' read -r run_type GRID_SIZE SECOND_PASS_GRID feature_list \
        <<< "${RUNS[$run_index]}"
    FEATURES=()
    if [[ -n "$feature_list" ]]; then
        IFS=',' read -r -a FEATURES <<< "$feature_list"
    fi

    exclude_args=()
    exclude_suffix=""
    if ((${#FEATURES[@]} > 0)); then
        exclude_args=(--exclude-features "${FEATURES[@]}")
        joined_features=$(IFS=-; echo "${FEATURES[*]}")
        exclude_suffix="_exclude${joined_features}"
    fi

    second_pass_args=()
    second_pass_suffix=""
    if ((SECOND_PASS_GRID > 1)); then
        second_pass_args=(--second-pass-grid "$SECOND_PASS_GRID")
        second_pass_suffix="_p2g${SECOND_PASS_GRID}"
    fi

    checkpoint="$CHECKPOINT_DIR/${MODEL_SHORT_NAME}_train_cn18_g${GRID_SIZE}${second_pass_suffix}${FACE_SUFFIX}${exclude_suffix}.pt"
    echo
    echo "[$((run_index + 1))/$RUN_COUNT] Run: $run_type"
    echo "Grid         = $GRID_SIZE"
    echo "Second pass  = $SECOND_PASS_GRID"
    echo "Features     = ${FEATURES[*]:-none}"
    echo "Checkpoint   = $checkpoint"

    python predictor/train_binary.py \
        -g "$GRID_SIZE" \
        -t "$TRAIN_CSV" \
        -v "$VALIDATION_CSV" \
        --checkpoint_dir "$CHECKPOINT_DIR" \
        --model "$MODEL" \
        --no-increment-shuffle-seed \
        --face-crop \
        "${second_pass_args[@]}" \
        "${exclude_args[@]}"

    if [[ ! -f "$checkpoint" ]]; then
        echo "ERROR: Expected checkpoint not found: $checkpoint" >&2
        exit 1
    fi

    python predictor/test_binary.py \
        -g "$GRID_SIZE" \
        --age "$AGE" \
        --model "$MODEL" \
        --checkpoint "$checkpoint" \
        --test_csv "$TEST_CSV" \
        --output_dir "$OUTPUT_DIR" \
        --face-crop \
        "${second_pass_args[@]}" \
        "${exclude_args[@]}"
done

echo
echo "Completed runs $((FIRST_RUN + 1))-$LAST_RUN of $RUN_COUNT."
