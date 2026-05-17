#!/usr/bin/env bash
# End-to-end pipeline. Run from the repository root.
#   bash run.sh
set -euo pipefail
cd "$(dirname "$0")"

LAB1_ENV_PREFIX="${LAB1_CONDA_PREFIX:-}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-llm-lab1}"
if [[ -n "$LAB1_ENV_PREFIX" && -x "${LAB1_ENV_PREFIX}/bin/python" ]]; then
    export PATH="${LAB1_ENV_PREFIX}/bin:$PATH"
elif command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV_NAME"
fi
echo "[run] python=$(command -v python)"

export TOKENIZERS_PARALLELISM=false
export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

DATA_DIR=${DATA_DIR:-data}
RUN_DIR=${RUN_DIR:-runs/qwen25_7b_qlora}
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
LOG_DIR=${LOG_DIR:-logs}
mkdir -p "$LOG_DIR"
TS=$(date +%Y%m%d_%H%M%S)

TRAIN_EXTRA_ARGS=()
if [[ "${SWAP_AUGMENT:-0}" == "1" ]]; then
    TRAIN_EXTRA_ARGS+=(--swap_augment)
fi
if [[ "${CALIBRATE:-0}" == "1" ]]; then
    TRAIN_EXTRA_ARGS+=(--calibrate)
fi
if [[ -n "${MAX_TRAIN_SAMPLES:-}" ]]; then
    TRAIN_EXTRA_ARGS+=(--max_train_samples "$MAX_TRAIN_SAMPLES")
fi

# 1. Download data (skip if already present)
if [[ ! -f "$DATA_DIR/train.csv" ]]; then
    python download_data.py --out_dir "$DATA_DIR"
fi

# 2. Train
python -u -m src.train \
    --train_csv "$DATA_DIR/train.csv" \
    --output_dir "$RUN_DIR" \
    --model_name "$MODEL" \
    --epochs 1 \
    --bs 1 --grad_accum 16 \
    --lr "${LR:-5e-5}" \
    --warmup_ratio "${WARMUP_RATIO:-0.05}" \
    --weight_decay "${WEIGHT_DECAY:-0.01}" \
    --label_smoothing "${LABEL_SMOOTHING:-0.02}" \
    --max_length "${MAX_LENGTH:-2048}" \
    --prompt_max_tokens "${PROMPT_MAX_TOKENS:-512}" \
    --resp_max_tokens "${RESP_MAX_TOKENS:-700}" \
    --eval_per_epoch "${EVAL_PER_EPOCH:-1}" \
    --swap_prob "${SWAP_PROB:-0.5}" \
    --skip_final_eval \
    "${TRAIN_EXTRA_ARGS[@]}" \
    2>&1 | tee "$LOG_DIR/train_${TS}.log"

# 3. Predict on Kaggle test split (local sanity / submission file)
python -u -m src.predict \
    --test_csv "$DATA_DIR/test.csv" \
    --adapter_dir "$RUN_DIR/final" \
    --base_model "$MODEL" \
    --out_csv "submission_${TS}.csv" \
    --max_length "${MAX_LENGTH:-2048}" \
    --prompt_max_tokens "${PROMPT_MAX_TOKENS:-512}" \
    --resp_max_tokens "${RESP_MAX_TOKENS:-700}" \
    --temperature "${TEMPERATURE:-1.0}" \
    --uniform_blend "${UNIFORM_BLEND:-0.03}" \
    --calibration_json "$RUN_DIR/calibration.json" \
    --tta_swap \
    2>&1 | tee "$LOG_DIR/predict_${TS}.log"

echo "Done. submission_${TS}.csv ready."
