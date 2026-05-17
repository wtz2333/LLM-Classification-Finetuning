#!/usr/bin/env bash
# Install dependencies into an existing conda environment.
# Run with:  bash setup_env.sh
set -euo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_NAME:-llm-lab1}"

# Pin to a CUDA-12.1 wheel set that works with 4-bit bitsandbytes training.
pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cu121 \
    "torch==2.4.0" "torchvision==0.19.0"

pip install \
    "transformers==4.45.2" \
    "accelerate==0.34.2" \
    "peft==0.13.2" \
    "bitsandbytes>=0.46.1" \
    "datasets==3.0.1" \
    "trl==0.11.4" \
    "sentencepiece" "protobuf" "safetensors" \
    "tqdm" "scikit-learn" "pandas" "numpy<2.1" "huggingface_hub"

python - <<'PY'
import torch, transformers, peft, bitsandbytes
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "n_gpu", torch.cuda.device_count())
print("transformers", transformers.__version__,
      "peft", peft.__version__, "bnb", bitsandbytes.__version__)
PY
