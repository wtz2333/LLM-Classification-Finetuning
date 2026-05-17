# LLM Classification Finetuning

本项目是 Kaggle 竞赛
[`llm-classification-finetuning`](https://www.kaggle.com/competitions/llm-classification-finetuning)
的代码实现。任务目标是根据用户 prompt 和两个大模型回答，预测用户更偏好：
`winner_model_a`、`winner_model_b` 或 `winner_tie`。

项目使用 Qwen2.5 作为三分类 judge model，通过 4-bit QLoRA 微调
`AutoModelForSequenceClassification`，并生成符合 Kaggle 要求的
`submission.csv`。

## 方法概述

- 基座模型：`Qwen/Qwen2.5-7B-Instruct`
- 任务形式：三分类序列分类
- 标签：
  - `winner_model_a`
  - `winner_model_b`
  - `winner_tie`
- 训练方式：4-bit NF4 QLoRA
- 模型结构：`AutoModelForSequenceClassification`
- 输入格式：用户 prompt + Response A + Response B + judge-style verdict prompt
- 长文本处理：对 prompt、response A、response B 分别做 tokenizer-aware head+tail 截断
- 验证方式：stratified holdout validation split
- 位置偏置处理：训练时随机 A/B swap augmentation
- 概率校准：可选 validation temperature / uniform blend tuning
- Kaggle 推理：使用单文件 `kaggle_infer.py` 在 Notebook 中生成提交文件

## 目录结构

```text
.
├── download_data.py       # 使用 Kaggle CLI 下载竞赛数据
├── kaggle_infer.py        # Kaggle Notebook 推理脚本
├── requirements.txt       # Python 依赖列表
├── run.sh                 # 下载数据 -> 训练 -> 本地预测的一键脚本
├── setup_env.sh           # 安装依赖到 conda 环境
└── src
    ├── data.py            # 数据读取、prompt 构造、截断、Dataset
    ├── predict.py         # 本地推理与可选 A/B swap TTA
    └── train.py           # QLoRA 三分类训练代码
```

## 环境配置

建议使用 conda 环境：

```bash
conda create -n llm-lab1 python=3.11 -y
conda activate llm-lab1
bash setup_env.sh
```

`setup_env.sh` 默认使用环境名 `llm-lab1`。如果你的环境名不同，可以通过
`CONDA_ENV_NAME` 指定：

```bash
CONDA_ENV_NAME=my-env bash setup_env.sh
```

`requirements.txt` 记录了主要 Python 依赖。由于 PyTorch 的 CUDA wheel 需要和
机器环境匹配，建议优先使用 `setup_env.sh` 中的安装方式；如需手动安装，请根据
自己的 CUDA 版本选择合适的 PyTorch wheel。

## 数据下载

先配置 Kaggle API 凭据，然后运行：

```bash
python download_data.py --out_dir data
```

下载后目录中应包含：

```text
data/train.csv
data/test.csv
data/sample_submission.csv
```

## 训练

默认一键训练：

```bash
bash run.sh
```

常用环境变量：

```bash
# 指定模型，可以是 Hugging Face model id，也可以是本地模型快照路径。
MODEL=Qwen/Qwen2.5-7B-Instruct bash run.sh

# 指定 GPU。
CUDA_VISIBLE_DEVICES=0 bash run.sh

# 指定数据、输出和日志目录。
DATA_DIR=data RUN_DIR=runs/qwen25_7b_qlora LOG_DIR=logs bash run.sh

# 稳定训练配置。
LR=5e-5 LABEL_SMOOTHING=0.02 EVAL_PER_EPOCH=1 CALIBRATE=1 bash run.sh

# 快速调试，只使用部分训练样本。
MAX_LENGTH=1536 MAX_TRAIN_SAMPLES=1000 bash run.sh

# 更强但更慢的确定性 A/B swap 数据增强。
SWAP_AUGMENT=1 bash run.sh
```

训练完成后，LoRA adapter 默认保存在：

```text
runs/.../final/
```

如果开启 `CALIBRATE=1`，还会保存：

```text
runs/.../calibration.json
runs/.../final_metrics.json
```

## 本地推理

训练完成后可以本地生成一个 sanity-check 提交文件：

```bash
python -m src.predict \
  --test_csv data/test.csv \
  --adapter_dir runs/qwen25_7b_qlora/final \
  --base_model Qwen/Qwen2.5-7B-Instruct \
  --out_csv submission.csv \
  --calibration_json runs/qwen25_7b_qlora/calibration.json \
  --tta_swap
```