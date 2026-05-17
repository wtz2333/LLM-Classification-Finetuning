"""QLoRA fine-tuning of an Instruct LLM as a 3-class sequence classifier
for the Kaggle "LLM Classification Finetuning" (Chatbot Arena) task.

Example:
    CUDA_VISIBLE_DEVICES=0 python -m src.train \
        --train_csv data/train.csv \
        --output_dir runs/qwen25_7b_qlora \
        --model_name Qwen/Qwen2.5-7B-Instruct \
        --epochs 1 --bs 1 --grad_accum 16 --lr 2e-4 --max_length 2048
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

import bitsandbytes as bnb  # noqa: F401  (ensure available)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

# Make `src` importable when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import (
    ArenaDataset,
    LeftPadCollator,
    LABEL_COLS,
    append_swapped_examples,
    labels_from_frame,
    load_dataframe,
)


def set_seed(s: int):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--model_name", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--prompt_max_tokens", type=int, default=512)
    ap.add_argument("--resp_max_tokens", type=int, default=700)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--label_smoothing", type=float, default=0.02)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--swap_prob", type=float, default=0.0)
    ap.add_argument("--swap_augment", action="store_true",
                    help="Append deterministic A/B-swapped copies of the training rows.")
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--eval_per_epoch", type=int, default=1,
                    help="Number of step-based validation runs per epoch. Keep 1 so the final step is evaluated/saved.")
    ap.add_argument("--skip_final_eval", action="store_true",
                    help="Skip the extra evaluate() after saving; training already evaluates at save steps.")
    ap.add_argument("--calibrate", action="store_true",
                    help="Run one validation prediction at the end and tune temperature/uniform blend.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--logging_steps", type=int, default=20)
    ap.add_argument("--max_train_samples", type=int, default=0,
                    help="0 = use all; >0 truncates the train split (debug).")
    return ap.parse_args()


def build_model_and_tokenizer(model_name: str, lora_r: int, lora_alpha: int, lora_dropout: float):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # last-token pooling friendly

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    config.num_labels = 3
    config.pad_token_id = tokenizer.pad_token_id

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        config=config,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"]
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="SEQ_CLS",
        target_modules=target_modules,
        modules_to_save=["score"],  # train the new classification head fully
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model, tokenizer


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    probs = np.clip(probs, 1e-7, 1 - 1e-7)
    preds = probs.argmax(-1)
    ll = log_loss(labels, probs, labels=[0, 1, 2])
    acc = (preds == labels).mean()
    pred_counts = np.bincount(preds, minlength=3) / max(1, len(preds))
    prob_mean = probs.mean(axis=0)
    return {
        "log_loss": float(ll),
        "acc": float(acc),
        "pred_a": float(pred_counts[0]),
        "pred_b": float(pred_counts[1]),
        "pred_tie": float(pred_counts[2]),
        "prob_a": float(prob_mean[0]),
        "prob_b": float(prob_mean[1]),
        "prob_tie": float(prob_mean[2]),
    }


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    logits = logits / max(temperature, 1e-6)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def tune_calibration(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    best = {"temperature": 1.0, "uniform_blend": 0.0, "log_loss": float("inf")}
    temperatures = [0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
    blends = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15]
    for temp in temperatures:
        base = softmax_np(logits, temp)
        for blend in blends:
            probs = (1.0 - blend) * base + blend / len(LABEL_COLS)
            score = log_loss(labels, probs, labels=[0, 1, 2])
            if score < best["log_loss"]:
                best = {
                    "temperature": float(temp),
                    "uniform_blend": float(blend),
                    "log_loss": float(score),
                }
    return best


def metric_history(trainer: Trainer) -> list[dict]:
    return [row for row in trainer.state.log_history if "eval_log_loss" in row]


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "train_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    print("[train] loading data ...")
    df = load_dataframe(args.train_csv)
    labels = labels_from_frame(df)
    train_df, val_df = train_test_split(
        df,
        test_size=args.val_frac,
        random_state=args.seed,
        stratify=labels,
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    if args.max_train_samples > 0:
        train_df = train_df.iloc[: args.max_train_samples].reset_index(drop=True)
    if args.swap_augment:
        train_df = append_swapped_examples(train_df)
    print(f"[train] n_train={len(train_df)} n_val={len(val_df)}")
    print("[train] train label counts:",
          dict(zip(LABEL_COLS, np.bincount(labels_from_frame(train_df), minlength=3).tolist())))
    print("[train] valid label counts:",
          dict(zip(LABEL_COLS, np.bincount(labels_from_frame(val_df), minlength=3).tolist())))

    print("[train] loading model ...")
    model, tokenizer = build_model_and_tokenizer(
        args.model_name, args.lora_r, args.lora_alpha, args.lora_dropout
    )

    train_ds = ArenaDataset(
        train_df, tokenizer,
        max_length=args.max_length,
        prompt_max_tokens=args.prompt_max_tokens,
        resp_max_tokens=args.resp_max_tokens,
        swap_prob=args.swap_prob,
        is_train=True,
        seed=args.seed,
    )
    val_ds = ArenaDataset(
        val_df, tokenizer,
        max_length=args.max_length,
        prompt_max_tokens=args.prompt_max_tokens,
        resp_max_tokens=args.resp_max_tokens,
        swap_prob=0.0,
        is_train=False,
        seed=args.seed,
    )
    collator = LeftPadCollator(pad_token_id=tokenizer.pad_token_id)

    steps_per_epoch = math.ceil(len(train_ds) / (args.bs * args.grad_accum))
    eval_steps = max(50, steps_per_epoch // max(1, args.eval_per_epoch))

    targs = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=max(2, args.bs * 2),
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        label_smoothing_factor=args.label_smoothing,
        lr_scheduler_type="cosine",
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,  # must be a round multiple of eval_steps for load_best_model_at_end
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="log_loss",
        greater_is_better=False,
        optim="paged_adamw_8bit",
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
        dataloader_num_workers=2,
        ddp_find_unused_parameters=False,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    print("[train] starting training ...")
    trainer.train()

    eval_history = metric_history(trainer)
    if eval_history:
        print("[train] eval history:")
        for row in eval_history:
            print(json.dumps(row, indent=None))

    final_dir = os.path.join(args.output_dir, "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print("[train] saved LoRA adapter + tokenizer to", final_dir)

    if args.skip_final_eval:
        metrics = eval_history[-1] if eval_history else {}
    else:
        metrics = trainer.evaluate()
    if args.calibrate:
        print("[train] tuning calibration on validation logits ...")
        pred = trainer.predict(val_ds)
        logits = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
        calibration = tune_calibration(np.asarray(logits), np.asarray(pred.label_ids))
        with open(os.path.join(args.output_dir, "calibration.json"), "w") as f:
            json.dump(calibration, f, indent=2)
        metrics["calibration"] = calibration
        print("[train] calibration:", calibration)
    with open(os.path.join(args.output_dir, "final_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("[train] final metrics:", metrics)


if __name__ == "__main__":
    main()
