"""Inference with optional A/B-swap test-time augmentation.

Loads the base model in 4-bit, attaches the trained LoRA adapter, runs
predictions over `--test_csv`, averages the original and the A/B-swapped
softmax probabilities, and writes a Kaggle `submission.csv`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from peft import PeftModel
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import ArenaDataset, LeftPadCollator, LABEL_COLS, load_dataframe


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--adapter_dir", required=True,
                    help="Path to the LoRA adapter directory (e.g. runs/.../final)")
    ap.add_argument("--base_model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--out_csv", default="submission.csv")
    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--prompt_max_tokens", type=int, default=512)
    ap.add_argument("--resp_max_tokens", type=int, default=700)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--tta_swap", action="store_true",
                    help="Average with predictions on A/B-swapped inputs.")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="Softmax temperature. Values >1 make probabilities less confident.")
    ap.add_argument("--uniform_blend", type=float, default=0.03,
                    help="Blend probability with uniform prior after TTA to improve log-loss robustness.")
    ap.add_argument("--calibration_json", default=None,
                    help="Optional JSON from training with temperature/uniform_blend keys.")
    ap.add_argument("--no_4bit", action="store_true",
                    help="Load in bf16 instead of 4-bit (needs more VRAM).")
    return ap.parse_args()


def load_model(base_model: str, adapter_dir: str, no_4bit: bool):
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    config = AutoConfig.from_pretrained(base_model, trust_remote_code=True)
    config.num_labels = 3
    config.pad_token_id = tokenizer.pad_token_id

    kwargs = dict(
        config=config,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )
    if not no_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    base = AutoModelForSequenceClassification.from_pretrained(base_model, **kwargs)
    base.config.pad_token_id = tokenizer.pad_token_id
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def predict_probs(model, tokenizer, df: pd.DataFrame, args, swap: bool) -> np.ndarray:
    if swap:
        df = df.copy()
        df["resp_a_str"], df["resp_b_str"] = df["resp_b_str"], df["resp_a_str"]
    ds = ArenaDataset(
        df, tokenizer,
        max_length=args.max_length,
        prompt_max_tokens=args.prompt_max_tokens,
        resp_max_tokens=args.resp_max_tokens,
        swap_prob=0.0,
        is_train=False,
    )
    coll = LeftPadCollator(pad_token_id=tokenizer.pad_token_id)
    loader = DataLoader(ds, batch_size=args.bs, shuffle=False,
                        collate_fn=coll, num_workers=2, pin_memory=True)
    probs = []
    for batch in tqdm(loader, desc=("swap" if swap else "orig")):
        batch = {k: v.to(model.device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(**batch).logits.float()
        p = torch.softmax(logits / max(args.temperature, 1e-6), dim=-1).cpu().numpy()
        probs.append(p)
    probs = np.concatenate(probs, axis=0)
    if swap:
        # In swapped inputs the model output dimension order for a/b is also
        # swapped relative to the original A/B. Restore to the original order.
        probs = probs[:, [1, 0, 2]]
    return probs


def main():
    args = parse_args()
    if args.calibration_json and Path(args.calibration_json).exists():
        with open(args.calibration_json, encoding="utf-8") as f:
            calibration = json.load(f)
        args.temperature = float(calibration.get("temperature", args.temperature))
        args.uniform_blend = float(calibration.get("uniform_blend", args.uniform_blend))
        print("[predict] loaded calibration:", calibration)

    print("[predict] loading test ...")
    df = load_dataframe(args.test_csv)
    print("[predict] n_test =", len(df))

    print("[predict] loading model ...")
    model, tokenizer = load_model(args.base_model, args.adapter_dir, args.no_4bit)

    p1 = predict_probs(model, tokenizer, df, args, swap=False)
    if args.tta_swap:
        p2 = predict_probs(model, tokenizer, df, args, swap=True)
        probs = 0.5 * (p1 + p2)
    else:
        probs = p1

    if args.uniform_blend > 0:
        alpha = min(max(args.uniform_blend, 0.0), 1.0)
        probs = (1.0 - alpha) * probs + alpha / len(LABEL_COLS)
    probs = np.clip(probs, 1e-7, 1 - 1e-7)
    probs = probs / probs.sum(axis=1, keepdims=True)

    sub = pd.DataFrame({
        "id": df["id"].values,
        LABEL_COLS[0]: probs[:, 0],
        LABEL_COLS[1]: probs[:, 1],
        LABEL_COLS[2]: probs[:, 2],
    })
    sub.to_csv(args.out_csv, index=False)
    print("[predict] wrote", args.out_csv, "rows=", len(sub))
    print(sub.head())


if __name__ == "__main__":
    main()
