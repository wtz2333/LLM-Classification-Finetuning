"""Self-contained inference script intended for the Kaggle Notebook submission.

Upload the competition data, the base model snapshot, and the trained LoRA
adapter as Kaggle Datasets. Override the paths below with environment variables
if your dataset slugs differ.

Then enable a GPU runtime, turn OFF internet, and run this script.
"""
import os, json, sys, math, gc
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm

from peft import PeftModel
from transformers import (
    AutoConfig, AutoTokenizer, AutoModelForSequenceClassification,
    BitsAndBytesConfig,
)

# ---------------- paths (override if your dataset slugs differ) ----------------
COMP_DIR    = os.environ.get("KAGGLE_COMP_DIR", "/kaggle/input/llm-classification-finetuning")
BASE_MODEL  = os.environ.get("KAGGLE_BASE_MODEL", "/kaggle/input/qwen25-7b-instruct")
ADAPTER_DIR = os.environ.get("KAGGLE_ADAPTER_DIR", "/kaggle/input/arena-lora")
TEST_CSV    = os.path.join(COMP_DIR, "test.csv")
OUT_CSV     = os.environ.get("KAGGLE_OUT_CSV", "/kaggle/working/submission.csv")

MAX_LEN          = 1536
PROMPT_MAX_TOK   = 384
RESP_MAX_TOK     = 520
BATCH_SIZE       = 4
TTA_SWAP         = False
TEMPERATURE      = 1.0
UNIFORM_BLEND    = 0.0

def get_compute_dtype():
    if not torch.cuda.is_available():
        return torch.float16
    major, _minor = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float16

TORCH_DTYPE      = get_compute_dtype()

LABEL_COLS = ["winner_model_a", "winner_model_b", "winner_tie"]

TEMPLATE = (
    "You are an impartial judge comparing two assistant responses to a user prompt.\n"
    "Decide which response is better, or if it's a tie.\n\n"
    "## User Prompt\n{prompt}\n\n"
    "## Response A\n{resp_a}\n\n"
    "## Response B\n{resp_b}\n\n"
    "## Verdict (A, B, or tie):"
)

def _parse_json_list(x):
    if isinstance(x, list):
        return [str(t) if t is not None else "" for t in x]
    if not isinstance(x, str):
        return [str(x)]
    s = x.strip()
    if not s: return [""]
    try:
        v = json.loads(s)
        return [("" if t is None else str(t)) for t in v] if isinstance(v, list) else [str(v)]
    except Exception:
        return [s]

def _join(turns): return "\n\n".join(t for t in turns if t is not None)

def _truncate_ids(ids, n, head_ratio=0.6):
    if len(ids) <= n: return ids
    h = int(n * head_ratio); t = n - h
    return ids[:h] + ids[-t:]

def check_bitsandbytes():
    try:
        import bitsandbytes as bnb
        from transformers.utils import is_bitsandbytes_available
        print("bitsandbytes =", getattr(bnb, "__version__", "unknown"))
        print("bitsandbytes available to transformers =", is_bitsandbytes_available())
        if not is_bitsandbytes_available():
            raise RuntimeError(
                "bitsandbytes is installed but transformers cannot use it. "
                "Restart the Kaggle session and run the offline install cell before this script."
            )
    except Exception as exc:
        raise RuntimeError(
            "bitsandbytes>=0.46.1 is required for 4-bit inference. "
            "Run this as the first Kaggle cell before importing transformers: "
            "!python -m pip install -q --no-deps --force-reinstall /kaggle/input/<bitsandbytes-dataset>/*.whl"
        ) from exc

def encode(tokenizer, prompt, a, b):
    def cap(text, n):
        ids = tokenizer.encode(text, add_special_tokens=False)
        return tokenizer.decode(_truncate_ids(ids, n), skip_special_tokens=True)
    text = TEMPLATE.format(
        prompt=cap(prompt, PROMPT_MAX_TOK),
        resp_a=cap(a, RESP_MAX_TOK),
        resp_b=cap(b, RESP_MAX_TOK),
    )
    return tokenizer(text, max_length=MAX_LEN, truncation=True, add_special_tokens=True)

class TestDS(Dataset):
    def __init__(self, df, tok, swap=False):
        self.df = df.reset_index(drop=True); self.tok = tok; self.swap = swap
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        a, b = r["resp_a_str"], r["resp_b_str"]
        if self.swap: a, b = b, a
        e = encode(self.tok, r["prompt_str"], a, b)
        return {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"]}

class LeftPad:
    def __init__(self, pad): self.pad = pad
    def __call__(self, batch):
        m = max(len(b["input_ids"]) for b in batch)
        ids, am = [], []
        for b in batch:
            p = m - len(b["input_ids"])
            ids.append([self.pad]*p + list(b["input_ids"]))
            am.append([0]*p + list(b["attention_mask"]))
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(am)}

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required. Enable Accelerator -> GPU in the Kaggle Notebook settings.")
    print("gpu =", torch.cuda.get_device_name(0))
    print("dtype =", TORCH_DTYPE)
    check_bitsandbytes()

    df = pd.read_csv(TEST_CSV)
    df["prompt_str"] = df["prompt"].map(lambda x: _join(_parse_json_list(x)))
    df["resp_a_str"] = df["response_a"].map(lambda x: _join(_parse_json_list(x)))
    df["resp_b_str"] = df["response_b"].map(lambda x: _join(_parse_json_list(x)))
    print("n_test =", len(df))

    tok = AutoTokenizer.from_pretrained(ADAPTER_DIR, use_fast=True, trust_remote_code=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    cfg = AutoConfig.from_pretrained(BASE_MODEL, trust_remote_code=True)
    cfg.num_labels = 3; cfg.pad_token_id = tok.pad_token_id

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=TORCH_DTYPE)
    base = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, config=cfg, quantization_config=bnb,
        torch_dtype=TORCH_DTYPE, device_map={"": 0}, trust_remote_code=True)
    base.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(base, ADAPTER_DIR).eval()

    @torch.no_grad()
    def run(swap):
        ds = TestDS(df, tok, swap=swap)
        dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                        collate_fn=LeftPad(tok.pad_token_id), num_workers=2)
        outs = []
        for batch in tqdm(dl, desc=("swap" if swap else "orig")):
            batch = {k: v.to(model.device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=TORCH_DTYPE):
                logits = model(**batch).logits.float()
            outs.append(torch.softmax(logits / max(TEMPERATURE, 1e-6), -1).cpu().numpy())
        p = np.concatenate(outs, 0)
        if swap: p = p[:, [1, 0, 2]]
        return p

    p1 = run(False)
    if TTA_SWAP:
        p2 = run(True); probs = 0.5 * (p1 + p2)
    else:
        probs = p1
    if UNIFORM_BLEND > 0:
        alpha = min(max(UNIFORM_BLEND, 0.0), 1.0)
        probs = (1.0 - alpha) * probs + alpha / len(LABEL_COLS)
    probs = np.clip(probs, 1e-7, 1 - 1e-7)
    probs = probs / probs.sum(1, keepdims=True)

    sub = pd.DataFrame({
        "id": df["id"].values,
        LABEL_COLS[0]: probs[:, 0],
        LABEL_COLS[1]: probs[:, 1],
        LABEL_COLS[2]: probs[:, 2],
    })
    sub.to_csv(OUT_CSV, index=False)
    print("wrote", OUT_CSV, sub.head(), sep="\n")

if __name__ == "__main__":
    main()
