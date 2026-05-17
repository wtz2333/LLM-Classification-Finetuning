"""Data utilities: parse Kaggle CSV, build prompt template, head+tail truncation,
and a torch Dataset that supports random A/B swap augmentation."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List

import pandas as pd
import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# JSON-string field parsing
# ---------------------------------------------------------------------------

def _parse_json_list(x) -> List[str]:
    """Kaggle stores `prompt` / `response_a` / `response_b` as JSON-encoded lists.

    Returns a list of strings; falls back to `[str(x)]` on failure.
    """
    if isinstance(x, list):
        return [str(t) if t is not None else "" for t in x]
    if not isinstance(x, str):
        return [str(x)]
    s = x.strip()
    if not s:
        return [""]
    try:
        v = json.loads(s)
        if isinstance(v, list):
            return [("" if t is None else str(t)) for t in v]
        return [str(v)]
    except Exception:
        return [s]


def _join_turns(turns: List[str]) -> str:
    return "\n\n".join(t for t in turns if t is not None)


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

TEMPLATE = (
    "You are an impartial judge comparing two assistant responses to a user prompt.\n"
    "Decide which response is better, or if it's a tie.\n\n"
    "## User Prompt\n{prompt}\n\n"
    "## Response A\n{resp_a}\n\n"
    "## Response B\n{resp_b}\n\n"
    "## Verdict (A, B, or tie):"
)

LABEL_COLS = ["winner_model_a", "winner_model_b", "winner_tie"]


def build_text(prompt: str, resp_a: str, resp_b: str) -> str:
    return TEMPLATE.format(prompt=prompt, resp_a=resp_a, resp_b=resp_b)


# ---------------------------------------------------------------------------
# Head+tail tokenizer-aware truncation of the response fields
# ---------------------------------------------------------------------------

def _truncate_ids(ids: List[int], max_tokens: int, head_ratio: float = 0.6) -> List[int]:
    if len(ids) <= max_tokens:
        return ids
    h = int(max_tokens * head_ratio)
    t = max_tokens - h
    return ids[:h] + ids[-t:]


def encode_example(
    tokenizer,
    prompt: str,
    resp_a: str,
    resp_b: str,
    max_length: int = 2048,
    prompt_max_tokens: int = 512,
    resp_max_tokens: int = 700,
) -> dict:
    """Tokenize a single (prompt, resp_a, resp_b) into input_ids / attention_mask.

    Strategy: cap each field independently with head+tail truncation, then
    assemble the template, then do a final safety truncation to `max_length`.
    """
    def cap(text: str, n: int) -> str:
        ids = tokenizer.encode(text, add_special_tokens=False)
        ids = _truncate_ids(ids, n)
        return tokenizer.decode(ids, skip_special_tokens=True)

    prompt = cap(prompt, prompt_max_tokens)
    resp_a = cap(resp_a, resp_max_tokens)
    resp_b = cap(resp_b, resp_max_tokens)
    text = build_text(prompt, resp_a, resp_b)

    enc = tokenizer(
        text,
        max_length=max_length,
        truncation=True,
        add_special_tokens=True,
        return_tensors=None,
    )
    return enc


# ---------------------------------------------------------------------------
# Pandas helpers
# ---------------------------------------------------------------------------

def load_dataframe(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["prompt_str"] = df["prompt"].map(lambda x: _join_turns(_parse_json_list(x)))
    df["resp_a_str"] = df["response_a"].map(lambda x: _join_turns(_parse_json_list(x)))
    df["resp_b_str"] = df["response_b"].map(lambda x: _join_turns(_parse_json_list(x)))
    return df


def labels_from_frame(df: pd.DataFrame) -> List[int]:
    missing = [c for c in LABEL_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing label columns: {missing}")
    return df[LABEL_COLS].astype(int).to_numpy().argmax(axis=1).tolist()


def add_swap_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return an A/B-swapped copy with labels swapped when present."""
    out = df.copy()
    for left, right in (
        ("response_a", "response_b"),
        ("resp_a_str", "resp_b_str"),
        ("model_a", "model_b"),
    ):
        if left in out.columns and right in out.columns:
            out[left], out[right] = df[right], df[left]

    if all(c in out.columns for c in LABEL_COLS):
        out["winner_model_a"] = df["winner_model_b"].astype(int)
        out["winner_model_b"] = df["winner_model_a"].astype(int)
        out["winner_tie"] = df["winner_tie"].astype(int)
    return out


def append_swapped_examples(df: pd.DataFrame) -> pd.DataFrame:
    """Concatenate original examples with deterministic A/B-swapped examples."""
    swapped = add_swap_columns(df)
    return pd.concat([df, swapped], ignore_index=True)


# ---------------------------------------------------------------------------
# Torch Dataset
# ---------------------------------------------------------------------------

class ArenaDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        max_length: int = 2048,
        prompt_max_tokens: int = 512,
        resp_max_tokens: int = 700,
        swap_prob: float = 0.0,
        is_train: bool = True,
        seed: int = 0,
    ):
        self.df = df.reset_index(drop=True)
        self.tok = tokenizer
        self.max_length = max_length
        self.prompt_max_tokens = prompt_max_tokens
        self.resp_max_tokens = resp_max_tokens
        self.swap_prob = swap_prob
        self.is_train = is_train
        self.has_labels = all(c in df.columns for c in LABEL_COLS)
        self.seed = seed

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        prompt = row["prompt_str"]
        a = row["resp_a_str"]
        b = row["resp_b_str"]
        # Deterministic per-row swap avoids worker-local RNG drift while keeping
        # the single-epoch training cost unchanged.
        swap_score = ((idx * 1_103_515_245 + self.seed * 12_345) & 0xFFFFFFFF) / 0x100000000
        swap = self.is_train and (swap_score < self.swap_prob)
        if swap:
            a, b = b, a

        enc = encode_example(
            self.tok, prompt, a, b,
            max_length=self.max_length,
            prompt_max_tokens=self.prompt_max_tokens,
            resp_max_tokens=self.resp_max_tokens,
        )
        item = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
        }
        if self.has_labels:
            y = [int(row[c]) for c in LABEL_COLS]  # one-hot in CSV
            label = int(y.index(1))
            if swap and label in (0, 1):
                label = 1 - label
            item["labels"] = label
        return item


# ---------------------------------------------------------------------------
# Collator (left-padded so the last token is a real token for last-token pool)
# ---------------------------------------------------------------------------

@dataclass
class LeftPadCollator:
    pad_token_id: int

    def __call__(self, batch: List[dict]) -> dict:
        max_len = max(len(b["input_ids"]) for b in batch)
        input_ids, attn, labels = [], [], []
        for b in batch:
            ids = b["input_ids"]
            am = b["attention_mask"]
            pad = max_len - len(ids)
            input_ids.append([self.pad_token_id] * pad + list(ids))
            attn.append([0] * pad + list(am))
            if "labels" in b:
                labels.append(b["labels"])
        out = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }
        if labels:
            out["labels"] = torch.tensor(labels, dtype=torch.long)
        return out
