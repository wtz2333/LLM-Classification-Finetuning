"""Download the Chatbot-Arena LLM Classification Finetuning dataset via Kaggle API.

Usage:
    python download_data.py --out_dir data/
"""
import argparse
import os
import subprocess
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--competition", default="llm-classification-finetuning")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cmd = [
        "kaggle", "competitions", "download",
        "-c", args.competition, "-p", str(out),
    ]
    print("[download_data]", " ".join(cmd))
    subprocess.run(cmd, check=True)

    zip_path = out / f"{args.competition}.zip"
    if zip_path.exists():
        subprocess.run(["unzip", "-o", str(zip_path), "-d", str(out)], check=True)
        print("[download_data] unzipped to", out)
    for f in out.iterdir():
        print(" -", f.name, f.stat().st_size)


if __name__ == "__main__":
    main()
