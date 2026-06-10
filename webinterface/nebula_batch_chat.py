#!/usr/bin/env python3
"""
nebula_batch_chat.py

Read prompts from a CSV, send each to the Nebula chat/completions API,
and write the responses to a new CSV.
"""

import os
import time
from pathlib import Path

import pandas as pd
import requests
import tqdm
from dotenv import load_dotenv

# ----------------------------------------------------------------------
# Load environment variables (NEBULA_API_TOKEN)
# ----------------------------------------------------------------------
load_dotenv()
TOKEN = os.getenv("NEBULA_API_TOKEN")
if not TOKEN:
    raise RuntimeError("❌ NEBULA_API_TOKEN not found. Set it in .env or the environment.")


# ----------------------------------------------------------------------
# Configuration – adjust if your Nebula server lives elsewhere
# ----------------------------------------------------------------------
BASE_URL = "https://nebula.cs.vu.nl/api/chat/completions"  # <-- endpoint from the docs
MODEL    = "FAST.gpt-oss:120b"                               # change to the model you prefer
HEADERS  = {
    "Authorization": f"Bearer {TOKEN}",
    "Content-Type":  "application/json",
}
MAX_TOKENS   = 512
TEMPERATURE  = 0.7
MAX_RETRIES  = 5          # how many times to retry a failing request
DELAY_BETWEEN = 0.2      # seconds to pause between calls (helps avoid throttling)


# ----------------------------------------------------------------------
def call_nebula(prompt: str) -> str:
    """
    Send a single prompt to Nebula and return the assistant's reply.
    Implements a small exponential‑back‑off retry loop.
    """
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user",   "content": prompt}
        ],
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "stream": False               # set True if you ever want token‑wise streaming
    }

    attempt = 0
    while True:
        try:
            resp = requests.post(BASE_URL, headers=HEADERS, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            # The response follows the OpenAI schema:
            return data["choices"][0]["message"]["content"].strip()
        except (requests.exceptions.RequestException, KeyError) as exc:
            if attempt >= MAX_RETRIES:
                return f"[error after {MAX_RETRIES} retries: {exc}]"
            backoff = min(60, 2 ** attempt)   # exponential back‑off, capped at 60 s
            tqdm.tqdm.write(
                f"⚠️  Request failed (attempt {attempt+1}/{MAX_RETRIES}): {exc}. "
                f"Retrying in {backoff}s..."
            )
            time.sleep(backoff)
            attempt += 1


# ----------------------------------------------------------------------
def process_csv(input_csv: Path, output_csv: Path, prompt_column: str = "prompt",
                response_column: str = "response") -> None:
    """
    Core loop: read CSV → call Nebula → write results.
    """
    df = pd.read_csv(input_csv)

    if prompt_column not in df.columns:
        raise ValueError(f"Column `{prompt_column}` not found in {input_csv}")

    # Ensure the response column exists
    df[response_column] = ""

    for idx in tqdm.tqdm(df.index, desc="Sending prompts", unit="prompt"):
        prompt = str(df.at[idx, prompt_column])
        df.at[idx, response_column] = call_nebula(prompt)
        if DELAY_BETWEEN:
            time.sleep(DELAY_BETWEEN)

    df.to_csv(output_csv, index=False)
    print(f"\n✅ Finished – results saved to {output_csv.resolve()}")


# ----------------------------------------------------------------------
def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Batch‑send prompts from a CSV to the Nebula chat API."
    )
    parser.add_argument("input_csv", type=Path,
                        help="Path to the CSV that contains a `prompt` column.")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="Output CSV (default: <input>_with_responses.csv).")
    parser.add_argument("--prompt-col", default="prompt",
                        help="Name of the column holding prompts.")
    parser.add_argument("--response-col", default="response",
                        help="Name of the column to store answers.")
    args = parser.parse_args()

    out_path = args.output or args.input_csv.parent / f"{args.input_csv.stem}_with_responses.csv"
    process_csv(
        input_csv=args.input_csv,
        output_csv=out_path,
        prompt_column=args.prompt_col,
        response_column=args.response_col,
    )


if __name__ == "__main__":
    main()
