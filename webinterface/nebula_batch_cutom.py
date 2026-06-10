"""
nebula_batch_custom.py

Read a CSV that specifies per‑row system prompt, temperature, model name
and number of repetitions, send the requests to Nebula, and write the
answers back to a new CSV.
"""

import os
import time
from pathlib import Path

import pandas as pd
import requests
import tqdm
from dotenv import load_dotenv

# ----------------------------------------------------------------------
# 1️⃣  Load environment (NEBULA_API_TOKEN)
# ----------------------------------------------------------------------
load_dotenv()
TOKEN = os.getenv("NEBULA_API_TOKEN")
if not TOKEN:
    raise RuntimeError("❌ NEBULA_API_TOKEN not found. Set it in .env or the environment.")

# ----------------------------------------------------------------------
# 2️⃣  Fixed endpoint – this is the URL from the Nebula docs [2][3]
# ----------------------------------------------------------------------
BASE_URL = "https://nebula.cs.vu.nl/api/chat/completions"
HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
    "Content-Type": "application/json",
}

# ----------------------------------------------------------------------
# 3️⃣  Core function that talks to Nebula
# ----------------------------------------------------------------------
def nebula_chat(
    user_prompt: str,
    system_prompt: str,
    model_name: str,
    temperature: float,
    max_tokens: int = 512,
) -> str:
    """
    Sends a single request to Nebula and returns the assistant's reply.
    Mirrors the example shown in the Nebula documentation [2][3].
    """
    payload = {
        "model": model_name,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
    }

    resp = requests.post(BASE_URL, headers=HEADERS, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    # The OpenAI‑compatible schema: choices[0].message.content
    return data["choices"][0]["message"]["content"].strip()


# ----------------------------------------------------------------------
# 4️⃣  Process the CSV, honouring the per‑row parameters & repetitions
# ----------------------------------------------------------------------
def process_csv(
    input_csv: Path,
    output_csv: Path,
    *,
    user_col: str = "user_prompt",
    system_col: str = "system_prompt",
    temp_col: str = "temperature",
    model_col: str = "model_name",
    reps_col: str = "repetitions",
    resp_col: str = "response",          # name of the column that will hold *one* answer
    rep_index_col: str = "rep_index",    # optional column to indicate which repeat it is
) -> None:
    df = pd.read_csv(input_csv)

    # Verify required columns exist
    required = {user_col, system_col, temp_col, model_col, reps_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required column(s) in CSV: {missing}")

    # We'll build a *new* DataFrame that expands repetitions into separate rows
    expanded_rows = []

    for _, row in tqdm.tqdm(df.iterrows(), total=len(df), desc="Processing rows"):
        user_prompt   = str(row[user_col])
        system_prompt = str(row[system_col])
        temperature   = float(row[temp_col])
        model_name    = str(row[model_col])
        repetitions   = int(row[reps_col])

        # Guard against non‑positive repetition counts
        repetitions = max(1, repetitions)

        for rep in range(1, repetitions + 1):
            try:
                answer = nebula_chat(
                    user_prompt=user_prompt,
                    system_prompt=system_prompt,
                    model_name=model_name,
                    temperature=temperature,
                )
            except Exception as exc:
                answer = f"[error: {exc}]"

            # Copy the original row data and add the dynamic fields
            new_row = row.to_dict()
            new_row[resp_col] = answer
            new_row[rep_index_col] = rep
            expanded_rows.append(new_row)

    # Create DataFrame from the expanded list and write out
    out_df = pd.DataFrame(expanded_rows)
    out_df.to_csv(output_csv, index=False)
    print(f"\n✅ Done – results saved to {output_csv.resolve()}")


# ----------------------------------------------------------------------
# 5️⃣  CLI entry point
# ----------------------------------------------------------------------
def build_argparser():
    import argparse

    p = argparse.ArgumentParser(
        description=(
            "Batch‑process Nebula prompts where each CSV row can specify its own "
            "system prompt, temperature, model name, and number of repetitions."
        )
    )
    p.add_argument("input_csv", type=Path, help="CSV file with per‑row parameters.")
    p.add_argument("-o", "--output", type=Path, default=None,
                   help="Output CSV (default: <input>_expanded.csv).")
    p.add_argument("--user-col", default="user_prompt")
    p.add_argument("--system-col", default="system_prompt")
    p.add_argument("--temp-col", default="temperature")
    p.add_argument("--model-col", default="model_name")
    p.add_argument("--reps-col", default="repetitions")
    p.add_argument("--response-col", default="response")
    p.add_argument("--rep-index-col", default="rep_index")
    return p


def main():
    args = build_argparser().parse_args()
    out_path = args.output or args.input_csv.parent / f"{args.input_csv.stem}_expanded.csv"
    process_csv(
        input_csv=args.input_csv,
        output_csv=out_path,
        user_col=args.user_col,
        system_col=args.system_col,
        temp_col=args.temp_col,
        model_col=args.model_col,
        reps_col=args.reps_col,
        resp_col=args.response_col,
        rep_index_col=args.rep_index_col,
    )


if __name__ == "__main__":
    main()
