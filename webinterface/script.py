"""
batch_prompt_sender.py
----------------------
Read prompts from a CSV, send each to an LLM, and write the responses
to a new CSV (or augment the original file).

Features
--------
* Simple config via command‑line arguments or environment variables
* Automatic exponential back‑off on rate‑limit / transient errors
* tqdm progress bar
* Optional column name for the output (default: `response`)
* Supports both a brand‑new output file or an in‑place augmentation
"""

import argparse
import os
import time
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd
import openai
import tqdm
from dotenv import load_dotenv

# ----------------------------------------------------------------------
# 1️⃣  Load configuration & helper utilities
# ----------------------------------------------------------------------
load_dotenv()  # pulls OPENAI_API_KEY from .env if present

# --------------------------------------------------------------
def exponential_backoff(attempt: int, base: float = 1.0, cap: float = 60.0) -> float:
    """Return sleep time for a given retry attempt."""
    return min(cap, base * (2 ** attempt))

# --------------------------------------------------------------
def call_openai(
    prompt: str,
    model: str = "gpt-3.5-turbo",
    temperature: float = 0.7,
    max_tokens: int = 500,
    **overrides: Any,
) -> str:
    """
    Send a single prompt to OpenAI's chat completion endpoint.
    Returns the model's raw text answer.
    """
    # The Chat API expects a list of messages; we use a single user message.
    messages = [{"role": "user", "content": prompt}]

    response = openai.ChatCompletion.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        **overrides,
    )
    # The assistant's content is the answer.
    return response["choices"][0]["message"]["content"].strip()

# ----------------------------------------------------------------------
# 2️⃣  Core batch‑processing function
# ----------------------------------------------------------------------
def process_csv(
    input_path: Path,
    output_path: Path,
    prompt_col: str = "prompt",
    response_col: str = "response",
    model: str = "gpt-3.5-turbo",
    temperature: float = 0.7,
    max_tokens: int = 500,
    max_retries: int = 5,
    delay_between_calls: float = 0.0,
) -> None:
    """
    Reads `input_path`, calls the LLM for each row, and writes a CSV with an extra
    column (`response_col`) containing the model output.
    """
    # ------------------------------------------------------------------
    # Load CSV
    # ------------------------------------------------------------------
    df = pd.read_csv(input_path)
    if prompt_col not in df.columns:
        raise ValueError(f"Column `{prompt_col}` not found in {input_path}")

    # Pre‑allocate the response column so pandas knows the dtype early on
    df[response_col] = ""

    # ------------------------------------------------------------------
    # Iterate with tqdm progress bar
    # ------------------------------------------------------------------
    for idx in tqdm.tqdm(df.index, desc="Sending prompts", unit="prompt"):
        prompt_text = str(df.at[idx, prompt_col])

        # --------------------------------------------------------------
        # Retry loop with exponential back‑off
        # --------------------------------------------------------------
        attempt = 0
        while True:
            try:
                answer = call_openai(
                    prompt=prompt_text,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                df.at[idx, response_col] = answer
                break  # success → exit retry loop
            except openai.error.RateLimitError as e:
                if attempt >= max_retries:
                    df.at[idx, response_col] = f"[Rate limit error after {attempt} retries]"
                    break
                wait = exponential_backoff(attempt)
                tqdm.tqdm.write(
                    f"Rate limit hit (row {idx}). Sleeping {wait:.1f}s (attempt {attempt+1})"
                )
                time.sleep(wait)
                attempt += 1
            except openai.error.APIError as e:
                # Transient server‑side error – treat like rate limit
                if attempt >= max_retries:
                    df.at[idx, response_col] = f"[API error after {attempt} retries]"
                    break
                wait = exponential_backoff(attempt)
                tqdm.tqdm.write(
                    f"API error ({e}). Sleeping {wait:.1f}s (attempt {attempt+1})"
                )
                time.sleep(wait)
                attempt += 1
            except Exception as e:
                # Unexpected error → store it and continue
                df.at[idx, response_col] = f"[Unexpected error: {e}]"
                break

        # Optional small pause to stay well under provider rate limits
        if delay_between_calls > 0:
            time.sleep(delay_between_calls)

    # ------------------------------------------------------------------
    # Write results
    # ------------------------------------------------------------------
    df.to_csv(output_path, index=False)
    print(f"\n✅ Finished – results saved to {output_path.resolve()}")


# ----------------------------------------------------------------------
# 3️⃣  CLI entry point
# ----------------------------------------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read prompts from a CSV, query an LLM, and write the responses back to CSV."
    )
    parser.add_argument(
        "input_csv",
        type=Path,
        help="Path to the CSV that contains a column with prompts (default column name: `prompt`).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Path for the output CSV. If omitted, `<input>_with_responses.csv` is created.",
    )
    parser.add_argument(
        "--prompt-col",
        default="prompt",
        help="Name of the column that holds the prompt text (default: `prompt`).",
    )
    parser.add_argument(
        "--response-col",
        default="response",
        help="Name of the column that will hold the model answer (default: `response`).",
    )
    parser.add_argument(
        "--model",
        default="gpt-3.5-turbo",
        help="OpenAI model name (e.g., gpt-3.5-turbo, gpt-4).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (0‑2).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=500,
        help="Maximum tokens for the model's answer.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="How many times to retry on rate‑limit / API errors.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Fixed pause (seconds) between consecutive API calls (useful for strict rate limits).",
    )
    return parser


def main() -> None:
    args = build_argparser().parse_args()

    # Resolve paths
    input_path = args.input_csv.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    output_path = (
        args.output
        if args.output
        else input_path.parent / f"{input_path.stem}_with_responses.csv"
    )
    output_path = output_path.expanduser().resolve()

    # Run the batch job
    process_csv(
        input_path=input_path,
        output_path=output_path,
        prompt_col=args.prompt_col,
        response_col=args.response_col,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_retries=args.max_retries,
        delay_between_calls=args.delay,
    )


if __name__ == "__main__":
    main()
