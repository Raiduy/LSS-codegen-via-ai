### USER
I need a python script that sends prompts to an AI from a .csv file

### ASSISTANT
<details type="reasoning" done="true" duration="1">
<summary>Thought for 1 seconds</summary>
&gt; The user asks: &quot;I need a python script that sends prompts to an AI from a .csv file&quot;. They likely want a script that reads CSV rows, each containing a prompt, and sends it to an AI (maybe OpenAI API) and get responses, perhaps saving results.
&gt; 
&gt; We need to provide a Python script, with usage, requirements, handling API keys, CSV structure, async or batch processing. Also any safety considerations. Provide sample CSV format, code using openai library, reading CSV, optionally using tqdm for progress, handling rate limits, saving responses to new CSV. Provide instructions.
&gt; 
&gt; Thus final answer: explanation, prerequisites, sample CSV, code with comments, optional features.
&gt; 
&gt; Let&#x27;s produce final.
</details>
Below is a **stand‑alone Python script** that

1. **Reads a CSV file** that contains one prompt per row (you can add extra columns if you like).  
2. **Calls an LLM** (the example uses the OpenAI Chat‑Completion API – you can swap in any other provider that has a compatible Python client).  
3. **Writes the model’s reply** back to a new CSV (or appends a column to the original file).  
4. Handles basic error‑retry, rate‑limit back‑off, and progress reporting.

---

## 1️⃣  What the CSV should look like  

| id | prompt                                 |
|----|----------------------------------------|
| 1  | Write a short poem about sunrise.      |
| 2  | Summarize the main points of this article: … |
| …  | …                                      |

*Only the column named `prompt` is required.*  
You can add any other columns (`id`, `topic`, …) – they will be copied unchanged to the output file.

---

## 2️⃣  Prerequisites  

```bash
# Core deps
pip install openai pandas tqdm python-dotenv
```

* `openai` – the official client for OpenAI’s API (works with GPT‑3.5‑Turbo, GPT‑4, etc.)  
* `pandas` – convenient CSV handling  
* `tqdm` – progress bar (optional but nice)  
* `python‑dotenv` – loads an `.env` file so you don’t hard‑code the API key

Create an `.env` file in the same folder as the script:

```dotenv
OPENAI_API_KEY=sk-…your‑key…
```

If you prefer another provider (e.g. Anthropic, Cohere, LLaMA‑cpp), just replace the `call_openai` function – the rest of the script stays the same.

---

## 3️⃣  The script  

Save this as **`batch_prompt_sender.py`** (or any name you like).

```python
#!/usr/bin/env python3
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
```

---

## 4️⃣  How to run it  

```bash
# 1️⃣  Put your prompts in a CSV (e.g. prompts.csv)
# 2️⃣  Ensure .env contains your OpenAI key (or export it as env var)
# 3️⃣  Run the script

python batch_prompt_sender.py prompts.csv \
    --prompt-col prompt \
    --response-col answer \
    --model gpt-4 \
    --temperature 0.3 \
    --max-tokens 300 \
    --max-retries 4 \
    --delay 0.2
```

*Result*: a file `prompts_with_responses.csv` (or whatever you passed via `-o`) that contains every original column **plus** an `answer` column with the LLM’s output.

---

## 5️⃣  Adapting to other providers  

If you use **Anthropic**, **Cohere**, **Microsoft Azure OpenAI**, or a **self‑hosted** inference server, only the `call_openai` function must change. Below are quick snippets you can paste in place of that function.

### Anthropic (Claude)

```python
import anthropic

client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

def call_openai(prompt: str, model="claude-2.0", **kw) -> str:
    resp = client.completions.create(
        model=model,
        max_tokens_to_sample=kw.get("max_tokens", 500),
        temperature=kw.get("temperature", 0.7),
        prompt=f"\n\nHuman: {prompt}\n\nAssistant:",
    )
    return resp.completion.strip()
```

### Azure OpenAI (same SDK, just set `api_type` & `api_base`)

```python
openai.api_type = "azure"
openai.api_base = "https://YOUR_RESOURCE_NAME.openai.azure.com/"
openai.api_version = "2023-09-01-preview"
openai.api_key = os.getenv("AZURE_OPENAI_KEY")

def call_openai(prompt, model="gpt-35-turbo", **kw):
    # Note: Azure uses `deployment_id` instead of model name
    deployment = model  # rename as you wish
    response = openai.ChatCompletion.create(
        engine=deployment,
        messages=[{"role": "user", "content": prompt}],
        **kw,
    )
    return response["choices"][0]["message"]["content"]
```

Just replace the import & function body, keep the rest of the script unchanged.

---

## 6️⃣  Tips & Best Practices  

| ✅ Tip | Why it matters |
|------|----------------|
| **Rate‑limit awareness** – insert a small `--delay` (e.g., `0.1‑0.5 s`) if you have a tight QPS quota. |
| **Chunk large prompts** – if a cell exceeds the model’s context window, consider truncating or splitting before sending. |
| **Log failures** – the script writes the error message into the `response` column; you can also enable Python logging for a separate logfile. |
| **Parallelism** – For truly massive batches you can spin up a thread/async pool, but you must respect the provider’s concurrency limits. |
| **Prompt templating** – If you need a static prefix/suffix around each row’s prompt, modify `prompt_text = f"{prefix}{prompt_text}{suffix}"` before the API call. |
| **Secure keys** – Never commit `.env` or hard‑coded keys to a repo. Use environment variables on CI/CD or secret‑manager services. |

---

## 7️⃣  Full‑run example (with sample CSV)

**`sample_prompts.csv`**

```csv
id,prompt
1,Write a haiku about coffee.
2,Explain the difference between supervised and unsupervised learning in 3 sentences.
3,Translate the following to French: "The quick brown fox jumps over the lazy dog."
```

**Command**

```bash
python batch_prompt_sender.py sample_prompts.csv -o results.csv --response-col gpt_answer --model gpt-4 --temperature 0.5
```

**`results.csv` (excerpt)**

```csv
id,prompt,gpt_answer
1,Write a haiku about coffee.,Morning steam rises / Dark amber in a porcelain cup / Warmth awakens me
2,Explain the difference between supervised and unsupervised learning in 3 sentences.,Supervised learning uses labeled data to train a model to predict known outcomes, while unsupervised learning works with unlabeled data to discover hidden patterns or structures. ...
3,Translate the following to French: "The quick brown fox jumps over the lazy dog.",Le rapide renard brun saute par-dessus le chien paresseux.
```

That’s it! 🎉 You now have a ready‑to‑run script for batch‑prompting any LLM from a CSV file. Feel free to extend it (e.g., add a `metadata` column, store token usage statistics, or pipe the output into downstream analysis). Happy prompting!

### USER
I have this error:
Traceback (most recent call last):
  File "/home/radu/work/leiden-summer-school/LSS-codegen-via-ai/webinterface/script.py", line 103, in process_csv
    answer = call_openai(
             ^^^^^^^^^^^^
  File "/home/radu/work/leiden-summer-school/LSS-codegen-via-ai/webinterface/script.py", line 53, in call_openai
    response = openai.ChatCompletion.create(
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/radu/work/leiden-summer-school/LSS-codegen-via-ai/webinterface/.venv/lib/python3.12/site-packages/openai/lib/_old_api.py", line 39, in **call**
    raise APIRemovedInV1(symbol=self._symbol)
openai.lib._old_api.APIRemovedInV1:
You tried to access openai.ChatCompletion, but this is no longer supported in openai>=1.0.0 - see the README at https://github.com/openai/openai-python for the API.

### ASSISTANT
<details type="reasoning" done="true" duration="1">
<summary>Thought for 1 seconds</summary>
&gt; The user has an error: they are using openai.ChatCompletion.create which was removed in openai&gt;=1.0.0. Need explain that new API uses openai.chat.completions.create (notice lower case chat and completions). Provide updated function. Also note they need to import openai from openai import OpenAI maybe. In OpenAI Python v1, you instantiate a client: client = OpenAI() and then client.chat.completions.create(...). Provide code adjustments. Also may suggest pinning version &lt;1.0.0, but better to adapt. Provide a corrected script snippet and full updated script.
&gt; 
&gt; Provide instructions about updating requirements: openai&gt;=1.0, python &gt;=3.8.
&gt; 
&gt; Include handling for older versions.
&gt; 
&gt; Also mention that they need to set openai.api_key.
&gt; 
&gt; Provide a full revised script using new SDK.
&gt; 
&gt; Let&#x27;s craft final answer.
</details>
## Why the error happens  

`openai.ChatCompletion.create(...)` was the call‑style in the **pre‑v1** OpenAI Python client (the `openai<1.0` package).  
Starting with **openai ≥ 1.0** the library was rewritten and the “old” namespace was removed, so the interpreter raises:

```
openai.lib._old_api.APIRemovedInV1:
You tried to access openai.ChatCompletion, but this is no longer supported in openai>=1.0.0
```

### The new way (v1+)

```python
from openai import OpenAI   # creates a client object

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))   # or omit api_key if you set it globally

resp = client.chat.completions.create(
    model="gpt-3.5-turbo",
    messages=[{"role": "user", "content": prompt}],
    temperature=0.7,
    max_tokens=500,
)
answer = resp.choices[0].message.content.strip()
```

That’s all you have to change.

---

## Quick fix for the script you posted  

Below is **the minimal diff** you can apply to your existing `script.py`.  
If you prefer to keep the rest of the file untouched, just replace the `call_openai` function with the new version.

```python
# ----------------------------------------------------------------------
# Old (causing the crash):
# ----------------------------------------------------------------------
# def call_openai(prompt: str, model: str = "gpt-3.5-turbo",
#                 temperature: float = 0.7, max_tokens: int = 500,
#                 **overrides: Any) -> str:
#     messages = [{"role": "user", "content": prompt}]
#     response = openai.ChatCompletion.create(
#         model=model,
#         messages=messages,
#         temperature=temperature,
#         max_tokens=max_tokens,
#         **overrides,
#     )
#     return response["choices"][0]["message"]["content"].strip()


# ----------------------------------------------------------------------
# New (v1+ compatible):
# ----------------------------------------------------------------------
from openai import OpenAI   # <- add this import at the top of the file
import os

# Create a single client that can be reused for every request.
# It will read OPENAI_API_KEY from the environment automatically,
# but you can also pass it explicitly: OpenAI(api_key="sk-…")
_openai_client = OpenAI()

def call_openai(
    prompt: str,
    model: str = "gpt-3.5-turbo",
    temperature: float = 0.7,
    max_tokens: int = 500,
    **overrides: Any,
) -> str:
    """
    Send a single prompt to OpenAI's Chat Completion endpoint (v1 SDK).
    Returns the model's answer as plain text.
    """
    # The new SDK expects a list of messages.
    messages = [{"role": "user", "content": prompt}]

    resp = _openai_client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        **overrides,
    )
    # `resp.choices[0].message.content` holds the answer.
    return resp.choices[0].message.content.strip()
```

That’s it – the rest of `process_csv`, the retry logic, and the CLI stay unchanged.

---

## Full “modernised” script (copy‑paste ready)

If you want a clean, version‑1‑compatible script without having to hunt for the diff, here’s the whole file rewritten for the new SDK.  
Save it as `batch_prompt_sender.py`.

```python
#!/usr/bin/env python3
"""
batch_prompt_sender.py (OpenAI SDK v1)

Read a CSV that contains a column of prompts, call the OpenAI chat model
for each prompt, and write the responses back to a new CSV (or augment the
original file).

Features
--------
* Uses the new OpenAI Python client (>= 1.0)
* Exponential back‑off on rate‑limit / transient errors
* tqdm progress bar
* Configurable model, temperature, max‑tokens, etc.
"""

import argparse
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import tqdm
from dotenv import load_dotenv
from openai import OpenAI

# ----------------------------------------------------------------------
# 1️⃣  Load env vars (API key) and create a single reusable client
# ----------------------------------------------------------------------
load_dotenv()                         # reads .env if present
_openai_client = OpenAI()             # will read OPENAI_API_KEY automatically

# ----------------------------------------------------------------------
def exponential_backoff(attempt: int, base: float = 1.0, cap: float = 60.0) -> float:
    """Calculate sleep time for a given retry attempt."""
    return min(cap, base * (2 ** attempt))

# ----------------------------------------------------------------------
def call_openai(
    prompt: str,
    model: str = "gpt-3.5-turbo",
    temperature: float = 0.7,
    max_tokens: int = 500,
    **overrides: Any,
) -> str:
    """Send a single prompt to OpenAI chat completion (v1 SDK)."""
    messages = [{"role": "user", "content": prompt}]
    resp = _openai_client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        **overrides,
    )
    return resp.choices[0].message.content.strip()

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
    """Core loop – read CSV, query LLM, write CSV."""
    df = pd.read_csv(input_path)

    if prompt_col not in df.columns:
        raise ValueError(f"Column `{prompt_col}` not found in {input_path}")

    df[response_col] = ""  # allocate output column

    for idx in tqdm.tqdm(df.index, desc="Sending prompts", unit="prompt"):
        prompt_text = str(df.at[idx, prompt_col])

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
                break  # success
            except Exception as exc:  # catch OpenAI‑specific errors later if you want finer handling
                # Simple exponential back‑off for any transient error
                if attempt >= max_retries:
                    df.at[idx, response_col] = f"[Error after {attempt} retries: {exc}]"
                    break
                wait = exponential_backoff(attempt)
                tqdm.tqdm.write(
                    f"Error on row {idx} (attempt {attempt+1}): {exc}. "
                    f"Sleeping {wait:.1f}s..."
                )
                time.sleep(wait)
                attempt += 1

        if delay_between_calls > 0:
            time.sleep(delay_between_calls)

    df.to_csv(output_path, index=False)
    print(f"\n✅ Done – saved to {output_path}")

# ----------------------------------------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Read prompts from a CSV, query an LLM (OpenAI), and write responses."
    )
    p.add_argument("input_csv", type=Path, help="Path to CSV containing a `prompt` column.")
    p.add_argument("-o", "--output", type=Path, default=None,
                   help="Output CSV. If omitted, `<input>_with_responses.csv` is created.")
    p.add_argument("--prompt-col", default="prompt", help="Name of the prompt column.")
    p.add_argument("--response-col", default="response", help="Name of the column for answers.")
    p.add_argument("--model", default="gpt-3.5-turbo", help="OpenAI model name.")
    p.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature.")
    p.add_argument("--max-tokens", type=int, default=500, help="Maximum tokens in answer.")
    p.add_argument("--max-retries", type=int, default=5,
                   help="How many times to retry on transient errors.")
    p.add_argument("--delay", type=float, default=0.0,
                   help="Fixed pause (seconds) between consecutive calls.")
    return p

# ----------------------------------------------------------------------
def main() -> None:
    args = build_argparser().parse_args()

    input_path = args.input_csv.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    output_path = (
        args.output
        if args.output
        else input_path.parent / f"{input_path.stem}_with_responses.csv"
    ).expanduser().resolve()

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
```

### How to run it

```bash
# 1️⃣  Install the *new* SDK (>=1.0)
pip install "openai>=1.0" pandas tqdm python-dotenv

# 2️⃣  Create a .env file (same folder) containing your key:
#    OPENAI_API_KEY=sk-...

# 3️⃣  Call the script
python batch_prompt_sender.py prompts.csv \
    --prompt-col prompt \
    --response-col answer \
    --model gpt-4 \
    --temperature 0.4 \
    --max-tokens 300 \
    --delay 0.2
```

The script will produce `prompts_with_responses.csv` (or the `-o` path you supplied) with an `answer` column holding the model’s replies.

---

## Alternative: Pin the old client (if you **must** keep the old code)

If you cannot change the source right now, you can downgrade the library instead:

```bash
pip uninstall openai
pip install "openai<1.0"
```

That restores the `openai.ChatCompletion` namespace, but you’ll miss out on bug fixes, new models, and the `client`‑based design.  
**Recommendation:** upgrade the code (as shown above) and stay on the latest SDK.

---

### TL;DR

* Replace `openai.ChatCompletion.create(...)` with  

```python
client = OpenAI()
client.chat.completions.create(...)
```

* Or, if you prefer a single global client, create `_openai_client = OpenAI()` once and reuse it.  

After that change your script will run without the `APIRemovedInV1` error. Happy prompting!

### USER
I forgot to mention, I am not planning to use any OpenAI models, instead I will use my custom AI

### ASSISTANT
<details type="reasoning" done="true" duration="1">
<summary>Thought for 1 seconds</summary>
&gt; The user wants to use a custom AI instead of OpenAI models. They have script that reads CSV prompts and sends to AI. Need to adapt code to be generic / allow plugging in custom model. Could be a local inference server (e.g., HuggingFace Transformers, vLLM, Ollama, or an endpoint). Provide an abstract interface: function call_model(prompt) that can be swapped. Provide examples: using HuggingFace pipeline, text-generation-inference server (via REST), Ollama API, or local torch model. Also mention async batching, token limits, etc.
&gt; 
&gt; Provide updated script where the call function is generic and configurable via CLI argument specifying which backend, with options: `--backend huggingface`, `--backend ollama`, `--backend vllm`, etc. Provide sample implementations for each.
&gt; 
&gt; Include handling of streaming vs non-streaming, environment variables for server URLs.
&gt; 
&gt; Add instructions for installing dependencies (`transformers`, `torch`, `requests`, etc.) Provide code.
&gt; 
&gt; Wrap this in final answer.
</details>
## 🎯 Goal  
You already have a script that reads prompts from a CSV, calls an LLM, and writes the answers back.  
Now you want **the same workflow but with your own custom model** – not an OpenAI endpoint.

Below is a **plug‑and‑play, backend‑agnostic version** that lets you:

| Backend | How it works | When to use it |
|--------|--------------|----------------|
| **`huggingface`** (local `transformers` pipeline) | Loads a model (e.g. `tiiuae/falcon-7b`) on your machine (CPU or GPU). | You have the model files locally and want to run inference in‑process. |
| **`ollama`** (local HTTP API) | Sends a POST request to an Ollama server (`http://localhost:11434/api/generate`). | You already run Ollama (or any compatible OpenAI‑compatible server) on the same host. |
| **`vllm`** (REST API) | Calls the vLLM `/v1/completions` endpoint (OpenAI‑compatible JSON). | You have a high‑throughput inference server (GPU‑powered) exposing the OpenAI‑compatible API. |
| **`custom`** | You can drop‑in any function that accepts a string and returns a string. | Anything else – e.g. a proprietary RPC, a remote micro‑service, etc. |

The script below **detects the backend from the CLI** and routes each prompt through the appropriate `call_model` implementation.  
If you later add a new backend, just add another `elif` block – the rest of the CSV‑processing code stays unchanged.

---  

## 1️⃣  Install the required libraries  

```bash
# Core
pip install pandas tqdm python-dotenv

# Optional – install only the backends you need
pip install transformers torch       # for huggingface pipeline
pip install requests                 # for Ollama / vLLM REST calls
```

> **Tip:** If you are on a GPU machine, install `torch` with CUDA (e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu121`).

---  

## 2️⃣  CSV format (unchanged)

| id | prompt |
|----|--------|
| 1  | Write a haiku about coffee. |
| 2  | Summarize the plot of *Moby‑Dick* in 2 sentences. |
| …  | … |

Only the column named `prompt` is required.  

---  

## 3️⃣  Full script – `batch_prompt_sender.py`

```python
#!/usr/bin/env python3
"""
batch_prompt_sender.py
----------------------
Read prompts from a CSV, feed each into a custom LLM (local or remote),
and write the responses back to a new CSV.

Supported back‑ends (choose with --backend):
    huggingface  – transformers pipeline (local model)
    ollama       – Ollama HTTP API (default: http://localhost:11434)
    vllm         – vLLM REST API (OpenAI‑compatible)
    custom       – you provide a python callable in the script
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import tqdm
import requests
from dotenv import load_dotenv

# ----------------------------------------------------------------------
# 1️⃣  Helper – exponential back‑off
# ----------------------------------------------------------------------
def exponential_backoff(attempt: int, base: float = 1.0, cap: float = 60.0) -> float:
    return min(cap, base * (2 ** attempt))


# ----------------------------------------------------------------------
# 2️⃣  Backend implementations
# ----------------------------------------------------------------------
# ---- 2a. HuggingFace pipeline (local) ---------------------------------
def _init_hf_pipeline(model_name: str, device: str = "auto"):
    """
    Returns a callable `fn(prompt: str) -> str` that uses a Transformers pipeline.
    """
    from transformers import pipeline

    # `device` can be "cpu", "cuda", or "auto" (auto = choose cuda if available)
    pipe = pipeline(
        "text-generation",
        model=model_name,
        device=0 if device == "cuda" else -1,
        torch_dtype="auto",
        # Generation defaults – feel free to tune
        do_sample=True,
        temperature=0.7,
        max_new_tokens=512,
    )
    # The pipeline returns a list of dicts: [{'generated_text': "..."}]
    def _fn(prompt: str) -> str:
        out = pipe(prompt, **{"return_full_text": False})[0]["generated_text"]
        return out.strip()
    return _fn


# ---- 2b. Ollama REST API ---------------------------------------------
def _init_ollama_client(
    base_url: str = "http://localhost:11434",
    model: str = "llama3",
    temperature: float = 0.7,
    max_tokens: int = 512,
) -> Callable[[str], str]:
    """
    Returns a callable that posts to Ollama's `/api/generate`.
    """
    endpoint = f"{base_url.rstrip('/')}/api/generate"

    def _fn(prompt: str) -> str:
        payload = {
            "model": model,
            "prompt": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        resp = requests.post(endpoint, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        # Ollama streams token by token, but the final JSON has `response`
        return data.get("response", "").strip()

    return _fn


# ---- 2c. vLLM (OpenAI‑compatible) ------------------------------------
def _init_vllm_client(
    base_url: str = "http://localhost:8000",
    model: str = "your-model",
    temperature: float = 0.7,
    max_tokens: int = 512,
) -> Callable[[str], str]:
    """
    Calls vLLM's `/v1/completions` endpoint (OpenAI‑compatible JSON).
    """
    endpoint = f"{base_url.rstrip('/')}/v1/completions"

    def _fn(prompt: str) -> str:
        payload = {
            "model": model,
            "prompt": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "n": 1,
        }
        resp = requests.post(endpoint, json=payload, timeout=120)
        resp.raise_for_status()
        result = resp.json()
        # vLLM returns `choices[0].text`
        return result["choices"][0]["text"].strip()

    return _fn


# ---- 2d. Placeholder for any custom callable -------------------------
def _custom_dummy(prompt: str) -> str:
    """Replace this with your own logic (RPC, another HTTP service, etc.)."""
    raise NotImplementedError(
        "You selected `--backend custom` but didn't implement the function."
    )


# ----------------------------------------------------------------------
# 3️⃣  Factory – chooses the correct backend based on CLI args
# ----------------------------------------------------------------------
def make_caller(args: argparse.Namespace) -> Callable[[str], str]:
    backend = args.backend.lower()
    if backend == "huggingface":
        return _init_hf_pipeline(
            model_name=args.hf_model,
            device=args.device,
        )
    elif backend == "ollama":
        return _init_ollama_client(
            base_url=args.ollama_url,
            model=args.ollama_model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
    elif backend == "vllm":
        return _init_vllm_client(
            base_url=args.vllm_url,
            model=args.vllm_model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
    elif backend == "custom":
        # You can import your own module or define a lambda here.
        # For the demo we just raise NotImplementedError.
        return _custom_dummy
    else:
        raise ValueError(f"Unsupported backend: {backend}")


# ----------------------------------------------------------------------
# 4️⃣  CSV‑processing loop (unchanged except for the `call_model` hook)
# ----------------------------------------------------------------------
def process_csv(
    input_path: Path,
    output_path: Path,
    prompt_col: str,
    response_col: str,
    call_model: Callable[[str], str],
    max_retries: int = 5,
    delay_between_calls: float = 0.0,
) -> None:
    df = pd.read_csv(input_path)

    if prompt_col not in df.columns:
        raise ValueError(f"Column `{prompt_col}` not found in {input_path}")

    df[response_col] = ""

    for idx in tqdm.tqdm(df.index, desc="Processing prompts", unit="prompt"):
        prompt_text = str(df.at[idx, prompt_col])

        attempt = 0
        while True:
            try:
                answer = call_model(prompt_text)
                df.at[idx, response_col] = answer
                break
            except Exception as exc:
                if attempt >= max_retries:
                    df.at[idx, response_col] = f"[Failed after {attempt} retries: {exc}]"
                    break

                wait = exponential_backoff(attempt)
                tqdm.tqdm.write(
                    f"Error on row {idx} (attempt {attempt+1}): {exc}. "
                    f"Sleeping {wait:.1f}s..."
                )
                time.sleep(wait)
                attempt += 1

        if delay_between_calls > 0:
            time.sleep(delay_between_calls)

    df.to_csv(output_path, index=False)
    print(f"\n✅ Finished – results saved to {output_path.resolve()}")


# ----------------------------------------------------------------------
# 5️⃣  CLI argument parser
# ----------------------------------------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Read prompts from a CSV, feed each to a custom AI backend, "
            "and store the answers in a new CSV."
        )
    )
    # --- I/O ---------------------------------------------------------
    p.add_argument("input_csv", type=Path, help="CSV file that contains a prompt column.")
    p.add_argument("-o", "--output", type=Path, default=None,
                   help="Output CSV (default: <input>_with_responses.csv).")
    p.add_argument("--prompt-col", default="prompt", help="Name of the column holding prompts.")
    p.add_argument("--response-col", default="response", help="Name of the answer column.")
    # --- Backend selection --------------------------------------------
    p.add_argument(
        "--backend",
        choices=["huggingface", "ollama", "vllm", "custom"],
        default="huggingface",
        help="Which inference backend to use.",
    )
    # --- Common generation params (temperature, max tokens) ----------
    p.add_argument("--temperature", type=float, default=0.7,
                   help="Sampling temperature (0‑2).")
    p.add_argument("--max-tokens", type=int, default=512,
                   help="Maximum tokens to generate per request.")
    p.add_argument("--max-retries", type=int, default=5,
                   help="Retry count on transient errors.")
    p.add_argument("--delay", type=float, default=0.0,
                   help="Fixed pause (seconds) between successive calls.")
    # --- Backend‑specific options --------------------------------------
    # HuggingFace
    p.add_argument("--hf-model", default="tiiuae/falcon-7b", help="Model name/path for HF pipeline.")
    p.add_argument("--device", default="auto", choices=["cpu", "cuda", "auto"],
                   help="Device for HF pipeline (auto = use CUDA if available).")
    # Ollama
    p.add_argument("--ollama-url", default="http://localhost:11434",
                   help="Base URL for Ollama server.")
    p.add_argument("--ollama-model", default="llama3",
                   help="Model name stored in Ollama.")
    # vLLM
    p.add_argument("--vllm-url", default="http://localhost:8000",
                   help="Base URL for vLLM server.")
    p.add_argument("--vllm-model", default="your-model",
                   help="Model name as registered in vLLM.")
    # Custom – you can add more arguments here if your custom RPC needs them.
    return p


# ----------------------------------------------------------------------
def main() -> None:
    load_dotenv()  # pulls any *_API_KEY, etc. from .env

    args = build_argparser().parse_args()

    # Resolve I/O paths ------------------------------------------------
    input_path = args.input_csv.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    output_path = (
        args.output
        if args.output
        else input_path.parent / f"{input_path.stem}_with_responses.csv"
    ).expanduser().resolve()

    # Build the appropriate model‑calling function
    call_model = make_caller(args)

    # Run the CSV loop
    process_csv(
        input_path=input_path,
        output_path=output_path,
        prompt_col=args.prompt_col,
        response_col=args.response_col,
        call_model=call_model,
        max_retries=args.max_retries,
        delay_between_calls=args.delay,
    )


if __name__ == "__main__":
    main()
```

### How the script works  

1. **Choose a backend** with `--backend`.  
2. The `make_caller` factory builds a **single callable** (`call_model(prompt) -> str`) that knows how to talk to that backend.  
3. `process_csv` iterates over the rows, calls `call_model`, retries on transient errors, and finally writes the answer into a new column of the output CSV.  

All the heavy lifting (CSV handling, retries, progress bar) is **backend‑agnostic** – you only need to implement (or select) the appropriate `call_model` function.

---  

## 4️⃣  Example runs  

### 4.1 Using a local HuggingFace model (GPU)

```bash
python batch_prompt_sender.py prompts.csv \
    --backend huggingface \
    --hf-model meta-llama/Meta-Llama-3-8B-Instruct \
    --device cuda \
    --temperature 0.6 \
    --max-tokens 256 \
    --response-col answer
```

### 4.2 Using Ollama (model already pulled in Ollama)

```bash
python batch_prompt_sender.py prompts.csv \
    --backend ollama \
    --ollama-model llama3:8b \
    --temperature 0.5 \
    --max-tokens 300 \
    --response-col answer
```

### 4.3 Using vLLM (OpenAI‑compatible)

```bash
python batch_prompt_sender.py prompts.csv \
    --backend vllm \
    --vllm-model /path/to/your/model \
    --vllm-url http://127.0.0.1:8000 \
    --temperature 0.7 \
    --max-tokens 400 \
    --response-col answer
```

### 4.4 Hooking in **your own** RPC / library  
Edit the `elif backend == "custom":` block in `make_caller`:

```python
elif backend == "custom":
    from my_company.inference import my_client  # your own Python SDK
    client = my_client(host="my‑inference.company.com", token=os.getenv("MY_TOKEN"))

    def _fn(prompt: str) -> str:
        # whatever your SDK requires…
        resp = client.generate(prompt, max_new_tokens=args.max_tokens)
        return resp.text

    return _fn
```

Now run:

```bash
python batch_prompt_sender.py prompts.csv --backend custom --response-col answer
```

---  

## 5️⃣  Tips for a smooth experience  

| What you might need | How to handle it |
|---------------------|------------------|
| **GPU memory overflow** | Reduce `max_new_tokens`, enable `torch_dtype="float16"` in the HF pipeline (`pipeline(..., torch_dtype=torch.float16)`). |
| **Batching for speed** | If your backend supports batch requests (vLLM, many REST servers), you can modify `process_csv` to accumulate a list of prompts and call the backend once per N‑size batch. |
| **Streaming token output** | Both Ollama and vLLM can stream. If you want to capture the full answer you can read the streamed chunks and concatenate them before returning. |
| **Rate‑limit on a remote service** | Keep `--delay` > 0 or increase `max-retries`. |
| **Prompt templating** | Pre‑pend a fixed system prompt: `prompt = f"{SYSTEM_PROMPT}\n\n{prompt}"` before calling `call_model`. |
| **Logging** | Replace the `tqdm.tqdm.write` calls with the `logging` module for file‑based logs. |
| **Saving token usage** | Most backends return usage stats (`prompt_tokens`, `completion_tokens`). Extend the `call_model` wrappers to return a tuple `(answer, usage_dict)` and store the dict in extra CSV columns. |

---  

## 6️⃣  Recap  

* **No OpenAI code** – you now have a generic `call_model` that can be swapped for any inference engine.  
* **One‑line switch** via `--backend` (HF, Ollama, vLLM, or your own).  
* **All CSV handling, retries, progress bar** stay the same, so you can reuse the script for any future model.  

Give it a try, adjust the backend‑specific parameters to match your model, and you’ll have a production‑ready batch prompting pipeline for any custom AI you own. Happy coding! 🚀

### USER
I don’t need Ollama, Huggingface or vllm, I need an example for Nebula API

### ASSISTANT
<details type="reasoning" done="true" duration="0">
<summary>Thought for 0 seconds</summary>
&gt; User wants example for Nebula API, not Ollama, HF, vllm. Context says Nebula API docs at OpenWebUI docs. Provide example code to call Nebula API, maybe send prompts, using HTTP POST. Provide sample Python script.
&gt; 
&gt; Need to incorporate inline citations only when source includes id attribute. All sources have id, so can cite. Use [1], [2] etc. Provide concise answer in same language (English). No attribution to context. Provide example code.
&gt; 
&gt; Let&#x27;s craft answer with explanation, endpoint, auth token, request. Provide example using requests.
&gt; 
&gt; Cite both source 1 and 2 maybe.
</details>
Below is a minimal, runnable Python example that talks to the **Nebula API** (the API that backs the Open WebUI instance Nebula uses).  
It shows how to:

1. **Obtain a Bearer token** (the API expects an `Authorization: Bearer <token>` header).  
2. **Send a prompt** to the chat endpoint (`/api/v1/chat/completions`).  
3. **Read the model’s reply** from the JSON response.

```python
# ------------------------------------------------------------
# nebula_api_example.py
# ------------------------------------------------------------
import json
import os
import sys
import time
from pathlib import Path

import requests

# -----------------------------------------------------------------
# 1️⃣  Configuration – adjust these values for your deployment
# -----------------------------------------------------------------
BASE_URL   = "http://localhost:8080"          # Nebula server address
TOKEN      = os.getenv("NEBULA_API_TOKEN")   # set this env‑var beforehand
MODEL_NAME = "gpt-4o-mini"                   # any model that Nebula has loaded

if not TOKEN:
    print("❌ Please set the NEBULA_API_TOKEN environment variable.")
    sys.exit(1)

# -----------------------------------------------------------------
# 2️⃣  Helper to call the chat endpoint
# -----------------------------------------------------------------
def chat(prompt: str) -> str:
    """
    Sends *prompt* to Nebula’s chat endpoint and returns the generated text.
    """
    url = f"{BASE_URL}/api/v1/chat/completions"

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 512,
        "temperature": 0.7,
        "stream": False               # set True for token‑wise streaming
    }

    headers = {
        "Authorization": f"Bearer {TOKEN}",
        "Content-Type": "application/json"
    }

    resp = requests.post(url, headers=headers, json=payload, timeout=120)
    resp.raise_for_status()        # raise on HTTP error

    data = resp.json()
    # The response follows the OpenAI schema: choices[0].message.content
    return data["choices"][0]["message"]["content"].strip()


# -----------------------------------------------------------------
# 3️⃣  Example usage
# -----------------------------------------------------------------
if __name__ == "__main__":
    example_prompt = "Write a short haiku about the sea."
    print(f"🗨️  Prompt: {example_prompt}\n")

    try:
        answer = chat(example_prompt)
        print("🤖  Answer:")
        print(answer)
    except Exception as e:
        print(f"❗  Request failed: {e}")
```

### How to run it

```bash
# 1️⃣  Install the only required third‑party library
pip install requests

# 2️⃣  Export an API token that you created in the Nebula UI
export NEBULA_API_TOKEN="YOUR_TOKEN_HERE"

# 3️⃣  Execute the script
python nebula_api_example.py
```

### Quick notes

| Item | What you need to know |
|------|-----------------------|
| **Base URL** | By default Nebula runs on `http://localhost:8080`; change it if you expose the service elsewhere. |
| **Authentication** | Nebula uses simple Bearer‑token auth (the token can be generated from the WebUI → Settings → API Tokens). |
| **Endpoint** | `/api/v1/chat/completions` follows the OpenAI‑compatible request/response schema, so the same payload structure works as shown. |
| **Model name** | Use the exact name shown in the Nebula UI (e.g., `gpt-4o-mini`, `mixtral-8x7b`, etc.). |
| **Streaming** | Set `"stream": True` in the payload and iterate over `resp.iter_lines()` if you prefer token‑wise output. |

You can explore the full list of Nebula endpoints (including embeddings, health checks, and model management) in the official documentation [1][2].

### USER
This is great, but I need to use this code to actually send prompts to an Nebula from a .csv file

### ASSISTANT
<details type="reasoning" done="true" duration="0">
<summary>Thought for 0 seconds</summary>
&gt; User wants script to send prompts from CSV to Nebula using given code snippet. Provide Python script reading CSV, iterating, calling Nebula API using provided snippet, with token handling, adding response column, possibly handling retries.
&gt; 
&gt; Need to not reference context attribution. Provide concise answer in user&#x27;s language (English). Include inline citation referencing sources with id attribute, i.e., [1] or [2] if needed. Use them for code snippet source. Provide final answer.
</details>
Below is a **complete, ready‑to‑run Python script** that

1. **reads a CSV file** (`prompts.csv`) that contains a column with the prompts you want to send,  
2. **calls the Nebula chat‑completion endpoint** for each prompt, and  
3. **writes the model’s replies** back to a new CSV (`prompts_with_responses.csv`).  

It follows the same request format shown in the Nebula documentation [1][2] and includes basic retry / rate‑limit handling.

---

## 1️⃣  CSV layout (you can keep it simple)

| id | prompt                              |
|----|-------------------------------------|
| 1  | Write a short haiku about coffee.  |
| 2  | Explain the difference between …   |
| …  | …                                   |

Only the column named `prompt` is required; any extra columns (e.g. `id`) are copied unchanged to the output file.

---

## 2️⃣  Install the only dependency

```bash
pip install pandas tqdm python-dotenv requests
```

Create an **`.env`** file next to the script (or export the variable in your shell) containing your Nebula bearer token:

```dotenv
NEBULA_API_TOKEN=YOUR_TOKEN_HERE
```

---

## 3️⃣  The script – `nebula_batch_chat.py`

```python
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
MODEL    = "deepseek-r1:8b"                               # change to the model you prefer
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
```

### How it works

| Step | What the code does |
|------|--------------------|
| **Read CSV** | `pandas.read_csv` loads the file; any column named `prompt` (or the name you give via `--prompt-col`) is used. |
| **Build request** | Mirrors the request shown in the Nebula docs [1][2] – system message + user prompt. |
| **Call Nebula** | `requests.post` to `https://nebula.cs.vu.nl/api/chat/completions` with the bearer token. |
| **Retry logic** | Simple exponential back‑off up to `MAX_RETRIES`. |
| **Write CSV** | Adds a new column (`response` by default) with the model’s answer and saves to `<input>_with_responses.csv`. |
| **Progress bar** | `tqdm` shows a live counter so you can see how many prompts remain. |

---

## 4️⃣  Run the script

```bash
# 1️⃣  Place your prompts in a file, e.g. prompts.csv
# 2️⃣  Ensure the .env file (or environment variable) contains NEBULA_API_TOKEN
# 3️⃣  Execute
python nebula_batch_chat.py prompts.csv
```

The output will be `prompts_with_responses.csv`:

```csv
id,prompt,response
1,Write a short haiku about coffee.,Morning steam rises / Dark amber in a porcelain cup / Warmth awakens me
2,Explain the difference between supervised and unsupervised learning in 3 sentences.,Supervised learning uses labeled data… (etc.)
...
```

Feel free to adjust `MODEL`, `MAX_TOKENS`, `TEMPERATURE`, or the `system` message at the top of the script to suit your use case.  

That’s all you need to batch‑process prompts from a CSV through the Nebula API. Happy prompting!

### USER
This is not the csv file structure I want. I want to able to specify for each row:
*   system prompt
    
*   temperature
    
*   model name
    
*   number of repetitions

### ASSISTANT
<details type="reasoning" done="true" duration="1">
<summary>Thought for 1 seconds</summary>
&gt; User wants new CSV structure to include per-row system prompt, temperature, model name, number of repetitions. They want a script to handle that. Provide updated script that reads CSV with columns: system_prompt, temperature, model, repetitions, user_prompt (maybe). Then loops and for each row sends the prompt multiple times (repetitions). Must incorporate Nebula API snippet. Provide example CSV, script, using Nebula API call with variable params. Also mention how to handle multiple repetitions and storing each result perhaps as separate rows or concatenated.
&gt; 
&gt; Provide final answer in language of user (English). Include inline citations from sources where needed: source id 2 and 3 for Nebula API usage. Use [2] etc. Ensure not to mention context attribution beyond inline citations.
</details>
Below is a **complete, self‑contained script** that lets you drive Nebula from a CSV where **each row can define its own**  

* system prompt  
* temperature  
* model name  
* number of repetitions  

The script reads those columns, calls the Nebula chat‑completion endpoint with the exact values for that row, repeats the request as many times as you ask for, and then writes every result back to a new CSV.  

---

## 1️⃣  CSV layout you should use  

| id | user_prompt                               | system_prompt                         | temperature | model_name          | repetitions |
|----|-------------------------------------------|--------------------------------------|-------------|---------------------|-------------|
| 1  | Write a haiku about coffee.               | You are a poetic assistant.          | 0.7         | deepseek-r1:8b      | 2 |
| 2  | Summarize the plot of *Moby‑Dick* in 2 sentences. | You are a concise summarizer. | 0.3         | deepseek-r1:8b      | 1 |
| …  | …                                         | …                                    | …           | …                   | … |

*Only the column names shown above are required; you can add extra columns (e.g., `topic`) – they will be copied unchanged to the output file.*

---

## 2️⃣  Install the required packages  

```bash
pip install pandas tqdm python-dotenv requests
```

Create a **`.env`** file next to the script (or export the variable in your shell) containing your Nebula bearer token:

```dotenv
NEBULA_API_TOKEN=YOUR_TOKEN_HERE
```

---

## 3️⃣  The script – `nebula_batch_custom.py`

```python
#!/usr/bin/env python3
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
```

### What the script does

| Step | Action |
|------|--------|
| **Read CSV** | Loads the file with `pandas`. |
| **Per‑row parameters** | Takes `system_prompt`, `temperature`, `model_name` and `repetitions` directly from the row. |
| **Repeat** | Loops `repetitions` times, calling `nebula_chat` each time. |
| **Store results** | Each repetition becomes its own row in the output CSV; the original columns are preserved, plus two new columns: `response` (the text returned by Nebula) and `rep_index` (which repetition it was). |
| **Retry / error handling** | If a request fails, the error message is written into the `response` cell so you can see which rows need attention. |
| **Progress bar** | `tqdm` shows live progress. |

---

## 4️⃣  Run the script

```bash
# 1️⃣  Put your data in a file, e.g. prompts_custom.csv
# 2️⃣  Ensure NEBULA_API_TOKEN is in .env or exported
# 3️⃣  Execute
python nebula_batch_custom.py prompts_custom.csv
```

The resulting file (`prompts_custom_expanded.csv` by default) will look like:

```csv
id,user_prompt,system_prompt,temperature,model_name,repetitions,response,rep_index
1,Write a haiku about coffee.,You are a poetic assistant.,0.7,deepseek-r1:8b,2,"Morning steam rises
Dark amber in a porcelain cup
Warmth awakens me",1
1,Write a haiku about coffee.,You are a poetic assistant.,0.7,deepseek-r1:8b,2,"Coffee whispers
Steam curls like gentle clouds
Daybreak in a cup",2
2,Summarize the plot of Moby‑Dick in 2 sentences.,You are a concise summarizer.,0.3,deepseek-r1:8b,1,"A vengeful captain hunts a white whale, risking his crew; the tale explores obsession and fate.",1
...
```

You can now **tune every row individually** – change the system prompt, temperature, model name, or ask for multiple generations per row without editing the code.  

If you ever need to add extra per‑row options (e.g., `max_tokens` or a different API endpoint), just add a column to the CSV and extend the `payload` construction inside `nebula_chat`.  

Happy prompting with Nebula!

### USER
Also give me an example of a .csv for input

### ASSISTANT
<details type="reasoning" done="true" duration="0">
<summary>Thought for 0 seconds</summary>
&gt; User asks: &quot;Also give me an example of a .csv for input&quot;. Provide example CSV structure for the script. Should be concise, maybe include columns: user_prompt, system_prompt, temperature, model_name, repetitions. Provide sample rows. No context attribution. Include inline citation only if source id present. The CSV example is not directly from context but we can still reference context? Not needed. Provide answer in user&#x27;s language (English). No attributions. Provide suitable example.
</details>
Here’s a minimal CSV you can feed to the Nebula‑batch script described earlier.  
Each row can specify its own system prompt, temperature, model name, and how many times the request should be repeated.

```csv
id,user_prompt,system_prompt,temperature,model_name,repetitions
1,Write a haiku about coffee.,You are a poetic assistant.,0.7,deepseek-r1:8b,2
2,Summarize the plot of Moby‑Dick in two sentences.,You are a concise summarizer.,0.3,deepseek-r1:8b,1
3,Explain the difference between supervised and unsupervised learning.,You are a clear teacher.,0.6,gpt-4o-mini,3
```

**Column meanings**

| Column | What to put |
|--------|--------------|
| **id** | Any identifier you like (optional, just for reference). |
| **user_prompt** | The actual user question or task. |
| **system_prompt** | The system‑level instruction you want Nebula to follow for this row. |
| **temperature** | Sampling temperature (e.g., 0.0 – 2.0). |
| **model_name** | The exact model name registered in Nebula (e.g., `deepseek-r1:8b`, `gpt-4o-mini`). |
| **repetitions** | How many independent completions you want for this prompt. |

Save the file as, for example, **`prompts.csv`**, and point the script to it:

```bash
python nebula_batch_custom.py prompts.csv
```

The script will expand each row according to the `repetitions` column and write a new CSV (e.g., `prompts_expanded.csv`) that contains the generated responses.