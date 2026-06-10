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
BASE_URL   = "https://nebula.cs.vu.nl"          # Nebula server address
TOKEN      = os.getenv("NEBULA_API_TOKEN")   # set this env‑var beforehand
MODEL_NAME = "FAST.gpt-oss:120b"                   # any model that Nebula has loaded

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
