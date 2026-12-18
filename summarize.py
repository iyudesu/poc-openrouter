#!/usr/bin/env python3
"""Summarise a (fake) build log with an OpenRouter free model."""
import os
import sys
import time

from dotenv import load_dotenv

from openai import OpenAI, RateLimitError

load_dotenv()          # loads variables from .env into os.environ
key = os.environ.get("OPENROUTER_API_KEY")
if not key:
    sys.exit("OPENROUTER_API_KEY is not set")

MODEL = os.environ.get("MODEL", "openrouter/free")
FALLBACKS = [m for m in os.environ.get("FALLBACK_MODELS", "").split(",") if m]

client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key,
                timeout=60, max_retries=0)   # retries handled below

log_tail = sys.stdin.read()[-8000:]          # keep prompts small
prompt = ("You are a CI assistant. From this build log give: "
          "1) the failing step, 2) the most likely cause, 3) one next action. "
          "At most 5 lines.\n\n" + log_tail)

extra = {"models": FALLBACKS} if FALLBACKS else {}

for attempt in range(4):
    try:
        r = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=9999,
            extra_body=extra,
        )
        print(f"[model: {r.model}]")
        print(r.choices[0].message.content)
        break
    except RateLimitError:
        wait = 5 * 2 ** attempt
        print(f"429 rate limited, retrying in {wait}s", file=sys.stderr)
        time.sleep(wait)
else:
    sys.exit("Gave up. If the daily cap is used up, it resets at 07:00 Bangkok time.")
