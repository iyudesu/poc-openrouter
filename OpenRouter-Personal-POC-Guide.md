# OpenRouter personal POC guide

**Scope:** personal account, your own laptop or local Kubernetes, free models or a few dollars of credit. No Freshket data, no Freshket systems, no company keys.
**As of:** 18 Dec 2026 · **Companion doc:** `OpenRouter-Freshket-Environment-Guide.md`

---

## 1. Ground rules

- **Personal only.** Use a personal account and e-mail. Don't bill it to Freshket or connect it to Freshket repos, clusters or Slack.
- **Safe input only.** Send public text or data you made up. Never paste real Freshket logs, plan output, configs, keys or customer data, even "just to test". The restricted-data rule in the AI-Assisted SDLC Policy covers any prompt.
- **Results are for learning.** If a POC should become a Freshket tool, take it through the approval steps in the Freshket guide.

## 2. Free tier at a glance

| Item | Value |
|---|---|
| Free models | Model slugs ending in `:free`. `openrouter/free` picks one at random that supports your request's features. |
| Rate limit | 20 requests per minute |
| Daily limit | 50 requests per day. Rises to 1,000 per day once the account has bought at least US$10 of credits in total. |
| Daily reset | Counted per UTC day, so it resets at 07:00 Bangkok time |
| Negative balance | Blocks free models too |
| Data | As of Oct 2026, 9 of 19 free models ran on hosts whose policy allows training on prompts |
| Reliability | Each free model has one host and no fallback. Free models come and go within months. |
| Quota check | `GET /api/v1/key` returns `free_model_daily_requests` (used, limit, remaining) |

**Optional US$10 top-up:** the card fee is 5.5% with a US$0.80 minimum, so about US$10.80 in total. It raises the free cap to 1,000 requests a day and lets you try cheap paid models with ZDR routing.

## 3. Setup (about 10 minutes)

1. Sign up at openrouter.ai with a personal e-mail.
2. **Settings → Privacy:** turn **off** training for free models, and for paid models too. Fewer free models will be available. That is the trade-off.
3. **Settings → Keys:** create a key named `poc-local` with a credit limit (US$0 for free models only, or a few dollars).
4. Keep the key out of git:

    ```bash
    mkdir -p ~/poc/openrouter && cd ~/poc/openrouter
    echo 'export OPENROUTER_API_KEY="sk-or-v1-..."' > .envrc   # direnv
    echo '.envrc' >> .gitignore
    direnv allow
    ```

    For local Kubernetes:

    ```bash
    kubectl -n dojo-apps create secret generic openrouter \
      --from-literal=OPENROUTER_API_KEY="$OPENROUTER_API_KEY"
    ```

5. Check the key and today's quota (look for `free_model_daily_requests`):

    ```bash
    curl -s https://openrouter.ai/api/v1/key \
      -H "Authorization: Bearer $OPENROUTER_API_KEY" | jq .
    ```

6. List the free models, their context length and supported parameters:

    ```bash
    curl -s https://openrouter.ai/api/v1/models \
      | jq -r '.data[] | select(.id | endswith(":free"))
               | "\(.id)\t\(.context_length)\t\(.supported_parameters | join(","))"'
    ```

## 4. First request

```bash
curl -s https://openrouter.ai/api/v1/chat/completions \
  -H "Authorization: Bearer $OPENROUTER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
        "model": "openrouter/free",
        "messages": [{"role": "user",
                      "content": "Explain a Kubernetes CrashLoopBackOff in 3 lines."}],
        "max_tokens": 500
      }' | jq -r '.model, .choices[0].message.content'
```

The first line printed shows which free model answered.

## 5. POC ideas (easiest first)

| # | POC | What you learn | Input |
|---|---|---|---|
| 1 | **Release-notes digest.** `gh api` pulls the latest releases of kubernetes, karpenter and argo-cd; the model writes a 5-line "what matters for us" summary. | Prompt design, output format, token size | Public |
| 2 | **Build-log summariser** (script in section 6) | The CI use case end to end, before any real logs are involved | Fake logs |
| 3 | **Alert summary on local k8s.** Grafana alerting in your local LGTM stack sends a webhook to a small FastAPI service in `dojo-apps`, which summarises it and logs or posts the result. | Webhook handling, latency, failure modes inside a cluster | Demo-app alerts |
| 4 | **n8n workflow.** Use n8n's OpenRouter chat model node (or its OpenAI credential with the OpenRouter base URL) with a free model. | Swapping n8n from OpenAI to OpenRouter | Public or fake |
| 5 | **Resilience drill.** Go past 20 requests a minute on purpose, read the 429 and its `X-RateLimit-*` headers, then test `models` fallback and client timeouts. | Error handling you will need in production | Any |
| 6 | **Model comparison.** Run the same 5 prompts on 3–4 free models and record quality, latency and failures in a table. | Which model family to propose later | Public or fake |

## 6. Sample script: build-log summariser

`summarize.py`:

```python
#!/usr/bin/env python3
"""Summarise a (fake) build log with an OpenRouter free model."""
import os
import sys
import time

from openai import OpenAI, RateLimitError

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
            max_tokens=300,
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
```

`samples/fake-helm-failure.log`:

```text
[Pipeline] stage (Deploy)
+ helm upgrade --install demo-api ./chart -n demo --wait --timeout 5m
Release "demo-api" does not exist. Installing it now.
Error: INSTALLATION FAILED: context deadline exceeded
+ kubectl -n demo get pods
NAME                        READY   STATUS             RESTARTS   AGE
demo-api-6f9c7d8b5c-x2k4q   0/1     ImagePullBackOff   0          5m
```

Run it:

```bash
pip3 install openai
cat samples/fake-helm-failure.log | python3 summarize.py
MODEL="<a :free slug>" FALLBACK_MODELS="<slug2>,<slug3>" python3 summarize.py < samples/fake-helm-failure.log
```

## 7. What to record

Write these down so the POC can feed an approval request later (section 8 of the Freshket guide):

- Which models gave usable answers, and which failed or refused
- Tokens per request (the `usage` field in each response) and latency
- How often you got 429s or provider errors
- Estimated monthly cost on a paid model at Freshket volume: requests per day × tokens per request × price per token × 30
- The redaction rules a real version would need

## 8. Gotchas

- **429 from the daily cap.** Retrying won't help until the cap resets at 07:00 Bangkok time.
- **Missing features.** Free models often lack tool calling or a long context. Check `supported_parameters` and `context_length` (setup step 6).
- **Stale OpenAI key.** An old `OPENAI_API_KEY` in your environment can be sent instead of the OpenRouter key, giving 401. The script checks for this.
- **Committed keys.** OpenRouter keys start with `sk-or-v1-`. Add a gitleaks pre-commit hook to POC repos.
- **Anthropic-style clients** (Claude Code) use the base URL `https://openrouter.ai/api`, without `/v1`. An agent task makes many calls, so 50 a day runs out fast. Using it for Freshket work also needs approval.

## Sources

- [OpenRouter: API rate limits](https://openrouter.ai/docs/api-reference/limits)
- [OpenRouter: Pricing (plans, free-model limits)](https://openrouter.ai/pricing)
- [OpenRouter: Simplifying our platform fee (5.5%, US$0.80 minimum)](https://openrouter.ai/blog/announcements/simplifying-our-platform-fee/)
- [OpenRouter: Privacy and logging (separate free/paid training settings)](https://openrouter.ai/docs/guides/features/privacy-and-logging)
- [OpenRouter: Quickstart](https://openrouter.ai/docs/quickstart)
- [OpenRouter: OpenAI SDK compatibility](https://openrouter.ai/docs/guides/features/compatibility)
- [OpenRouter: API overview (Anthropic SDK / Claude Code base URL)](https://openrouter.ai/docs/overview)
- [OpenRouter: Provider selection (`models`, `provider` fields)](https://openrouter.ai/docs/guides/routing/provider-selection)
- [TrueFoundry: OpenRouter free models, what's actually free (Oct 2026)](https://www.truefoundry.com/blog/openrouter-free-models-whats-actually-free-and-what-it-costs-you)
- [Freshket AI-Assisted SDLC Policy v1.0 (Confluence)](https://freshket.atlassian.net/wiki/spaces/FRESHKET/pages/3512631301)
