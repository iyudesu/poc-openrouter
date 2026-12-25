# Runbook: RAG with OpenRouter (personal POC)

| | |
|---|---|
| **Goal** | Ask questions about a folder of Markdown docs and get answers with source citations, using pgvector for retrieval and OpenRouter for the answer |
| **Scope** | Personal POC on your Mac with Docker. Public or self-written docs only, no Freshket data. Section 9 covers what changes for Freshket. |
| **Time** | About 60–90 minutes |
| **As of** | 20 Dec 2026 |
| **Companion docs** | `OpenRouter-Personal-POC-Guide.md`, `OpenRouter-Freshket-Environment-Guide.md` |
| **Tested** | Scripts run end to end on 20 Dec 2026 (Python 3.13, `openai` 3.74, `psycopg` 3.3, `pgvector` 0.5) against PostgreSQL 16 + pgvector and a mock OpenAI-compatible API. They have not yet been run against real Ollama or OpenRouter, which is your first run. |

---

## 0. What you will build

```
INGEST (once, then on changes)
  docs/*.md ──► ingest.py ──► chunk by heading (~1,500 chars)
                                │
                                ▼
                     embeddings API (bge-m3) ──► vectors ──► pgvector table "chunks"

ASK (every question)
  question ──► embeddings API ──► vector ──► pgvector: 5 nearest chunks
                                                   │
                                                   ▼
                       OpenRouter chat model ◄── prompt = rules + numbered chunks + question
                                │
                                ▼
                       answer with [1][2] citations + source list
```

**What leaves your machine**

| Step | Option A: local embeddings (default) | Option B: OpenRouter embeddings |
|---|---|---|
| Ingest | Nothing. Ollama runs on your Mac. | Every chunk of every document |
| Ask | The question plus the top 5 chunks, sent to the OpenRouter chat model | Same, plus the question sent for embedding |

## 1. Decisions

| Part | Choice | Why | Alternative |
|---|---|---|---|
| Vector store | PostgreSQL 18 + pgvector (Docker) | Plain SQL and easy to inspect. Freshket already runs PostgreSQL (and has a `postgres-company-rag` database on TencentDB). | Qdrant, Chroma |
| Embedding model | `bge-m3`, 1,024 dimensions | Works in 100+ languages (Thai included) and handles up to ~8K tokens per input. The same model is on Ollama and on OpenRouter (`baai/bge-m3`, US$0.01 per million tokens). | `openai/text-embedding-3-small`, `qwen/qwen3-embedding-8b` |
| Embedding host | Ollama on your Mac (option A) | Free, no rate limit, documents never leave the machine | OpenRouter `/api/v1/embeddings` (option B) |
| Answer model | `openrouter/free` to start | US$0 while you get the pipeline working | A paid model for answer-quality tests |
| Index | HNSW, cosine distance | No training step. Builds on an empty table. | IVFFlat |
| Code | ~300 lines of Python, no framework | Every step is visible and easy to debug | LangChain, LlamaIndex |

Never mix embedding models in one index. Vectors from different models (even Ollama's `bge-m3` and OpenRouter's `baai/bge-m3`) are not comparable. The scripts refuse to mix them; use `--reset` to rebuild.

## 2. Prerequisites

| Need | Check |
|---|---|
| Docker Desktop or Colima running | `docker info >/dev/null && echo ok` |
| Python 3.10+ | `python3 --version` |
| `psql` client (optional, for checks) | `psql --version` (or use `docker exec`) |
| `jq`, `git`, `curl` | `jq --version` |
| OpenRouter key (see the POC guide) | `curl -s https://openrouter.ai/api/v1/key -H "Authorization: Bearer $OPENROUTER_API_KEY" \| jq .` |
| Option A only: Ollama | Installed in step 3 |
| ~3 GB free disk | bge-m3 model (~1.2 GB) + Postgres image |

## 3. Steps

### Step 1. Create the project

```bash
mkdir -p ./rag-poc/{docs,eval} && cd rag-poc
git init -q
printf '.envrc\n.venv/\n__pycache__/\n' > .gitignore
python3 -m venv .venv && source .venv/bin/activate
```

`requirements.txt`:

```text
openai>=1.40
psycopg[binary]>=3.2
pgvector>=0.3
numpy>=1.26
```

```bash
pip install -r requirements.txt
```

**Verify:** `python -c "import openai, psycopg, pgvector; print('ok')"` prints `ok`.

### Step 2. Start PostgreSQL with pgvector

`compose.yaml`:

```yaml
services:
  pgvector:
    image: pgvector/pgvector:0.8.2-pg18   # or a newer 0.8.x-pg18 tag
    container_name: rag-pgvector
    environment:
      POSTGRES_USER: rag
      POSTGRES_PASSWORD: rag              # local POC only
      POSTGRES_DB: rag
    ports:
      - "127.0.0.1:5433:5432"             # localhost only; 5433 avoids a local Postgres
    volumes:
      - rag-pgdata:/var/lib/postgresql    # PG 18 keeps data under this path
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U rag -d rag"]
      interval: 5s
      retries: 12
volumes:
  rag-pgdata:
```

```bash
docker compose up -d
docker compose ps            # STATUS shows (healthy) after ~10 s
docker exec rag-pgvector psql -U rag -d rag -c "CREATE EXTENSION IF NOT EXISTS vector; SELECT extversion FROM pg_extension WHERE extname='vector';"
```

**Verify:** the last command prints a version such as `0.8.2`.

### Step 3. Set up embeddings (choose one)

**Option A: Ollama on the Mac (recommended).** Install Ollama natively rather than in Docker, because Docker on a Mac has no GPU access.

```bash
brew install ollama
ollama serve &              # or start the Ollama app
ollama pull bge-m3
```

**Verify:** this prints `1024`.

```bash
curl -s http://localhost:11434/v1/embeddings -H "Content-Type: application/json" \
  -d '{"model":"bge-m3","input":"hello"}' | jq '.data[0].embedding | length'
```

**Option B: OpenRouter embeddings.** Use this only with public docs, because every chunk is sent to the provider.

```bash
curl -s https://openrouter.ai/api/v1/embeddings \
  -H "Authorization: Bearer $OPENROUTER_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"baai/bge-m3","input":"hello"}' | jq '.data[0].embedding | length'
```

To see every embedding model with its price: `curl -s https://openrouter.ai/api/v1/embeddings/models -H "Authorization: Bearer $OPENROUTER_API_KEY" | jq -r '.data[].id'`. If you switch models, set `EMBED_DIM` to the number this check prints.

### Step 4. Configure the environment

`.envrc` (direnv, ignored by git), or put the same lines in your shell:

```bash
# Copy to .envrc (direnv) and fill in. Never commit .envrc.
export OPENROUTER_API_KEY="sk-or-v1-..."
export DATABASE_URL="postgresql://rag:rag@localhost:5433/rag"

# Embeddings, option A (default): local Ollama, documents stay on this machine
export EMBED_BASE_URL="http://localhost:11434/v1"
export EMBED_MODEL="bge-m3"
export EMBED_DIM=1024

# Embeddings, option B: OpenRouter (documents are sent to the provider)
# export EMBED_BASE_URL="https://openrouter.ai/api/v1"
# export EMBED_MODEL="baai/bge-m3"
# export EMBED_DIM=1024

# Answers: OpenRouter chat model
export CHAT_MODEL="openrouter/free"
# export CHAT_FALLBACK_MODELS="provider/model-a,provider/model-b"
# export OR_DATA_COLLECTION=deny      # use with paid models
# export OR_ZDR=true                  # ZDR endpoints only
```

```bash
direnv allow     # or: source .envrc
```

### Step 5. Add the code

`ragcommon.py` holds settings and shared helpers:

```python
"""Shared settings and helpers for the RAG POC (pgvector + OpenRouter)."""
import os
import sys

import numpy as np
import psycopg
from openai import OpenAI
from pgvector.psycopg import register_vector


def env(name, default=None):
    value = os.environ.get(name)
    return value if value not in (None, "") else default


# --- settings (override with environment variables) -------------------------
DATABASE_URL = env("DATABASE_URL", "postgresql://rag:rag@localhost:5433/rag")

EMBED_BASE_URL = env("EMBED_BASE_URL", "http://localhost:11434/v1")  # Ollama
EMBED_MODEL = env("EMBED_MODEL", "bge-m3")
EMBED_DIM = int(env("EMBED_DIM", "1024"))
EMBED_BATCH = int(env("EMBED_BATCH", "32"))
EMBED_DOC_PREFIX = env("EMBED_DOC_PREFIX", "")      # e.g. "passage: " for e5
EMBED_QUERY_PREFIX = env("EMBED_QUERY_PREFIX", "")  # e.g. "query: " for e5

CHAT_BASE_URL = env("CHAT_BASE_URL", "https://openrouter.ai/api/v1")
CHAT_MODEL = env("CHAT_MODEL", "openrouter/free")
CHAT_FALLBACKS = [m for m in env("CHAT_FALLBACK_MODELS", "").split(",") if m]
OR_DATA_COLLECTION = env("OR_DATA_COLLECTION")      # "deny" | "allow" | unset
OR_ZDR = env("OR_ZDR", "false").lower() == "true"
APP_TITLE = env("APP_TITLE", "rag-poc")


def _key_for(base_url):
    """OpenRouter needs OPENROUTER_API_KEY; Ollama accepts any string."""
    if "openrouter.ai" in base_url:
        key = env("OPENROUTER_API_KEY")
        if not key:
            sys.exit("OPENROUTER_API_KEY is not set")
        return key
    return env("EMBED_API_KEY", "local")


def embed_client():
    return OpenAI(base_url=EMBED_BASE_URL, api_key=_key_for(EMBED_BASE_URL),
                  timeout=120, max_retries=5)


def chat_client():
    return OpenAI(base_url=CHAT_BASE_URL, api_key=_key_for(CHAT_BASE_URL),
                  timeout=120, max_retries=3)


def embed(client, texts, prefix=""):
    """Embed a list of strings in batches; returns a list of numpy arrays."""
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = [prefix + t for t in texts[i:i + EMBED_BATCH]]
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
        for item in sorted(resp.data, key=lambda d: d.index):
            vec = np.asarray(item.embedding, dtype=np.float32)
            if vec.shape[0] != EMBED_DIM:
                sys.exit(f"{EMBED_MODEL} returned {vec.shape[0]} dimensions, "
                         f"but EMBED_DIM={EMBED_DIM}. Fix EMBED_DIM and re-ingest "
                         "with --reset.")
            vectors.append(vec)
    return vectors


def connect():
    conn = psycopg.connect(DATABASE_URL, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def search(conn, query_vec, k=5):
    """Top-k chunks by cosine distance (smaller = closer)."""
    return conn.execute(
        """SELECT source, heading, content, embedding <=> %s AS distance
             FROM chunks
            ORDER BY embedding <=> %s
            LIMIT %s""",
        (query_vec, query_vec, k),
    ).fetchall()


def check_index_model(conn):
    """Refuse to mix vectors from different embedding models in one table."""
    exists = conn.execute("SELECT to_regclass('public.chunks')").fetchone()[0]
    if not exists:
        return
    dim = conn.execute(
        """SELECT atttypmod FROM pg_attribute
            WHERE attrelid = 'public.chunks'::regclass AND attname = 'embedding'"""
    ).fetchone()[0]
    if dim != EMBED_DIM:
        sys.exit(f"The chunks table stores vector({dim}), but EMBED_DIM={EMBED_DIM}. "
                 "Fix EMBED_DIM, or re-ingest with --reset.")
    models = [r[0] for r in conn.execute(
        "SELECT DISTINCT embed_model FROM chunks").fetchall()]
    if models and models != [EMBED_MODEL]:
        sys.exit(f"The index was built with {models}, but EMBED_MODEL={EMBED_MODEL}. "
                 "Use the same model, or re-ingest with --reset.")
```

`ingest.py` chunks, embeds and stores. It skips unchanged files and replaces changed ones:

```python
#!/usr/bin/env python3
"""Chunk Markdown/text files, embed them and store them in pgvector.

Re-running is safe: unchanged files are skipped, changed files are replaced.

    python ingest.py docs/                # index a folder
    python ingest.py docs/ --prune        # also drop files that were deleted
    python ingest.py docs/ --reset        # drop the table and rebuild
"""
import argparse
import hashlib
import pathlib
import re

from ragcommon import (EMBED_DIM, EMBED_DOC_PREFIX, EMBED_MODEL,
                       check_index_model, connect, embed, embed_client, env)

CHUNK_CHARS = int(env("CHUNK_CHARS", "1500"))
CHUNK_OVERLAP = int(env("CHUNK_OVERLAP", "200"))
MIN_CHUNK_CHARS = 40
EXTENSIONS = {".md", ".markdown", ".txt", ".rst"}
HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS chunks (
    id          bigserial PRIMARY KEY,
    source      text        NOT NULL,
    chunk_no    int         NOT NULL,
    heading     text,
    content     text        NOT NULL,
    file_sha256 text        NOT NULL,
    embed_model text        NOT NULL,
    embedding   vector({EMBED_DIM}) NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    UNIQUE (source, chunk_no)
);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_source_idx ON chunks (source);
"""


def sections(text):
    """Split Markdown into (heading path, body) pairs; '#' inside code fences is ignored."""
    path, body, in_fence = [], [], False
    for line in text.splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
        m = None if in_fence else HEADING.match(line)
        if m:
            if "".join(body).strip():
                yield " > ".join(path), "\n".join(body).strip()
            level = len(m.group(1))
            path = path[:level - 1] + [m.group(2)]
            body = []
        else:
            body.append(line)
    if "".join(body).strip():
        yield " > ".join(path), "\n".join(body).strip()


def split(body):
    """Pack paragraphs into chunks of about CHUNK_CHARS with some overlap."""
    if len(body) <= CHUNK_CHARS:
        return [body]
    chunks, current = [], ""
    for para in re.split(r"\n\s*\n", body):
        while len(para) > CHUNK_CHARS:              # one huge paragraph
            head, para = para[:CHUNK_CHARS], para[CHUNK_CHARS - CHUNK_OVERLAP:]
            if current:
                chunks.append(current)
                current = ""
            chunks.append(head)
        if len(current) + len(para) + 2 <= CHUNK_CHARS:
            current = f"{current}\n\n{para}" if current else para
        else:
            if current:
                chunks.append(current)
            tail = current[-CHUNK_OVERLAP:] if current else ""
            current = f"{tail}\n\n{para}" if tail else para
    if current:
        chunks.append(current)
    return chunks


def chunk_file(text):
    out = []
    for heading, body in sections(text):
        for piece in split(body):
            if len(piece.strip()) >= MIN_CHUNK_CHARS:
                out.append((heading, piece.strip()))
    return out


def files_under(roots):
    for root in roots:
        p = pathlib.Path(root)
        candidates = [p] if p.is_file() else sorted(p.rglob("*"))
        for f in candidates:
            if f.is_file() and f.suffix.lower() in EXTENSIONS:
                yield f


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="files or folders to index")
    ap.add_argument("--reset", action="store_true", help="drop and rebuild the table")
    ap.add_argument("--prune", action="store_true",
                    help="delete chunks of files no longer under the given paths")
    args = ap.parse_args()

    client = embed_client()
    embed(client, ["dimension check"])           # fail fast: service down / wrong EMBED_DIM
    conn = connect()
    if args.reset:
        conn.execute("DROP TABLE IF EXISTS chunks")
    check_index_model(conn)
    conn.execute(SCHEMA)

    seen, added, skipped = set(), 0, 0
    for f in files_under(args.paths):
        source = f.as_posix()
        seen.add(source)
        raw = f.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        row = conn.execute("SELECT file_sha256 FROM chunks WHERE source = %s LIMIT 1",
                           (source,)).fetchone()
        if row and row[0] == sha:
            skipped += 1
            continue
        pieces = chunk_file(raw.decode("utf-8", errors="replace"))
        if not pieces:                               # emptied file: drop old chunks
            conn.execute("DELETE FROM chunks WHERE source = %s", (source,))
            continue
        # Give the embedder the file and section names too: it helps retrieval.
        inputs = [f"File: {source}\nSection: {h or '-'}\n\n{c}" for h, c in pieces]
        vectors = embed(client, inputs, prefix=EMBED_DOC_PREFIX)
        with conn.transaction():
            conn.execute("DELETE FROM chunks WHERE source = %s", (source,))
            with conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO chunks (source, chunk_no, heading, content,
                                           file_sha256, embed_model, embedding)
                       VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                    [(source, i, h, c, sha, EMBED_MODEL, v)
                     for i, ((h, c), v) in enumerate(zip(pieces, vectors, strict=True))])
        added += len(pieces)
        print(f"indexed {source}: {len(pieces)} chunks")

    if args.prune and seen:
        stale = conn.execute(
            "DELETE FROM chunks WHERE NOT (source = ANY(%s)) RETURNING source",
            (list(seen),)).fetchall()
        print(f"pruned {len({r[0] for r in stale})} deleted files")

    total = conn.execute("SELECT count(*), count(DISTINCT source) FROM chunks").fetchone()
    print(f"done: {added} chunks written, {skipped} files unchanged; "
          f"index holds {total[0]} chunks from {total[1]} files")


if __name__ == "__main__":
    main()
```

`ask.py` retrieves and answers:

```python
#!/usr/bin/env python3
"""Ask a question: retrieve the closest chunks from pgvector, answer with an OpenRouter model.

    python ask.py "How do I roll back an Argo CD application?"
    python ask.py --k 8 --show-context "..."
    python ask.py --retrieve-only "..."      # no LLM call, just the matches
"""
import argparse
import sys

from ragcommon import (APP_TITLE, CHAT_FALLBACKS, CHAT_MODEL, EMBED_QUERY_PREFIX,
                       OR_DATA_COLLECTION, OR_ZDR, chat_client, check_index_model,
                       connect, embed, embed_client, search)

SYSTEM = (
    "You are a DevOps assistant. Answer ONLY from the numbered context passages. "
    "Cite the passages you used like [1] or [2][3]. If the context does not contain "
    "the answer, say: \"I can't find that in the indexed docs.\" Do not guess. "
    "Keep answers short; use code blocks for commands."
)


def build_prompt(question, hits):
    parts = []
    for n, (source, heading, content, _dist) in enumerate(hits, 1):
        parts.append(f"[{n}] source: {source} | section: {heading or '-'}\n{content}")
    return "Context:\n\n" + "\n\n---\n\n".join(parts) + f"\n\nQuestion: {question}"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="+")
    ap.add_argument("--k", type=int, default=5, help="chunks to retrieve (default 5)")
    ap.add_argument("--max-distance", type=float, default=None,
                    help="drop matches with cosine distance above this (e.g. 0.6)")
    ap.add_argument("--show-context", action="store_true")
    ap.add_argument("--retrieve-only", action="store_true")
    args = ap.parse_args()
    question = " ".join(args.question)

    conn = connect()
    check_index_model(conn)
    qvec = embed(embed_client(), [question], prefix=EMBED_QUERY_PREFIX)[0]
    hits = search(conn, qvec, args.k)
    if args.max_distance is not None:
        hits = [h for h in hits if h[3] <= args.max_distance]

    if not hits:
        sys.exit("No matching chunks. Is the index empty, or --max-distance too strict?")

    if args.show_context or args.retrieve_only:
        for n, (source, heading, content, dist) in enumerate(hits, 1):
            print(f"--- [{n}] {source} | {heading or '-'} | distance {dist:.3f}")
            print(content[:600] + ("…" if len(content) > 600 else ""))
        print()
    if args.retrieve_only:
        return

    extra = {}
    if CHAT_FALLBACKS:
        extra["models"] = CHAT_FALLBACKS
    provider = {}
    if OR_DATA_COLLECTION:
        provider["data_collection"] = OR_DATA_COLLECTION
    if OR_ZDR:
        provider["zdr"] = True
    if provider:
        extra["provider"] = provider

    resp = chat_client().chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": build_prompt(question, hits)}],
        max_tokens=800,
        temperature=0.1,
        extra_body=extra or None,
        extra_headers={"X-OpenRouter-Title": APP_TITLE},
    )
    print(resp.choices[0].message.content.strip())
    print("\nSources:")
    for n, (source, heading, _c, dist) in enumerate(hits, 1):
        print(f"  [{n}] {source} — {heading or '-'} (distance {dist:.3f})")
    usage = resp.usage
    print(f"\n[model: {resp.model}; tokens in/out: "
          f"{usage.prompt_tokens if usage else '?'}/{usage.completion_tokens if usage else '?'}]")


if __name__ == "__main__":
    main()
```

`eval_retrieval.py` measures retrieval without calling the LLM:

```python
#!/usr/bin/env python3
"""Measure retrieval quality without calling the LLM.

eval/questions.jsonl holds one JSON object per line:
    {"question": "How do I roll back an app?", "expected_source": "user-guide/commands"}
A question is a hit when any of the top-k sources contains expected_source.

    python eval_retrieval.py                 # k=5
    python eval_retrieval.py --k 3 --file eval/questions.jsonl
"""
import argparse
import json
import sys

from ragcommon import EMBED_QUERY_PREFIX, check_index_model, connect, embed, embed_client, search


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default="eval/questions.jsonl")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    cases = [json.loads(line) for line in open(args.file, encoding="utf-8")
             if line.strip() and not line.lstrip().startswith("#")]
    if not cases:
        sys.exit(f"No questions in {args.file}")

    conn = connect()
    check_index_model(conn)
    client = embed_client()
    qvecs = embed(client, [c["question"] for c in cases], prefix=EMBED_QUERY_PREFIX)

    hits, rr = 0, 0.0
    for case, qvec in zip(cases, qvecs, strict=True):
        sources = [row[0] for row in search(conn, qvec, args.k)]
        rank = next((i for i, s in enumerate(sources, 1)
                     if case["expected_source"] in s), None)
        if rank:
            hits += 1
            rr += 1 / rank
        status = f"HIT @{rank}" if rank else "MISS  "
        print(f"{status}  {case['question'][:70]}")
        if not rank:
            print(f"         expected '{case['expected_source']}', got {sources[:3]}")

    n = len(cases)
    print(f"\nhit@{args.k}: {hits}/{n} = {hits / n:.0%}   MRR: {rr / n:.2f}")


if __name__ == "__main__":
    main()
```

```bash
chmod +x ingest.py ask.py eval_retrieval.py
```

### Step 6. Get a corpus

Start with public docs you know well, so you can judge the answers. Argo CD's docs work well:

```bash
git clone --depth 1 https://github.com/argoproj/argo-cd /tmp/argo-cd
cp -r /tmp/argo-cd/docs/user-guide      docs/argocd-user-guide
cp -r /tmp/argo-cd/docs/operator-manual docs/argocd-operator-manual
find docs -name '*.md' | wc -l
```

You can also copy in your own runbooks from personal repos (for example the OpenTofu template's `docs/runbooks/`). Don't add anything from Freshket.

With option B on the free tier, keep the corpus small: each batch of 32 chunks is one request, and `:free` routes may share the 50 requests a day limit. A paid route costs very little (see section 6).

### Step 7. Ingest

```bash
./ingest.py docs/
```

Expected (numbers will differ):

```text
indexed docs/argocd-user-guide/auto_sync.md: 6 chunks
...
done: 2412 chunks written, 0 files unchanged; index holds 2412 chunks from 431 files
```

**Verify:**

```bash
psql "$DATABASE_URL" -c "SELECT count(*) AS chunks, count(DISTINCT source) AS files, max(embed_model) FROM chunks;"
psql "$DATABASE_URL" -c "SELECT source, heading, left(content, 80) FROM chunks ORDER BY random() LIMIT 5;"
```

A second `./ingest.py docs/` run should report `0 chunks written`.

### Step 8. Check retrieval before you involve the LLM

```bash
./ask.py --retrieve-only "How do I roll back an application?"
```

**Good signs:** the top matches come from the right files, and their distances are clearly lower than unrelated text. With bge-m3, good matches usually score well below about 0.5, but measure this on your own docs.

Then run the evaluation set (`eval/questions.jsonl`, matching the Argo CD corpus; adjust `expected_source` if the files have moved):

```json
# One JSON object per line. expected_source = part of the file path that should be retrieved.
{"question": "How do I roll back an application to a previously deployed version?", "expected_source": "argocd_app_rollback"}
{"question": "How do I turn on automated sync with self-heal and pruning?", "expected_source": "auto_sync"}
{"question": "In what order are resources applied when I use sync waves?", "expected_source": "sync-waves"}
{"question": "How can I make Argo CD ignore differences in a specific field?", "expected_source": "diffing"}
{"question": "How do I write a custom health check for a resource?", "expected_source": "health"}
```

```bash
./eval_retrieval.py --k 5
```

**Target:** hit@5 ≥ 80% before you tune prompts. Add 10–20 questions of your own; this set is your regression test whenever you change chunk size or model.

### Step 9. Ask

```bash
./ask.py "How do I roll back an application to a previous version?"
./ask.py --show-context --k 8 "How do sync waves and hooks interact?"
```

Expected shape:

```text
Run `argocd app history <app>` to find the revision, then `argocd app rollback <app> <id>` [1]. Auto-sync must be off first [2].

Sources:
  [1] docs/argocd-user-guide/commands/argocd_app_rollback.md — ... (distance 0.31)
  [2] docs/argocd-user-guide/auto_sync.md — ... (distance 0.38)

[model: <model that answered>; tokens in/out: 2310/96]
```

**Verify:** each [n] in the answer points to a source that really says it, and a question the docs don't cover gets "I can't find that in the indexed docs."

### Step 10. Tune (one change at a time, re-run step 8 each time)

| Knob | Default | Change when |
|---|---|---|
| `CHUNK_CHARS` / `CHUNK_OVERLAP` | 1500 / 200 | Answers miss context → larger chunks. Matches are vague → smaller chunks. Needs `--reset`. |
| `--k` | 5 | The right chunk shows up at rank 6–10 → raise k (costs more prompt tokens) |
| `--max-distance` | off | Off-topic questions pull in junk → set it just above your typical good match |
| `EMBED_MODEL` | bge-m3 | hit@5 stays low after chunk tuning → try `qwen/qwen3-embedding-8b` or `openai/text-embedding-3-small` (option B). Needs `--reset`. |
| `CHAT_MODEL` | `openrouter/free` | Retrieval is good but answers are weak → try a paid model |
| `EMBED_DOC_PREFIX` / `EMBED_QUERY_PREFIX` | empty | Only for models that need them (e5: `passage: ` / `query: `) |

## 4. Day-2 operations

| Task | Command |
|---|---|
| Re-index after doc changes | `./ingest.py docs/` (changed files only) |
| Remove deleted files from the index | `./ingest.py docs/ --prune`. Pass **every** root you index in the same run, or chunks from the others are pruned too. |
| Rebuild from scratch (model or chunk change) | `./ingest.py docs/ --reset` |
| Index size | `psql "$DATABASE_URL" -c "SELECT pg_size_pretty(pg_total_relation_size('chunks'));"` |
| Confirm the HNSW index is used | `psql "$DATABASE_URL" -c "EXPLAIN SELECT id FROM chunks ORDER BY embedding <=> (SELECT embedding FROM chunks LIMIT 1) LIMIT 5;"` shows `Index Scan using chunks_embedding_hnsw` on a large table. A tiny table may use a sequential scan, which is fine. |
| Backup / restore | `docker exec rag-pgvector pg_dump -U rag -Fc rag > rag.dump` / `pg_restore -d "$DATABASE_URL" --clean rag.dump` |
| Free-tier quota left today | `curl -s https://openrouter.ai/api/v1/key -H "Authorization: Bearer $OPENROUTER_API_KEY" \| jq .` |

## 5. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `connection refused` on port 5433 | Postgres not running | `docker compose up -d`; `docker compose logs pgvector` |
| `extension "vector" is not available` | Wrong image | Use the `pgvector/pgvector` image from step 2 |
| `APIConnectionError` during ingest | Ollama not running, or wrong `EMBED_BASE_URL` | `ollama serve`; run the step 3 check |
| Ollama `model "bge-m3" not found` | Model not pulled | `ollama pull bge-m3` |
| `returned N dimensions, but EMBED_DIM=…` | Model and setting disagree | `export EMBED_DIM=N`, then `./ingest.py docs/ --reset` |
| `The chunks table stores vector(N)…` or `index was built with […]` | You changed model or dimension | Go back to the old setting, or `--reset` |
| Index creation fails for a 3,072-dimension model | pgvector's HNSW index on `vector` supports up to 2,000 dimensions | Use a model of 2,000 dimensions or fewer (bge-m3 = 1,024) |
| `OPENROUTER_API_KEY is not set` / HTTP 401 | Key missing or wrong | Check `.envrc`; keys start with `sk-or-v1-` |
| HTTP 402 | No credits, or a negative balance (blocks free models too) | Top up, or stay on `:free` routes with a non-negative balance |
| HTTP 404 "No endpoints found…" | `OR_DATA_COLLECTION=deny` / `OR_ZDR=true` left no endpoint for that model (common with free models) | Unset them for free models, or pick a paid model that has ZDR providers |
| HTTP 429 | Free tier: 20 per minute or 50 per day | Wait. The daily count resets at 00:00 UTC (07:00 Bangkok). |
| Answers say "can't find" but the docs cover it | Retrieval missed the right chunk | `--retrieve-only --k 10`. Tune per step 10 and add the question to `eval/questions.jsonl`. |
| Answers cite the wrong passage | Model ignores the rules | Lower `--k`, try a stronger `CHAT_MODEL`, keep `temperature` at 0.1 |

## 6. Cost and limits

| Item | Cost |
|---|---|
| Option A embeddings | US$0 (your Mac's CPU/GPU) |
| Option B embeddings with `baai/bge-m3` | US$0.01 per million tokens. About 2,500 chunks × ~400 tokens ≈ 1M tokens ≈ US$0.01 per full re-index. |
| Answers on `openrouter/free` | US$0, limited to 20 per minute and 50 per day (1,000 per day after a one-time US$10 top-up) |
| Answers on a paid model | About 2–3K input tokens per question (5 chunks + rules). Check the model's price page. |

## 7. Clean up

```bash
docker compose down -v                 # removes the container AND the data volume
ollama rm bge-m3                       # option A
rm -rf /tmp/argo-cd
```

Then delete or disable the `poc-local` key in OpenRouter → Settings → Keys.

## 8. What to record for later

- hit@5 and MRR for each change you tried (chunk size, k, model)
- Typical distance of a good match versus an unrelated question
- Answer quality on 10 questions, free model versus one paid model
- Tokens per question (printed by `ask.py`), to estimate cost at team volume

---

<!-- ## 9. Taking it to Freshket (do not start without approval)

1. **Check what exists first.** The Dec 2026 service landscape already lists a `shared/company-rag` app on TKE and a `postgres-company-rag` TencentDB database. Talk to its owner before building a second RAG. Extending theirs (or reusing its database) is likely the right move.
2. **Approval.** OpenRouter is not on the approved AI tool list (Claude, Claude Code, Copilot). Get the Engineering Lead's sign-off first (see `OpenRouter-Freshket-Environment-Guide.md`, section 8).
3. **Keep embeddings in-house.** Use option A's pattern in the cluster (an embedding server on TKE), so the corpus is never sent out during ingest. Only the top-k chunks of each question leave, and only to ZDR-only routes with `OR_DATA_COLLECTION=deny` and `OR_ZDR=true`.
4. **Choose the corpus deliberately.** Index only spaces and repos where everything is safe to show every user of the bot. Confluence and runbooks often hold credentials, customer names or IPs, so scan and redact before ingesting (gitleaks-style rules plus a PII pass).
5. **Permissions.** RAG flattens access: anyone who can ask can read any indexed chunk. Either index only content all users may read, or store an ACL label per chunk and filter on it in `search()`.
6. **Run it like a service.**
    - nonprod TKE first; database on TencentDB PostgreSQL (confirm that the instance version supports the `vector` extension)
    - `OPENROUTER_API_KEY` from ESO, one key per environment with a monthly limit
    - request count, latency, tokens and error metrics through OpenTelemetry
    - re-index on a schedule (CronJob)
7. **Quality gate.** A golden set of 30–50 real questions (no PII), hit@5 ≥ 80%, and spot checks of citations before anyone relies on the answers. Answers are drafts that a human checks, per the AI-Assisted SDLC Policy. -->

## Sources

- [OpenRouter: Embeddings API](https://openrouter.ai/docs/api/reference/embeddings)
- [OpenRouter: List embeddings models](https://openrouter.ai/docs/api/api-reference/embeddings/list-all-embeddings-models)
- [OpenRouter: BAAI bge-m3 (price, context, providers)](https://openrouter.ai/baai/bge-m3-20251117)
- [OpenRouter: Best embedding models in 2026](https://openrouter.ai/blog/insights/best-embedding-models-2026/)
- [OpenRouter: Provider selection (`data_collection`, `zdr`, `models`)](https://openrouter.ai/docs/guides/routing/provider-selection)
- [OpenRouter: API rate limits](https://openrouter.ai/docs/api-reference/limits)
- [Ollama: OpenAI-compatible embeddings](https://docs.ollama.com/api/openai-embeddings.md)
- [NVIDIA model card: BAAI bge-m3 (1,024 dimensions, 8,192 tokens)](https://build.nvidia.com/baai/bge-m3)
- [pgvector install docs: Docker tags `pg18`, `0.8.2-pg18`](https://docs.pgedge.com/pgvector/v0-8-2/additional-installation-methods/)
- [pgvector on PostgreSQL 18: data path `/var/lib/postgresql`, operator pairing](https://railway.com/deploy/pgvector-railway)
- [Freshket AI-Assisted SDLC Policy v1.0 (Confluence)](https://freshket.atlassian.net/wiki/spaces/FRESHKET/pages/3512631301)
- Freshket service landscape (project doc `claude/service-landscape.md`, read 8 Dec 2026)
