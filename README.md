# ARGUS

**Adaptive Retrieval and Agentic Reasoning for Reliable Enterprise Question Answering**

ARGUS is two things at once, and both are first-class:

1. **An engineering artifact** — a production-shaped enterprise QA system. An
   organisation uploads its documents and connects its database; employees ask
   questions in natural language; the system decides *per query* whether to
   retrieve from documents, query the database, call a tool, or ask a clarifying
   question — then answers with citations and a confidence score, logging every
   decision it made along the way.

2. **A research experiment** — four architectures implemented behind one
   interface and measured head to head on the same dataset:

   | | Architecture | Description |
   |---|---|---|
   | **A** | Baseline LLM | Question → LLM → answer. No retrieval. The control. |
   | **B** | Standard RAG | Question → retrieve top-k → LLM → answer. |
   | **C** | Agentic RAG | An agent loop that calls retrieval, SQL and tools, iterating until it has enough evidence. |
   | **D** | Adaptive Multi-Agent | A planner routes to specialist agents; a verifier checks the answer against evidence before it is returned. |

**The research question.** Can a system reliably decide, per query, whether to
retrieve, query, call a tool, or ask for clarification — and does doing so beat
always-retrieve on accuracy, hallucination rate, latency, and cost?

---

## Results

**Not yet measured.**

No evaluation has been run. The dataset is constructed in Phase 8 and the
harness computes every metric from a real run. Until then this section stays
empty by design — this project does not publish a number it has not measured.

| Metric | A | B | C | D |
|---|---|---|---|---|
| Answer accuracy | — | — | — | — |
| Hallucination rate | — | — | — | — |
| Confident-answer rate on unanswerable | — | — | — | — |
| p95 latency | — | — | — | — |
| Cost per query | — | — | — | — |

---

## Current state: Phase 1 of 12

Infrastructure only. There is no retrieval, no agent and no evaluation yet.

| Phase | Scope | Status |
|---|---|---|
| 1 | Skeleton, infrastructure, test harness | **Done** |
| 2 | Data model, auth, RBAC, audit trail | **Done** |
| 3 | Ingestion and hybrid retrieval | **Done** |
| 4 | LLM provider, tracing, cost accounting | Not started |
| 5 | Architectures A and B | Not started |
| 6 | Architecture C (agentic RAG, safe text-to-SQL) | Not started |
| 7 | Architecture D (adaptive multi-agent) | Not started |
| 8 | Evaluation harness and the studies | Not started |
| 9 | Frontend: chat, trace viewer, eval dashboard | Not started |
| 10 | Hardening: chaos, security, load | Not started |
| 11 | Packaging and deployment | Not started |
| 12 | Research write-up | Not started |

## Architecture as it exists today

This diagram reflects Phases 1–3, and is updated each phase.

```mermaid
graph TB
    subgraph client["Client"]
        HTTP["HTTP client<br/><i>frontend arrives in Phase 9</i>"]
    end

    subgraph api["FastAPI application"]
        MW["Request context · error envelope"]
        AUTH["/auth · JWT + rotating refresh"]
        RP["require_permission(...)<br/><i>on every data route</i>"]
        UP["POST /documents<br/>store bytes · enqueue"]
        SEARCH["POST /search"]
    end

    subgraph worker["arq worker (separate process)"]
        PARSE["parse<br/>PDF · DOCX · MD · HTML · CSV<br/><i>pages, headings, furniture stripped</i>"]
        CHUNK["chunk<br/><i>structure-aware, token-budgeted</i><br/>parent + child"]
        EMBED["embed<br/><i>bge-small, thread pool, Redis cache</i>"]
        INDEX["index<br/><i>Qdrant + BM25</i>"]
        PARSE --> CHUNK --> EMBED --> INDEX
    end

    subgraph retrieval["argus/retrieval"]
        SCOPE["AccessScope → Qdrant payload filter<br/><i>filter before search, not after</i>"]
        DENSE["dense (Qdrant)"]
        BM25["BM25 (rank_bm25)"]
        FUSE["fuse · RRF or weighted"]
        RERANK["cross-encoder rerank<br/><i>toggleable</i>"]
        SCOPE --> DENSE --> FUSE
        SCOPE --> BM25 --> FUSE
        FUSE --> RERANK
    end

    subgraph infra["Containers"]
        MYSQL[("MySQL 8<br/>19 tables · audit triggers")]
        REDIS[("Redis 7<br/>queue · embedding cache<br/>BM25 index · denylist")]
        QDRANT[("Qdrant<br/>per-org collections<br/>payload indexes")]
    end

    HTTP --> MW --> AUTH
    MW --> RP --> UP & SEARCH
    UP -->|job id| REDIS
    REDIS -->|dequeue| PARSE
    UP -->|bytes| MYSQL
    INDEX --> QDRANT
    INDEX --> MYSQL
    INDEX --> REDIS
    SEARCH --> SCOPE
    RERANK --> MYSQL

    style infra fill:#f6f8fa,stroke:#d0d7de
```

### What Phase 3 added

- **Ingestion in a worker, never in the request path.** Parsers for PDF, DOCX,
  TXT, Markdown, HTML and CSV, preserving page numbers and headings because
  citations depend on them. A 59-page PDF reaches `indexed` in about ten seconds.
- **Structure-aware chunking** that descends section → block → sentence → token
  and only splits mid-sentence when nothing structural is left, with parent
  chunks stored for small-to-big retrieval.
- **Hybrid retrieval** — dense over Qdrant plus BM25, fused by RRF or weighted
  score, optionally reranked by a cross-encoder, with HyDE and multi-query
  available and off by default.
- **Access control pushed into the vector store.** A user cannot retrieve a chunk
  they lack permission for at any `k`, with any query, because the forbidden
  chunk is never a candidate — proven by a suite that plants the forbidden text
  as the single best semantic match.
- **A retrieval benchmark** over a real public-domain corpus, so retrieval can be
  tuned before any agent exists.

Dashed: present but not yet carrying application traffic. Retrieval arrives in
Phase 3.

### What Phase 2 added

- **18 tables** under Alembic, reversible (`downgrade base` → `upgrade head` is
  a test), covering tenancy, auth, documents and chunks, permissions, tracing,
  the audit log, and a realistic HR/expenses/tickets domain for the Database
  Agent to query in Phase 6.
- **Auth**: argon2id passwords with timing equalisation on unknown accounts,
  short-lived JWT access tokens, opaque rotating refresh tokens with family
  revocation on reuse, a Redis denylist so logout is immediate, and per-identity
  plus per-IP login rate limiting.
- **RBAC**: four roles, a declarative capability map, and `require_permission`
  on every data route — with a test that walks the route table and fails the
  build if an unprotected route appears.
- **Row-level scoping**: an employee sees their own HR rows, a manager sees their
  direct reports', an admin or auditor sees the organisation. Document access
  resolves through the same `AccessScope` that Phase 3 turns into a Qdrant
  payload filter.
- **Audit**: hooked into SQLAlchemy's unit of work, so no route, worker or script
  can mutate a row without producing an audit entry — and `audit_log` is
  append-only, enforced by database triggers rather than by convention.

Dashed: defined but not yet wired into a request path. The real NVIDIA NIM
provider arrives in Phase 4.

## Quickstart from a clean machine

**Prerequisites:** Docker (with the daemon running), [uv](https://docs.astral.sh/uv/),
GNU Make. Python 3.11 is installed by `make install` if you do not have it.

```bash
git clone <this-repo> && cd argus
cp backend/.env.example .env      # edit if you like; every value has a working default
make install                      # creates backend/.venv with Python 3.11
make up                           # MySQL, Redis, Qdrant and the API
make migrate                      # apply the schema
make seed                         # deterministic demo data
curl -s localhost:8000/health/ready | python3 -m json.tool
```

### Demo accounts

`make seed` creates one organisation (`northwind`) with five accounts across the
four roles, all with the password `argus-demo-password-2026`:

| Email | Role | Sees |
|---|---|---|
| `admin@northwind.example` | admin | everything in the org |
| `manager@northwind.example` | manager | self + direct reports |
| `employee@northwind.example` | employee | only their own rows |
| `employee2@northwind.example` | employee | only their own rows |
| `auditor@northwind.example` | auditor | everything, read-only, plus the audit log |

```bash
curl -s -X POST localhost:8000/auth/login -H 'Content-Type: application/json' \
  -d '{"organization_slug":"northwind","email":"employee@northwind.example","password":"argus-demo-password-2026"}'
```

The seed is deterministic — `make seed-verify` proves three consecutive fresh
runs produce an identical content hash. That matters because Phase 8 compares
architectures against this data; if it drifted, the comparison would be measuring
the seed script.

The stack publishes MySQL on **3307** and Redis on **6380**, not their standard
ports — a locally installed MySQL or Redis holds those, and binding them would
make `make up` fail on a very common setup. Nothing inside the stack uses these
mappings; they exist only so you can attach a client from the host. Override with
`MYSQL_PORT` / `REDIS_PORT` if you prefer.

Interactive API docs: <http://localhost:8000/docs>

Run the test suite (starts an ephemeral stack on separate ports first):

```bash
make test
```

Everything CI runs:

```bash
make check
```

`make migrate`, `make seed` and `make eval` exist but exit non-zero with an
explanation — they arrive in Phases 2, 2 and 8 respectively. They fail loudly
rather than doing nothing, because a silently-successful no-op is indistinguishable
from a working command.

## Repository layout

```
backend/          Python package `argus` (src/ layout) — the entire backend
  src/argus/
    config.py       every tunable; the only module allowed to hold literals
    errors.py       ArgusError hierarchy, mapped to HTTP in exactly one place
    logging.py      structlog; request/trace ids travel via ContextVar
    main.py         app factory + lifespan (no import-time `app` object)
    api/            middleware, exception handlers, health router
    db/ cache/ vectorstore/   MySQL, Redis and Qdrant clients + health probes
    auth/           argon2 passwords, JWT + rotating refresh, rate limit, denylist
    permissions/    capabilities (static, role-based) + scopes (dynamic, row-level)
    audit/          unit-of-work listeners; auditing a route cannot forget
    db/             models, enums, migrations-backed schema, session dependency
    ingestion/      parsers, chunker, tokenizer, pipeline, arq worker
    embeddings/     local encoder (thread pool) + Redis vector cache
    retrieval/      dense · BM25 · fusion · rerank · query transforms
    llm/            provider protocol + deterministic FakeLLMProvider
  migrations/       Alembic; reversible, tested against real MySQL
  scripts/          seed, db_reset, fetch_corpus, build_retrieval_devset, bench_retrieval
  tests/            797 tests; integration tests hit real containers
frontend/         placeholder — React app lands in Phase 9
infra/            docker-compose (dev and ephemeral test), MySQL init
docs/adr/         architecture decision records
datasets/         empty — evaluation data is built and validated in Phase 8
```

## Principles this codebase is held to

These are enforced, not aspirational.

- **No fabricated numbers.** Every metric shown anywhere is computed by the
  evaluation harness from a real run and read from the database. An unmeasured
  metric renders as an em-dash, including in this README.
- **No literals outside `config.py`.** Not for reproducibility theatre — because
  Phase 8 records the settings object that produced each experiment, and a
  `top_k` hardcoded at a call site would make that record a lie.
- **Nothing blocks the event loop.** Blocking work goes to a thread pool or the
  arq worker. `ruff`'s `ASYNC` rules are on.
- **Typed errors, one translation point.** No bare `except Exception: pass`
  anywhere; dependency errors never leak driver messages to a caller.
- **Tests are part of the feature.** A phase is not done until its tests exist
  and have been run.

## Quality gates

`ruff` (lint + format), `mypy --strict` on `src/`, and `pytest` with coverage
failing under 80%. CI additionally builds the backend image and smoke-tests that
it serves liveness. Current: **797 tests passing** — measured by `make test`, not
estimated.

## Retrieval benchmarking

Retrieval is measured on its own, before any agent exists, because agent quality
is bounded by retrieval quality — if the answering passage never enters the
context, no amount of reasoning recovers it.

```bash
make bench     # fetches the corpus, validates the query set, runs every config
```

The corpus is a real public-domain document (IRS Publication 15, 59 pages),
fetched by checksum rather than committed. Relevance is labelled **by page**, not
by chunk id, so the labels survive re-chunking — see
[ADR 0008](docs/adr/0008-page-level-retrieval-labels.md).

Results land in `datasets/bench_retrieval_results.json`. **These are retrieval
tuning numbers on a 24-question development set, not research results** — the
Phase 8 benchmark measures architectures, has unanswerable questions and a
calibrated judge, and is what the results table above will eventually report.

## Documentation

- [Architecture decision records](docs/adr/) — why things are the way they are
- [Backend README](backend/README.md) — module map
