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
| 2 | Data model, auth, RBAC, audit trail | Not started |
| 3 | Ingestion and hybrid retrieval | Not started |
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

This diagram reflects Phase 1 only, and is updated each phase.

```mermaid
graph TB
    subgraph client["Client"]
        HTTP["HTTP client<br/><i>frontend arrives in Phase 9</i>"]
    end

    subgraph api["FastAPI application (argus)"]
        MW["RequestContextMiddleware<br/>request id → ContextVar → logs"]
        EH["Exception handlers<br/>ArgusError → HTTP, one place"]
        H["/health · /health/ready"]
        DEP["Dependencies<br/>engine · redis · qdrant"]
        CFG["config.py<br/><i>every tunable, no literals elsewhere</i>"]
        LOG["structlog<br/>JSON, correlated by request id"]
        LLM["LLMProvider protocol<br/>+ FakeLLMProvider"]
    end

    subgraph infra["Containers (infra/docker-compose.yml)"]
        MYSQL[("MySQL 8<br/><i>schema in Phase 2</i>")]
        REDIS[("Redis 7<br/><i>cache/queue in Phase 3</i>")]
        QDRANT[("Qdrant<br/><i>vectors in Phase 3</i>")]
    end

    HTTP --> MW --> EH --> H
    H --> DEP
    DEP -->|ping| MYSQL
    DEP -->|ping| REDIS
    DEP -->|ping| QDRANT
    CFG -.-> DEP
    LOG -.-> MW

    style LLM stroke-dasharray: 5 5
    style infra fill:#f6f8fa,stroke:#d0d7de
```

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
curl -s localhost:8000/health/ready | python3 -m json.tool
```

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
    llm/            provider protocol + deterministic FakeLLMProvider
  tests/            135 tests; integration tests hit real containers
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
it serves liveness. Current: **135 tests passing, 98% line coverage** on
`src/argus` — measured by `make test`, not estimated.

## Documentation

- [Architecture decision records](docs/adr/) — why things are the way they are
- [Backend README](backend/README.md) — module map
