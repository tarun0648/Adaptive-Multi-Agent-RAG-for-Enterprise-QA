# ARGUS backend

Python 3.11 / FastAPI. The whole backend is Python; there is no Node service.

See the [repository README](../README.md) for setup, and
[docs/adr](../docs/adr) for the decisions behind this layout.

```
src/argus/
  config.py        every tunable in the project, and the only place literals live
  errors.py        ArgusError hierarchy -> HTTP status mapping
  logging.py       structlog config; request/trace ids via ContextVar
  main.py          app factory + lifespan (no module-level `app`)
  api/
    middleware.py       raw-ASGI request context (not BaseHTTPMiddleware)
    exception_handlers.py   the single error-translation boundary
    health.py           liveness + readiness
    routers/            auth, and every tenant-scoped data route
  auth/
    passwords.py        argon2id, with timing equalisation on unknown accounts
    tokens.py           JWT access tokens; opaque, hashed refresh tokens
    service.py          login / refresh rotation with reuse detection / logout
    rate_limit.py       Redis fixed window; fails OPEN by design
    denylist.py         revoked access tokens; fails CLOSED by design
  permissions/
    capabilities.py     static, role-derived: may an auditor read the audit log?
    scope.py            dynamic, row-level: which rows, which documents?
    dependencies.py     require_permission(...) and the current-user dependency
  audit/
    listeners.py        SQLAlchemy flush hooks -- auditing a route cannot forget
    context.py          AuditActor carried in a ContextVar
    service.py          explicit events (login, denial) with no row change
  db/
    base.py             DeclarativeBase, UtcDateTime, mixins, enum_column
    enums.py            every enumeration, stored as VARCHAR + CHECK
    models/             18 tables
    engine.py           async engine + session factory
    session.py          request-scoped session dependency
  cache/ vectorstore/   Redis and Qdrant clients + health probes
  ingestion/
    parsers/            PDF, DOCX, TXT/MD, HTML, CSV -- pages and headings preserved
    chunking.py         section -> block -> sentence -> token, with parent chunks
    tokenizer.py        counts in the embedding model's own tokens
    pipeline.py         parse -> chunk -> persist -> embed -> index
    worker.py           arq worker; ingestion never runs in the request path
    storage.py          content-addressed bytes shared by API and worker
  embeddings/
    encoder.py          sentence-transformers in a thread pool, batched
    cache.py            Redis float32 vector cache keyed by (model, text hash)
  retrieval/
    filters.py          AccessScope -> Qdrant payload filter (filter BEFORE search)
    dense.py bm25.py    the two retrievers
    fusion.py           RRF and weighted score fusion
    rerank.py           cross-encoder, toggleable
    transform.py        HyDE and multi-query, both off by default
    service.py          the pipeline, with per-stage timings on every result
  llm/                  provider protocol + deterministic FakeLLMProvider

migrations/        Alembic. Reversible; the round trip is a test.
scripts/           seed, db_reset, fetch_corpus, build_retrieval_devset, bench_retrieval
tests/             797 tests. Integration tests hit real containers.
```

## Running things

From the repository root:

```bash
make test          # starts the ephemeral test stack, then pytest with coverage
make check         # everything CI runs: lint, mypy --strict, tests
make migrate       # alembic upgrade head
make seed          # deterministic demo data
make seed-verify   # prove three fresh runs are byte-identical
```

Alembic is driven from this directory and reads its database URL from
`argus.config`, so `alembic.ini` holds no credentials:

```bash
.venv/bin/alembic upgrade head
.venv/bin/alembic downgrade base
.venv/bin/alembic check          # fails if the models have drifted
```

## Retrieval

```bash
make corpus    # fetch the public-domain benchmark corpus (verified by checksum)
make devset    # rebuild and validate the labelled query set
make bench     # run every retrieval configuration, write JSON
make worker    # run the ingestion worker in the foreground
```

## Three things worth knowing before you change something

**Coverage needs greenlet tracing.** SQLAlchemy's asyncio layer is greenlet-based,
and without `concurrency = ["greenlet", "thread"]` in the coverage config, tracing
stops at the first `await session.execute(...)` in a function. The symptom is
badly misleading — well-tested code shows as half-covered.

**Enums store values, not names.** SQLAlchemy persists a Python enum by its member
name unless `values_callable` is set. `enum_column()` in `db/base.py` sets it, so
the database contains `'admin'` rather than `'ADMIN'`. Bypassing that helper would
silently break every hand-written and LLM-generated predicate on the column.

**Parser changes move every retrieval number.** Text that moves between chunks
changes what is retrieved, which changes the benchmark. The golden-file tests in
`tests/test_parsers.py` pin the full structured output of every parser so a change
shows up as a reviewable diff rather than as an unexplained shift in metrics --
regenerate them with `pytest tests/test_parsers.py --update-golden` and read the
diff. Stripping repeated page headers alone reversed which retrieval
configuration won.
