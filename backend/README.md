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
  api/             middleware, exception handlers, routers
  db/              async SQLAlchemy engine + session factory
  cache/           Redis client
  vectorstore/     Qdrant client
  llm/             provider protocol + deterministic fake
```

Run the test suite from this directory with `make test` at the repository root,
which starts the ephemeral docker test stack first.
