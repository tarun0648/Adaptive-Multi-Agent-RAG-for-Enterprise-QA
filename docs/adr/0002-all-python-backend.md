# ADR 0002: All-Python backend, no Node service

- **Status:** Accepted
- **Date:** 2026-08-22
- **Phase:** 1

## Context

The obvious alternative architecture for this project is a split backend: Node or
TypeScript for the API and orchestration layer, Python for the ML-adjacent work
(embeddings, reranking, evaluation). That split is common in industry, and the
LangChain/LangGraph ecosystem has first-class support in both languages.

Everything ARGUS does on the critical path, however, is Python-shaped:

- `sentence-transformers` (bi-encoder, cross-encoder reranker) is Python-only,
  runs locally on CPU, and has no serious JS equivalent.
- The evaluation harness needs numpy/scipy for bootstrap confidence intervals,
  paired significance tests and effect sizes.
- LangGraph's Python implementation is the reference one.
- Tokenizers, PDF/DOCX parsing and BM25 all have mature Python libraries.

## Decision

The entire backend is Python 3.11 (FastAPI, SQLAlchemy 2.0 async, Pydantic v2).
There is no Node service. Node and npm exist in this repository solely to build
the React frontend, which is a static bundle served by nginx in production.

## Consequences

**Good.**

- One language, one dependency manager, one test runner, one type checker on the
  server side. On a twelve-phase solo build, the time not spent on a second
  toolchain is the dominant consideration.
- No inter-service boundary between the API and the ML work means no serialisation
  format to design, no version skew between two services, and no distributed
  failure mode to debug. Retrieval results move as Python objects, not JSON.
- The trace spans that the entire research result depends on are emitted from one
  process, so causality is unambiguous. A split backend would require distributed
  tracing to reconstruct what a single agent run did.

**Bad.**

- Python's async story is genuinely worse than Node's for I/O-bound fan-out, and
  the failure mode is nastier: a blocking call in an `async def` silently starves
  the whole event loop instead of erroring. This is a real risk given that
  embedding, reranking and PDF parsing are all CPU-bound and blocking. It is
  mitigated structurally -- blocking work goes to the arq worker or an explicit
  thread pool -- and enforced by ruff's `ASYNC` rules, but mitigation is not
  elimination and this remains the sharpest edge in the design.
- The GIL caps in-process CPU parallelism. Under load this becomes a horizontal
  scaling problem (more API replicas, more workers) rather than a vertical one.
  Phase 10's load test is expected to find this.
- It forgoes a demonstrable polyglot architecture, which some interviewers value.
  The counter-argument is that a split backend chosen for its appearance rather
  than a constraint is itself a finding about the engineer.

**Neutral.**

- If a genuine need for a second runtime appears later (a streaming gateway, say),
  the frontend build already establishes Node in the toolchain, so adding one is
  incremental rather than structural.
