# ADR 0003: A docker-compose test profile instead of testcontainers

- **Status:** Accepted
- **Date:** 2026-08-22
- **Phase:** 1

## Context

The Phase 1 brief allowed either testcontainers or a docker-compose test profile
for integration testing. Both give tests real MySQL, Redis and Qdrant rather than
mocks, which is non-negotiable here: the failure modes that matter in this
project -- connection pool behaviour, transaction isolation, Qdrant payload
filtering for access control -- do not exist against a mock.

The choice is about who owns the container lifecycle.

**testcontainers** starts containers from inside the test process. Tests are
self-contained: `pytest` alone is enough. The cost is that container startup
happens inside the test run (MySQL 8 takes 15-25 seconds to become healthy), the
test process needs Docker socket access, and the same images get started and
stopped repeatedly during a normal edit-run-edit loop.

**A compose test profile** keeps the containers outside the test process. They
are started once and reused across many runs.

## Decision

Use `infra/docker-compose.test.yml`: a separate stack on non-default ports
(13306/16379/16333), backed by tmpfs, with no API container. `make test` starts
it and waits for health before running `pytest`.

Three properties are load-bearing:

1. **Non-default ports.** Tests can never touch the development stack's data, and
   a running dev stack cannot pollute a test run. This matters more than it
   sounds given that a test fixture rolls back transactions -- pointed at a
   development database, that fixture would be rolling back real work.
2. **tmpfs, not volumes.** State cannot survive a run. A suite that only passes
   against a warm volume is not a suite; this makes that failure impossible
   rather than unlikely.
3. **No API container.** Tests drive the app in-process over httpx's ASGI
   transport, which is faster than HTTP over a socket and lets a test patch
   internals (`monkeypatch` on a dependency ping) that an external container
   would hide.

## Consequences

**Good.** The inner loop is fast: containers start once and a full 135-test run
finishes in about one second. The same compose file runs locally and describes
what CI's service containers must provide, so "works on my machine" and "works in
CI" have a single source of truth. No Docker socket access is needed from the
test process.

**Bad.** `pytest` alone is no longer sufficient -- a contributor who runs it
without the stack gets connection errors, and the error message does not say
"run `make test-up`". This is a real papercut and the honest cost of the choice.
State can in principle leak *within* a single run (though tmpfs plus the
transaction-rollback and per-test-collection fixtures make this hard), whereas
testcontainers would give a guaranteed-fresh container per session.

**Revisit if.** The suite grows to the point where cross-test interference becomes
a recurring debugging cost, or the project gains contributors for whom the
implicit "start the stack first" step is a genuine barrier. testcontainers
remains a drop-in replacement at the conftest level -- the fixtures are the only
thing that would change.
