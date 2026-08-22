# ADR 0005: BIGINT primary keys, with authorization as the tenant boundary

- **Status:** Accepted
- **Date:** 2026-08-22
- **Phase:** 2

## Context

Every table needs a primary key, and in a multi-tenant system that key is
frequently exposed in URLs (`GET /documents/42`). Two options:

**Random UUIDs.** Ids are unguessable, so a caller cannot enumerate other
tenants' rows by counting, and row counts do not leak. The cost is real: InnoDB
clusters the table on its primary key, and inserting random values causes page
splits and index fragmentation. `trace_spans` and `document_chunks` will be the
largest tables here by an order of magnitude, and both are insert-heavy.

**Sequential BIGINTs.** Fast, compact, cache-friendly, and guessable. `/users/1`
tells you the system has at least one user; `/documents/8000` tells you roughly
how many documents exist.

A third option — BIGINT internally plus a separate public UUID on
externally-addressable rows — gets both properties at the cost of two identifiers
per table and a lookup indirection on every route.

## Decision

BIGINT autoincrement primary keys everywhere. No public UUID column.

The tenant boundary is enforced by **authorization**, not by id opacity: every
query filters on the `org_id` carried in the caller's verified token, and a
cross-tenant id returns **404 rather than 403** — so "not yours" and "does not
exist" are indistinguishable, and an enumerated id reveals nothing about whether
the row is real.

## Consequences

**Good.** The write-heavy tables stay fast and compact, which matters most for
exactly the tables that will grow. One identifier per row means routes, foreign
keys and debugging all stay simple. The security property that actually matters —
you cannot read another tenant's data — is proven by a test suite that probes
every addressable resource at every role in both directions, rather than resting
on ids being hard to guess.

**Bad, and worth stating plainly.** Sequential ids leak volume. A customer who
sees `/documents/4711` learns roughly how many documents the instance holds, and
a determined enumerator can measure growth over time by watching ids climb.
That is a genuine, if minor, information disclosure and this design accepts it.

**What would change for a real deployment.** Add a `public_id` UUID column to the
externally-addressable tables (organizations, users, documents, conversations),
index it, and address those resources by it in the API while keeping BIGINT
foreign keys internally. That is an additive migration and a change to route
lookups, deliberately deferred rather than overlooked.

**Revisit if** the project ever hosts more than one real customer, or if id
enumeration shows up as a finding in the Phase 10 security work.
