# ADR 0006: Audit at the unit of work, not at the route

- **Status:** Accepted
- **Date:** 2026-08-22
- **Phase:** 2

## Context

The requirement was that auditing "must not be something a route can forget" —
enforced structurally rather than by discipline. Four candidate mechanisms:

1. **A decorator on route handlers.** Opt-in. The route added next month will not
   have it, and nothing will complain. This is the mechanism the requirement
   exists to rule out.
2. **HTTP middleware auditing every mutating request.** Structural for HTTP, but
   it sees only that a `POST` happened, not what changed — so no before/after —
   and it misses every mutation that does not arrive over HTTP: the arq worker in
   Phase 3, the seed script, a management command.
3. **Database triggers.** Genuinely inescapable, and blind to identity. MySQL
   sees a connection, not a person, so every row would say "argus" did it.
4. **SQLAlchemy session events.** Hooks the unit of work — the one place every
   ORM mutation passes through, whatever called it.

## Decision

Three layers, each covering what the others cannot.

**Row changes are captured by session events.** `before_flush` computes the
before/after diff while SQLAlchemy still has the attribute history; `after_flush`
writes the rows, because inserted objects do not have primary keys until the
flush completes. Both run inside the caller's transaction, so an audit row commits
with the change it describes or not at all. Listeners are attached to the
`Session` *class*, so a session created anywhere is covered.

Only models marked with the `Auditable` mixin are captured, and `__audit_exclude__`
plus a global exclusion list keep password and token hashes out of the payload.
An audit log that records the secrets it was protecting is a vulnerability, not a
control.

**Identity travels in a ContextVar.** The listeners run several layers below the
HTTP handler. Threading an actor argument through every function would work until
someone forgot, at which point the row would be written anonymously and nobody
would notice. A ContextVar set once per request is correct under asyncio and
degrades honestly: a seed script has no actor, and the row says so.

**Events without a row change are recorded explicitly.** Logins, failed logins,
logouts, token reuse, permission denials and (in Phase 5) questions asked have no
mutation to hook. `record_event()` writes those.

**The table is append-only at the database.** Migration `a1b2c3d4e5f6` installs
`BEFORE UPDATE` and `BEFORE DELETE` triggers that raise SQLSTATE 45000, so audit
rows cannot be altered by the application, by a future migration, or by anyone
with a MySQL prompt.

## Consequences

**Good.** There is no way to write an ORM mutation that escapes auditing, and the
audit test proves it by mutating through a bare session with no route, no
middleware and no decorator involved. Before/after payloads are real column diffs.
Audit rows are transactionally consistent with the changes they describe.

**Bad.**

- **Core SQL bypasses it entirely.** `session.execute(update(User)...)` does not
  go through the unit of work and produces no audit row. This is a real hole. It
  is mitigated by convention (the codebase mutates through the ORM) rather than
  by enforcement, and the honest answer is that only database triggers would close
  it — at the cost of losing the actor. Bulk operations added later must audit
  themselves explicitly.
- **A cost on every flush.** Computing diffs adds work proportional to the number
  of changed objects. Negligible at this scale; worth measuring in Phase 10's load
  test before it is assumed.
- **Two writes for one action.** A route that mutates a row *and* records an
  explicit event produces two audit rows. That is why `Message` is deliberately
  not `Auditable` — the act of asking is recorded once, as `question_asked`.

**A subtlety that caused a real bug.** Security events written during a *failing*
request are rolled back with it. Failed logins and refresh-token reuse both write
something that must outlive the failure — an audit row, and for reuse the
revocation of the whole token family. Reuse detection returned 401 and looked
correct while leaving the stolen family live. The auth routes now commit
explicitly before re-raising, and both halves are asserted by tests.
