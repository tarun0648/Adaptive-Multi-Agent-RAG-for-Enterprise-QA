"""Automatic audit rows for every row mutation, via SQLAlchemy's unit of work.

**This is the answer to "auditing must not be something a route can forget."**

The obvious implementations all fail that requirement:

* A decorator on route handlers is opt-in. The route added next month will not
  have it, and nothing will complain.
* HTTP middleware that audits every mutating request cannot see *what* changed,
  only that a POST happened -- so no before/after payload -- and it misses every
  mutation that does not arrive over HTTP (the arq worker, the seed script, a
  management command).
* Database triggers would be genuinely inescapable, but they cannot know which
  human caused the change; MySQL sees a connection, not a user.

Hooking the session's flush catches mutations at the only place they all pass
through: the unit of work. A model carrying the :class:`~argus.db.base.Auditable`
marker produces an audit row when it is inserted, updated or deleted, no matter
what code path did it. There is no way to write a mutation that opts out, short
of dropping to Core SQL -- which the route protection test would not catch, and
which is called out as a known limitation in ADR 0006.

Why two events rather than one: ``before_flush`` is where the change history is
still readable (SQLAlchemy discards it after the flush), but inserted rows do not
have their primary keys yet. ``after_flush`` has the keys. So the diff is
computed in the first and written in the second, and both run inside the caller's
transaction -- the audit row commits with the change it describes, or not at all.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import event, insert
from sqlalchemy.orm import Session, UOWTransaction
from sqlalchemy.orm.base import instance_state

from argus.audit.context import current_actor
from argus.db.base import Auditable
from argus.db.enums import AuditAction
from argus.db.models.audit import AuditLog

_PENDING_KEY = "argus_pending_audit"

# Never copied into an audit payload, on any model. `__audit_exclude__` handles
# the model-specific cases; this is the belt-and-braces list, so a column added
# later called `password_hash` is excluded before anyone remembers to say so.
GLOBAL_EXCLUDED_COLUMNS = frozenset(
    {"password_hash", "key_hash", "token_hash", "secret", "api_key"}
)


class _PendingAudit:
    """A change captured during before_flush, awaiting its primary key."""

    __slots__ = ("action", "before", "instance", "resource_type")

    def __init__(
        self,
        instance: Auditable,
        action: AuditAction,
        before: dict[str, Any] | None,
    ) -> None:
        self.instance = instance
        self.action = action
        self.before = before
        self.resource_type = instance.__audit_resource__


def _excluded(instance: Auditable) -> frozenset[str]:
    return GLOBAL_EXCLUDED_COLUMNS | instance.__audit_exclude__


def _snapshot(instance: Auditable) -> dict[str, Any]:
    """Current column values, minus anything sensitive."""
    state = instance_state(instance)
    excluded = _excluded(instance)
    snapshot: dict[str, Any] = {}
    for column in state.mapper.column_attrs:
        if column.key in excluded:
            continue
        snapshot[column.key] = _jsonable(getattr(instance, column.key))
    return snapshot


def _diff(instance: Auditable) -> tuple[dict[str, Any], dict[str, Any]]:
    """Old and new values for the columns that actually changed."""
    state = instance_state(instance)
    excluded = _excluded(instance)
    before: dict[str, Any] = {}
    after: dict[str, Any] = {}
    for column in state.mapper.column_attrs:
        if column.key in excluded:
            continue
        history = state.attrs[column.key].history
        if not history.has_changes():
            continue
        before[column.key] = _jsonable(history.deleted[0]) if history.deleted else None
        after[column.key] = _jsonable(history.added[0]) if history.added else None
    return before, after


def _jsonable(value: Any) -> Any:
    """Coerce a column value into something the JSON column can store."""
    if value is None or isinstance(value, str | int | float | bool):
        return value
    return str(value)


def _org_id_of(instance: Auditable) -> int | None:
    org_id = getattr(instance, "org_id", None)
    if isinstance(org_id, int):
        return org_id
    # Organization rows are their own tenant.
    if type(instance).__name__ == "Organization":
        identifier = getattr(instance, "id", None)
        return identifier if isinstance(identifier, int) else None
    return None


def _capture(session: Session, _context: Any, _instances: Any) -> None:
    """before_flush: record what changed, while the history is still readable."""
    pending: list[_PendingAudit] = []

    for instance in session.new:
        if isinstance(instance, Auditable):
            pending.append(_PendingAudit(instance, AuditAction.CREATE, None))

    for instance in session.dirty:
        if not isinstance(instance, Auditable) or not session.is_modified(instance):
            continue
        before, after = _diff(instance)
        if not after:
            # Touched but unchanged -- an audit row here would be noise.
            continue
        pending.append(_PendingAudit(instance, AuditAction.UPDATE, before))

    for instance in session.deleted:
        if isinstance(instance, Auditable):
            pending.append(_PendingAudit(instance, AuditAction.DELETE, _snapshot(instance)))

    if pending:
        session.info.setdefault(_PENDING_KEY, []).extend(pending)


def _write(session: Session, _flush_context: UOWTransaction) -> None:
    """after_flush: primary keys exist now, so the rows can be written."""
    pending: list[_PendingAudit] = session.info.pop(_PENDING_KEY, [])
    if not pending:
        return

    actor = current_actor()
    rows: list[dict[str, Any]] = []

    for change in pending:
        instance = change.instance
        if change.action is AuditAction.CREATE:
            before, after = None, _snapshot(instance)
        elif change.action is AuditAction.UPDATE:
            _, after_diff = _diff(instance)
            before, after = change.before, after_diff
        else:
            before, after = change.before, None

        resource_id = getattr(instance, "id", None)
        rows.append(
            {
                "org_id": _org_id_of(instance),
                "actor_user_id": actor.user_id if actor else None,
                "actor_email": actor.email if actor else None,
                "action": change.action,
                "resource_type": change.resource_type,
                "resource_id": str(resource_id) if resource_id is not None else None,
                "ip_address": actor.ip_address if actor else None,
                "user_agent": actor.user_agent if actor else None,
                "request_id": actor.request_id if actor else None,
                "before_json": before,
                "after_json": after,
                "context_json": None,
            }
        )

    # An executemany INSERT rather than session.add(): adding ORM objects during
    # after_flush would require another flush cycle and can recurse. This runs on
    # the same connection and inside the same transaction, so the audit rows are
    # atomic with the change they describe.
    session.execute(insert(AuditLog), rows)


def register_audit_listeners() -> None:
    """Attach the audit listeners to every Session in the process.

    Registered against the ``Session`` class, not an instance, so a session
    created anywhere -- a route, the worker, a test fixture -- is covered without
    having to remember. Idempotent: safe to call from both app startup and a test
    fixture.
    """
    if not event.contains(Session, "before_flush", _capture):
        event.listen(Session, "before_flush", _capture)
    if not event.contains(Session, "after_flush", _write):
        event.listen(Session, "after_flush", _write)


def unregister_audit_listeners() -> None:
    """Detach the listeners. Used by tests that assert they are what is working."""
    if event.contains(Session, "before_flush", _capture):
        event.remove(Session, "before_flush", _capture)
    if event.contains(Session, "after_flush", _write):
        event.remove(Session, "after_flush", _write)
