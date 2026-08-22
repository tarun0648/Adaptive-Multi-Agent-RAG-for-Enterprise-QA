"""Who is acting, carried out of band.

The audit listeners run inside SQLAlchemy's flush, several layers below the HTTP
handler, and they need to know which human caused the change. Threading an actor
argument down through every repository and service function would work, and would
also mean that the day someone forgets to pass it, the audit row is written
anonymously and nobody notices.

A ContextVar is set once per request and read wherever it is needed. It is
correct under asyncio (each task gets its own copy) and it degrades honestly:
when nothing set it -- a migration, a seed script, a background job -- the actor
is ``None`` and the audit row says so, rather than silently attributing the
change to whoever happened to be last.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True)
class AuditActor:
    """The identity and request metadata recorded on an audit row."""

    user_id: int | None
    email: str | None
    org_id: int | None
    ip_address: str | None = None
    user_agent: str | None = None
    request_id: str | None = None


audit_actor_var: ContextVar[AuditActor | None] = ContextVar("audit_actor", default=None)


def current_actor() -> AuditActor | None:
    """Return the actor for the current request or task, if any."""
    return audit_actor_var.get()


@contextmanager
def use_actor(actor: AuditActor | None) -> Iterator[None]:
    """Bind an actor for the duration of a block, restoring the previous one."""
    token = audit_actor_var.set(actor)
    try:
        yield
    finally:
        audit_actor_var.reset(token)
