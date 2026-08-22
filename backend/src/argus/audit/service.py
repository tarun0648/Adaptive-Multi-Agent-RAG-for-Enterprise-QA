"""Explicit audit records for things that are not row mutations.

The listeners in :mod:`argus.audit.listeners` cover every insert, update and
delete automatically. They cannot cover events with no row change behind them --
a successful login, a failed login, a question asked, a permission denial -- and
those are exactly the events an auditor asks about first. This module records
those.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from argus.audit.context import AuditActor, current_actor
from argus.db.enums import AuditAction
from argus.db.models.audit import AuditLog


def build_event(
    *,
    action: AuditAction,
    resource_type: str,
    resource_id: str | None = None,
    actor: AuditActor | None = None,
    org_id: int | None = None,
    before: dict[str, Any] | None = None,
    after: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> AuditLog:
    """Construct an audit row without persisting it."""
    resolved = actor or current_actor()
    return AuditLog(
        org_id=org_id if org_id is not None else (resolved.org_id if resolved else None),
        actor_user_id=resolved.user_id if resolved else None,
        actor_email=resolved.email if resolved else None,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        ip_address=resolved.ip_address if resolved else None,
        user_agent=resolved.user_agent if resolved else None,
        request_id=resolved.request_id if resolved else None,
        before_json=before,
        after_json=after,
        context_json=context,
    )


async def record_event(
    session: AsyncSession,
    *,
    action: AuditAction,
    resource_type: str,
    resource_id: str | None = None,
    actor: AuditActor | None = None,
    org_id: int | None = None,
    before: dict[str, Any] | None = None,
    after: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> AuditLog:
    """Add an audit row to ``session``.

    Added, not committed. The audit record joins the caller's transaction so it
    lands only if the action it describes lands -- an audit log full of events
    that were rolled back is worse than no audit log.
    """
    event = build_event(
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        actor=actor,
        org_id=org_id,
        before=before,
        after=after,
        context=context,
    )
    session.add(event)
    return event
