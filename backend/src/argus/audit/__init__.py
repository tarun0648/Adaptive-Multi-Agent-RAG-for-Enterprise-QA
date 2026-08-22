"""Audit trail.

Auditing in ARGUS is structural, not something a route opts into. See
:mod:`argus.audit.listeners` for how, and why that choice was made.
"""

from argus.audit.context import AuditActor, audit_actor_var, current_actor, use_actor
from argus.audit.listeners import register_audit_listeners
from argus.audit.service import record_event

__all__ = [
    "AuditActor",
    "audit_actor_var",
    "current_actor",
    "record_event",
    "register_audit_listeners",
    "use_actor",
]
