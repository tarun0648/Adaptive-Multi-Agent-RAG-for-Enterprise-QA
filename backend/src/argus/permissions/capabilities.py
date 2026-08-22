"""Static, role-derived capabilities.

Named ``Capability`` rather than ``Permission`` on purpose: a
:class:`argus.db.models.permission.Permission` row is a *dynamic grant* on a
specific document or tag, stored in the database and editable at runtime. A
capability is a *static ability* implied by a role and fixed in code. Giving both
the same name is how a reviewer ends up unsure which one is enforcing a rule.

The mapping below is deliberately data, not scattered ``if role == ...`` checks,
so the whole authorization surface can be read in one screen and asserted against
in one parametrised test.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType

from argus.db.enums import Role


class Capability(StrEnum):
    """An action a role may perform on a kind of resource."""

    ORG_READ = "org:read"

    USERS_READ = "users:read"
    USERS_WRITE = "users:write"

    DOCUMENTS_READ = "documents:read"
    DOCUMENTS_WRITE = "documents:write"
    DOCUMENTS_DELETE = "documents:delete"

    PERMISSIONS_READ = "permissions:read"
    PERMISSIONS_MANAGE = "permissions:manage"

    CONVERSATIONS_READ = "conversations:read"
    CONVERSATIONS_WRITE = "conversations:write"

    AUDIT_READ = "audit:read"
    TRACES_READ = "traces:read"

    HR_READ = "hr:read"
    HR_WRITE = "hr:write"

    EXPENSES_READ = "expenses:read"
    EXPENSES_APPROVE = "expenses:approve"

    TICKETS_READ = "tickets:read"

    TOOLS_APPROVE = "tools:approve"


_ADMIN: frozenset[Capability] = frozenset(Capability)

_AUDITOR: frozenset[Capability] = frozenset(
    {
        # Read everything, change nothing. An auditor with write access is not an
        # auditor -- they can edit the thing they are meant to be checking.
        Capability.ORG_READ,
        Capability.USERS_READ,
        Capability.DOCUMENTS_READ,
        Capability.PERMISSIONS_READ,
        Capability.CONVERSATIONS_READ,
        Capability.AUDIT_READ,
        Capability.TRACES_READ,
        Capability.HR_READ,
        Capability.EXPENSES_READ,
        Capability.TICKETS_READ,
    }
)

_MANAGER: frozenset[Capability] = frozenset(
    {
        Capability.ORG_READ,
        Capability.USERS_READ,
        Capability.DOCUMENTS_READ,
        Capability.CONVERSATIONS_READ,
        Capability.CONVERSATIONS_WRITE,
        Capability.TRACES_READ,
        Capability.HR_READ,
        Capability.EXPENSES_READ,
        # The one write a manager has: approving their reports' expenses. Scoped
        # to their team by DataScope.TEAM, not by this capability.
        Capability.EXPENSES_APPROVE,
        Capability.TICKETS_READ,
        Capability.TOOLS_APPROVE,
    }
)

_EMPLOYEE: frozenset[Capability] = frozenset(
    {
        Capability.ORG_READ,
        Capability.DOCUMENTS_READ,
        Capability.CONVERSATIONS_READ,
        Capability.CONVERSATIONS_WRITE,
        Capability.HR_READ,
        Capability.EXPENSES_READ,
        Capability.TICKETS_READ,
    }
)

ROLE_CAPABILITIES: Mapping[Role, frozenset[Capability]] = MappingProxyType(
    {
        Role.ADMIN: _ADMIN,
        Role.AUDITOR: _AUDITOR,
        Role.MANAGER: _MANAGER,
        Role.EMPLOYEE: _EMPLOYEE,
    }
)


def capabilities_for(role: Role) -> frozenset[Capability]:
    """Every capability the role carries."""
    return ROLE_CAPABILITIES[role]


def role_has(role: Role, capability: Capability) -> bool:
    """Whether ``role`` carries ``capability``."""
    return capability in ROLE_CAPABILITIES[role]
