"""Authorization.

Two distinct mechanisms live here, and keeping them distinct is the point:

* **Capabilities** are static and role-derived: "may an auditor read the audit
  log?". They answer questions about *kinds* of resource and are checked before
  a route body runs, by :func:`require_permission`.
* **Scopes** are dynamic and row-level: "which employees' expenses may this
  manager see?", "which documents may this user retrieve?". They answer questions
  about *specific rows* and are applied inside the query.

A system with only the first leaks every row of a resource type the role can
touch. A system with only the second has no cheap way to reject a request before
doing work. Both are needed, and conflating them into one "permission" concept is
how row-level checks end up forgotten.
"""

from argus.permissions.capabilities import (
    ROLE_CAPABILITIES,
    Capability,
    capabilities_for,
    role_has,
)
from argus.permissions.dependencies import CurrentUser, require_permission
from argus.permissions.scope import (
    AccessScope,
    DataScope,
    data_scope_for,
    resolve_document_access,
    visible_employee_ids,
)

__all__ = [
    "ROLE_CAPABILITIES",
    "AccessScope",
    "Capability",
    "CurrentUser",
    "DataScope",
    "capabilities_for",
    "data_scope_for",
    "require_permission",
    "resolve_document_access",
    "role_has",
    "visible_employee_ids",
]
