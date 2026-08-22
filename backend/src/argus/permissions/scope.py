"""Row-level scoping: which specific rows may this user see?

Two independent scopes, because the two resource families answer the question
differently.

**HR data** is scoped by the management chain. An employee sees their own rows, a
manager sees theirs plus their direct reports', an admin or auditor sees the
whole organisation.

**Documents** are scoped by grants in the ``permissions`` table. The resolution
below collapses a user's grants into the smallest description that still answers
"may they see this chunk?": an org-wide flag, a set of document ids, and a set of
tags.

That shape is not arbitrary -- it is chosen so Phase 3 can turn it into a Qdrant
payload filter without another database round trip during retrieval::

    Filter(must=[FieldCondition(key="org_id", match=MatchValue(value=scope.org_id))],
           should=[FieldCondition(key="document_id",
                                  match=MatchAny(any=list(scope.document_ids))),
                   FieldCondition(key="tags",
                                  match=MatchAny(any=list(scope.tags)))])

with the ``should`` clause omitted entirely when ``all_documents`` is set, and
the whole search skipped when the scope is empty. Filtering *before* the vector
search rather than after is what makes "a user can never retrieve a chunk they
lack permission for" true at any ``k``, rather than true for small ``k`` and
quietly false for large ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from argus.db.enums import PermissionAction, ResourceType, Role, SubjectType
from argus.db.models.business import Employee
from argus.db.models.permission import Permission
from argus.db.models.user import User


class DataScope(StrEnum):
    """How much of the HR domain a role may see."""

    SELF = "self"
    TEAM = "team"
    ORGANISATION = "organisation"


_ROLE_DATA_SCOPE = {
    Role.ADMIN: DataScope.ORGANISATION,
    Role.AUDITOR: DataScope.ORGANISATION,
    Role.MANAGER: DataScope.TEAM,
    Role.EMPLOYEE: DataScope.SELF,
}


def data_scope_for(role: Role) -> DataScope:
    """The HR data scope implied by a role."""
    return _ROLE_DATA_SCOPE[role]


@dataclass(frozen=True)
class AccessScope:
    """The set of documents a user may read, in filter-ready form."""

    org_id: int
    all_documents: bool = False
    document_ids: frozenset[int] = field(default_factory=frozenset)
    tags: frozenset[str] = field(default_factory=frozenset)

    @property
    def is_empty(self) -> bool:
        """True when the user may read nothing at all.

        Worth checking explicitly: an empty scope must short-circuit to "no
        results", never fall through to an unfiltered search.
        """
        return not self.all_documents and not self.document_ids and not self.tags

    def allows(self, *, document_id: int, tags: frozenset[str] | set[str]) -> bool:
        """Whether a specific document is readable under this scope."""
        if self.all_documents:
            return True
        if document_id in self.document_ids:
            return True
        return bool(self.tags & frozenset(tags))


READ_ACTIONS = (
    PermissionAction.READ,
    PermissionAction.WRITE,
    PermissionAction.DELETE,
    PermissionAction.MANAGE,
)


async def resolve_document_access(
    session: AsyncSession,
    user: User,
    *,
    actions: tuple[PermissionAction, ...] = READ_ACTIONS,
) -> AccessScope:
    """Collapse a user's grants into a single readable scope.

    Grants attached to the user and grants attached to their role are unioned;
    expired grants are excluded here rather than by a cleanup job, so a lapsed
    grant stops working the moment it lapses.
    """
    now = datetime.now(UTC)
    rows = (
        (
            await session.execute(
                select(Permission).where(
                    Permission.org_id == user.org_id,
                    Permission.action.in_(actions),
                    or_(
                        Permission.expires_at.is_(None),
                        Permission.expires_at > now,
                    ),
                    or_(
                        (Permission.subject_type == SubjectType.USER)
                        & (Permission.subject_user_id == user.id),
                        (Permission.subject_type == SubjectType.ROLE)
                        & (Permission.subject_role == user.role),
                    ),
                )
            )
        )
        .scalars()
        .all()
    )

    all_documents = False
    document_ids: set[int] = set()
    tags: set[str] = set()

    for row in rows:
        if row.resource_type is ResourceType.ORGANISATION:
            all_documents = True
        elif row.resource_type is ResourceType.DOCUMENT and row.resource_document_id is not None:
            document_ids.add(row.resource_document_id)
        elif row.resource_type is ResourceType.TAG and row.resource_tag is not None:
            tags.add(row.resource_tag)

    return AccessScope(
        org_id=user.org_id,
        all_documents=all_documents,
        document_ids=frozenset(document_ids),
        tags=frozenset(tags),
    )


async def visible_employee_ids(session: AsyncSession, user: User) -> frozenset[int] | None:
    """Employee rows this user may see, or ``None`` meaning "the whole org".

    ``None`` rather than "every id in the organisation" so that a caller can turn
    an org-wide scope into no WHERE clause at all instead of an ``IN`` list with
    two hundred entries in it.
    """
    scope = data_scope_for(user.role)
    if scope is DataScope.ORGANISATION:
        return None

    own = (
        await session.execute(
            select(Employee.id).where(Employee.org_id == user.org_id, Employee.user_id == user.id)
        )
    ).scalar_one_or_none()

    if own is None:
        # A login with no HR record (an admin service account, say) sees no HR
        # rows under a self/team scope. Empty, not unrestricted.
        return frozenset()

    if scope is DataScope.SELF:
        return frozenset({own})

    reports = (
        (
            await session.execute(
                select(Employee.id).where(
                    Employee.org_id == user.org_id, Employee.manager_id == own
                )
            )
        )
        .scalars()
        .all()
    )
    return frozenset({own, *reports})
