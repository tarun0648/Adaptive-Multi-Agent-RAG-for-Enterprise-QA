"""Read and write endpoints for every tenant-scoped resource.

Grouped in one module rather than split per resource because the interesting
content is identical everywhere and worth seeing side by side: every query filters
on ``org_id`` from the authenticated user's token, never from a path or query
parameter. A caller cannot ask for another tenant's data because there is no
parameter through which to ask.

Cross-tenant lookups return 404, not 403. A 403 confirms the row exists, which
turns id enumeration into a tenant-wide existence oracle -- so "not yours" and
"not there" are deliberately indistinguishable.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy import Select, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from argus.db.enums import (
    ArchitectureName,
    AuditAction,
    DocumentStatus,
    ExpenseStatus,
    LeaveType,
    MessageRole,
    Role,
    TicketPriority,
    TicketStatus,
)
from argus.db.models.audit import AuditLog
from argus.db.models.business import Department, Employee, Expense, LeaveBalance, Ticket
from argus.db.models.conversation import Conversation, Message
from argus.db.models.document import Document
from argus.db.models.organization import Organization
from argus.db.models.permission import Permission
from argus.db.models.user import User
from argus.db.session import SessionDep
from argus.errors import NotFoundError
from argus.permissions.capabilities import Capability
from argus.permissions.dependencies import require_permission
from argus.permissions.scope import resolve_document_access, visible_employee_ids

router = APIRouter(tags=["resources"])

PageSize = Annotated[int, Query(ge=1, le=200)]
Offset = Annotated[int, Query(ge=0)]


class Page(BaseModel):
    """Envelope for a listing."""

    total: int
    items: list[Any]


async def _count(session: AsyncSession, statement: Select[Any]) -> int:
    subquery = statement.order_by(None).subquery()
    total = await session.execute(select(func.count()).select_from(subquery))
    return int(total.scalar_one())


# --------------------------------------------------------------------------
# Organisation
# --------------------------------------------------------------------------


class OrganizationOut(BaseModel):
    """An organisation."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    slug: str
    is_active: bool


@router.get("/organizations/me", response_model=OrganizationOut)
async def read_own_organization(
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.ORG_READ))],
) -> Organization:
    """Return the caller's own organisation.

    There is no ``/organizations/{id}`` by design: a tenant has exactly one
    organisation it may read, and offering a lookup by id would create a route
    whose only job is to reject other people's ids.
    """
    org = (
        await session.execute(select(Organization).where(Organization.id == user.org_id))
    ).scalar_one_or_none()
    if org is None:
        raise NotFoundError("Organisation not found.")
    return org


# --------------------------------------------------------------------------
# Users
# --------------------------------------------------------------------------


class UserOut(BaseModel):
    """A user account."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    org_id: int
    email: str
    full_name: str
    role: Role
    is_active: bool


class UserUpdate(BaseModel):
    """Fields an admin may change on a user."""

    is_active: bool | None = None
    role: Role | None = None


@router.get("/users", response_model=Page)
async def list_users(
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.USERS_READ))],
    limit: PageSize = 50,
    offset: Offset = 0,
) -> Page:
    """List users in the caller's organisation."""
    statement = select(User).where(User.org_id == user.org_id).order_by(User.id)
    total = await _count(session, statement)
    rows = (await session.execute(statement.limit(limit).offset(offset))).scalars().all()
    return Page(total=total, items=[UserOut.model_validate(r) for r in rows])


@router.get("/users/{user_id}", response_model=UserOut)
async def read_user(
    user_id: int,
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.USERS_READ))],
) -> User:
    """Read one user from the caller's organisation."""
    row = (
        await session.execute(select(User).where(User.id == user_id, User.org_id == user.org_id))
    ).scalar_one_or_none()
    if row is None:
        raise NotFoundError("User not found.")
    return row


@router.patch("/users/{user_id}", response_model=UserOut)
async def update_user(
    user_id: int,
    payload: UserUpdate,
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.USERS_WRITE))],
) -> User:
    """Activate, deactivate or re-role a user.

    No explicit audit call: ``User`` is Auditable, so the flush listeners write
    the before/after row automatically. That is the whole point of hooking the
    unit of work rather than the route.
    """
    row = (
        await session.execute(select(User).where(User.id == user_id, User.org_id == user.org_id))
    ).scalar_one_or_none()
    if row is None:
        raise NotFoundError("User not found.")
    if payload.is_active is not None:
        row.is_active = payload.is_active
    if payload.role is not None:
        row.role = payload.role
    await session.commit()
    await session.refresh(row)
    return row


# --------------------------------------------------------------------------
# Documents
# --------------------------------------------------------------------------


class DocumentOut(BaseModel):
    """Document metadata. Content and chunks arrive in Phase 3."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    org_id: int
    filename: str
    mime_type: str
    size_bytes: int
    sha256: str
    status: DocumentStatus
    page_count: int | None
    chunk_count: int | None
    ingestion_error: str | None


@router.get("/documents", response_model=Page)
async def list_documents(
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.DOCUMENTS_READ))],
    limit: PageSize = 50,
    offset: Offset = 0,
) -> Page:
    """List documents the caller is permitted to see.

    Filtered by the caller's resolved :class:`~argus.permissions.scope.AccessScope`
    -- the same object Phase 3 turns into a Qdrant payload filter, so the answer
    to "what may I see" is computed in exactly one place for both listing and
    retrieval.
    """
    scope = await resolve_document_access(session, user)
    if scope.is_empty:
        return Page(total=0, items=[])

    statement = select(Document).where(Document.org_id == user.org_id)
    if not scope.all_documents:
        from argus.db.models.document import DocumentTag

        tagged = select(DocumentTag.document_id).where(
            DocumentTag.org_id == user.org_id,
            DocumentTag.tag.in_(scope.tags),
        )
        statement = statement.where(Document.id.in_(scope.document_ids) | Document.id.in_(tagged))
    statement = statement.order_by(Document.id)

    total = await _count(session, statement)
    rows = (await session.execute(statement.limit(limit).offset(offset))).scalars().all()
    return Page(total=total, items=[DocumentOut.model_validate(r) for r in rows])


@router.get("/documents/{document_id}", response_model=DocumentOut)
async def read_document(
    document_id: int,
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.DOCUMENTS_READ))],
) -> Document:
    """Read one document's metadata, if the caller is permitted to."""
    from argus.db.models.document import DocumentTag

    row = (
        await session.execute(
            select(Document).where(Document.id == document_id, Document.org_id == user.org_id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise NotFoundError("Document not found.")

    scope = await resolve_document_access(session, user)
    tags = set(
        (await session.execute(select(DocumentTag.tag).where(DocumentTag.document_id == row.id)))
        .scalars()
        .all()
    )
    if not scope.allows(document_id=row.id, tags=tags):
        # Not 403: revealing that a document exists but is off-limits is itself
        # a disclosure about the organisation's corpus.
        raise NotFoundError("Document not found.")
    return row


# --------------------------------------------------------------------------
# Permissions
# --------------------------------------------------------------------------


class PermissionOut(BaseModel):
    """A permission grant."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    org_id: int
    subject_type: str
    subject_user_id: int | None
    subject_role: Role | None
    resource_type: str
    resource_document_id: int | None
    resource_tag: str | None
    action: str


@router.get("/permissions", response_model=Page)
async def list_permissions(
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.PERMISSIONS_READ))],
    limit: PageSize = 50,
    offset: Offset = 0,
) -> Page:
    """List permission grants in the caller's organisation."""
    statement = select(Permission).where(Permission.org_id == user.org_id).order_by(Permission.id)
    total = await _count(session, statement)
    rows = (await session.execute(statement.limit(limit).offset(offset))).scalars().all()
    return Page(total=total, items=[PermissionOut.model_validate(r) for r in rows])


# --------------------------------------------------------------------------
# Conversations
# --------------------------------------------------------------------------


class ConversationOut(BaseModel):
    """A conversation."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    org_id: int
    user_id: int
    title: str
    architecture: ArchitectureName
    created_at: datetime


class ConversationCreate(BaseModel):
    """A new conversation."""

    title: str
    architecture: ArchitectureName = ArchitectureName.STANDARD_RAG


class MessageOut(BaseModel):
    """A message within a conversation."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    conversation_id: int
    role: MessageRole
    content: str
    confidence: float | None
    cost_usd: float | None
    trace_id: str | None
    created_at: datetime


def _conversation_scope(statement: Select[Any], user: User) -> Select[Any]:
    """Restrict a conversation query to what this role may see.

    Admins and auditors see the organisation's conversations; everyone else sees
    only their own. Conversations contain the questions people asked, which is
    sensitive in a way a document list is not.
    """
    statement = statement.where(Conversation.org_id == user.org_id)
    if user.role not in (Role.ADMIN, Role.AUDITOR):
        statement = statement.where(Conversation.user_id == user.id)
    return statement


@router.get("/conversations", response_model=Page)
async def list_conversations(
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.CONVERSATIONS_READ))],
    limit: PageSize = 50,
    offset: Offset = 0,
) -> Page:
    """List conversations visible to the caller."""
    statement = _conversation_scope(select(Conversation), user).order_by(Conversation.id)
    total = await _count(session, statement)
    rows = (await session.execute(statement.limit(limit).offset(offset))).scalars().all()
    return Page(total=total, items=[ConversationOut.model_validate(r) for r in rows])


@router.post(
    "/conversations",
    response_model=ConversationOut,
    status_code=status.HTTP_201_CREATED,
)
async def create_conversation(
    payload: ConversationCreate,
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.CONVERSATIONS_WRITE))],
) -> Conversation:
    """Start a conversation. Asking questions in it arrives in Phase 5."""
    conversation = Conversation(
        org_id=user.org_id,
        user_id=user.id,
        title=payload.title,
        architecture=payload.architecture,
    )
    session.add(conversation)
    await session.commit()
    await session.refresh(conversation)
    return conversation


@router.get("/conversations/{conversation_id}", response_model=ConversationOut)
async def read_conversation(
    conversation_id: int,
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.CONVERSATIONS_READ))],
) -> Conversation:
    """Read one conversation."""
    statement = _conversation_scope(
        select(Conversation).where(Conversation.id == conversation_id), user
    )
    row: Conversation | None = (await session.execute(statement)).scalar_one_or_none()
    if row is None:
        raise NotFoundError("Conversation not found.")
    return row


@router.get("/conversations/{conversation_id}/messages", response_model=Page)
async def list_messages(
    conversation_id: int,
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.CONVERSATIONS_READ))],
    limit: PageSize = 100,
    offset: Offset = 0,
) -> Page:
    """List a conversation's messages.

    The parent conversation is authorized first; without that, a message listing
    keyed only on ``conversation_id`` would happily serve another tenant's turns.
    """
    parent = (
        await session.execute(
            _conversation_scope(
                select(Conversation).where(Conversation.id == conversation_id), user
            )
        )
    ).scalar_one_or_none()
    if parent is None:
        raise NotFoundError("Conversation not found.")

    statement = (
        select(Message)
        .where(Message.conversation_id == parent.id, Message.org_id == user.org_id)
        .order_by(Message.id)
    )
    total = await _count(session, statement)
    rows = (await session.execute(statement.limit(limit).offset(offset))).scalars().all()
    return Page(total=total, items=[MessageOut.model_validate(r) for r in rows])


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(
    conversation_id: int,
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.CONVERSATIONS_WRITE))],
) -> None:
    """Delete one of the caller's own conversations."""
    row = (
        await session.execute(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.org_id == user.org_id,
                Conversation.user_id == user.id,
            )
        )
    ).scalar_one_or_none()
    if row is None:
        raise NotFoundError("Conversation not found.")
    await session.delete(row)
    await session.commit()


# --------------------------------------------------------------------------
# Audit log
# --------------------------------------------------------------------------


class AuditLogOut(BaseModel):
    """One audit entry."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    org_id: int | None
    actor_user_id: int | None
    actor_email: str | None
    action: AuditAction
    resource_type: str
    resource_id: str | None
    ip_address: str | None
    request_id: str | None
    created_at: datetime


@router.get("/audit-log", response_model=Page)
async def list_audit_log(
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.AUDIT_READ))],
    limit: PageSize = 50,
    offset: Offset = 0,
    action: AuditAction | None = None,
    resource_type: str | None = None,
) -> Page:
    """Read the audit log for the caller's organisation, newest first."""
    statement = select(AuditLog).where(AuditLog.org_id == user.org_id)
    if action is not None:
        statement = statement.where(AuditLog.action == action)
    if resource_type is not None:
        statement = statement.where(AuditLog.resource_type == resource_type)
    statement = statement.order_by(AuditLog.id.desc())

    total = await _count(session, statement)
    rows = (await session.execute(statement.limit(limit).offset(offset))).scalars().all()
    return Page(total=total, items=[AuditLogOut.model_validate(r) for r in rows])


# --------------------------------------------------------------------------
# HR domain
# --------------------------------------------------------------------------


class DepartmentOut(BaseModel):
    """A department."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    org_id: int
    name: str
    cost_center: str
    location: str
    head_employee_id: int | None


class EmployeeOut(BaseModel):
    """An employee record."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    org_id: int
    employee_number: str
    first_name: str
    last_name: str
    work_email: str
    job_title: str
    department_id: int | None
    manager_id: int | None
    hire_date: date
    termination_date: date | None


class LeaveBalanceOut(BaseModel):
    """Leave entitlement and usage."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    employee_id: int
    leave_type: LeaveType
    year: int
    entitled_days: int
    taken_days: int
    carried_over_days: int


class ExpenseOut(BaseModel):
    """An expense claim."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    employee_id: int
    category: str
    description: str
    amount_cents: int
    currency: str
    status: ExpenseStatus
    submitted_at: datetime


class TicketOut(BaseModel):
    """A support ticket."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    requester_employee_id: int
    assignee_employee_id: int | None
    category: str
    priority: TicketPriority
    status: TicketStatus
    subject: str
    opened_at: datetime
    resolved_at: datetime | None


@router.get("/departments", response_model=Page)
async def list_departments(
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.HR_READ))],
    limit: PageSize = 50,
    offset: Offset = 0,
) -> Page:
    """List departments in the caller's organisation."""
    statement = select(Department).where(Department.org_id == user.org_id).order_by(Department.id)
    total = await _count(session, statement)
    rows = (await session.execute(statement.limit(limit).offset(offset))).scalars().all()
    return Page(total=total, items=[DepartmentOut.model_validate(r) for r in rows])


@router.get("/employees", response_model=Page)
async def list_employees(
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.HR_READ))],
    limit: PageSize = 50,
    offset: Offset = 0,
) -> Page:
    """List employees the caller may see.

    Row-level: an employee sees themselves, a manager sees themselves plus direct
    reports, an admin or auditor sees the organisation. Without this, ``hr:read``
    alone would hand every employee the whole staff directory including salaries.
    """
    visible = await visible_employee_ids(session, user)
    statement = select(Employee).where(Employee.org_id == user.org_id)
    if visible is not None:
        if not visible:
            return Page(total=0, items=[])
        statement = statement.where(Employee.id.in_(visible))
    statement = statement.order_by(Employee.id)

    total = await _count(session, statement)
    rows = (await session.execute(statement.limit(limit).offset(offset))).scalars().all()
    return Page(total=total, items=[EmployeeOut.model_validate(r) for r in rows])


@router.get("/employees/{employee_id}", response_model=EmployeeOut)
async def read_employee(
    employee_id: int,
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.HR_READ))],
) -> Employee:
    """Read one employee record the caller may see."""
    visible = await visible_employee_ids(session, user)
    if visible is not None and employee_id not in visible:
        raise NotFoundError("Employee not found.")
    row = (
        await session.execute(
            select(Employee).where(Employee.id == employee_id, Employee.org_id == user.org_id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise NotFoundError("Employee not found.")
    return row


@router.get("/leave-balances", response_model=Page)
async def list_leave_balances(
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.HR_READ))],
    limit: PageSize = 50,
    offset: Offset = 0,
) -> Page:
    """List leave balances the caller may see."""
    visible = await visible_employee_ids(session, user)
    statement = select(LeaveBalance).where(LeaveBalance.org_id == user.org_id)
    if visible is not None:
        if not visible:
            return Page(total=0, items=[])
        statement = statement.where(LeaveBalance.employee_id.in_(visible))
    statement = statement.order_by(LeaveBalance.id)

    total = await _count(session, statement)
    rows = (await session.execute(statement.limit(limit).offset(offset))).scalars().all()
    return Page(total=total, items=[LeaveBalanceOut.model_validate(r) for r in rows])


@router.get("/expenses", response_model=Page)
async def list_expenses(
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.EXPENSES_READ))],
    limit: PageSize = 50,
    offset: Offset = 0,
    expense_status: ExpenseStatus | None = None,
) -> Page:
    """List expense claims the caller may see."""
    visible = await visible_employee_ids(session, user)
    statement = select(Expense).where(Expense.org_id == user.org_id)
    if visible is not None:
        if not visible:
            return Page(total=0, items=[])
        statement = statement.where(Expense.employee_id.in_(visible))
    if expense_status is not None:
        statement = statement.where(Expense.status == expense_status)
    statement = statement.order_by(Expense.id)

    total = await _count(session, statement)
    rows = (await session.execute(statement.limit(limit).offset(offset))).scalars().all()
    return Page(total=total, items=[ExpenseOut.model_validate(r) for r in rows])


@router.get("/tickets", response_model=Page)
async def list_tickets(
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.TICKETS_READ))],
    limit: PageSize = 50,
    offset: Offset = 0,
    ticket_status: TicketStatus | None = None,
) -> Page:
    """List support tickets the caller may see."""
    visible = await visible_employee_ids(session, user)
    statement = select(Ticket).where(Ticket.org_id == user.org_id)
    if visible is not None:
        if not visible:
            return Page(total=0, items=[])
        statement = statement.where(Ticket.requester_employee_id.in_(visible))
    if ticket_status is not None:
        statement = statement.where(Ticket.status == ticket_status)
    statement = statement.order_by(Ticket.id)

    total = await _count(session, statement)
    rows = (await session.execute(statement.limit(limit).offset(offset))).scalars().all()
    return Page(total=total, items=[TicketOut.model_validate(r) for r in rows])
