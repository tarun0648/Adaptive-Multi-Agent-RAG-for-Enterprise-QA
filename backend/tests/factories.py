"""Tenant fixtures for authorization and isolation tests.

Two complete organisations are built, identical in shape and disjoint in data.
That symmetry is the point: every tenant isolation test asks the same question --
"can a member of alpha reach this row in beta?" -- and having a matching row in
both tenants means a passing test cannot be passing merely because the resource
does not exist.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime

from sqlalchemy.ext.asyncio import AsyncSession

from argus.db.enums import (
    ArchitectureName,
    DocumentStatus,
    EmploymentType,
    ExpenseCategory,
    ExpenseStatus,
    LeaveType,
    MessageRole,
    PermissionAction,
    ResourceType,
    Role,
    SubjectType,
    TicketCategory,
    TicketPriority,
    TicketStatus,
)
from argus.db.models.business import Department, Employee, Expense, LeaveBalance, Ticket
from argus.db.models.conversation import Conversation, Message
from argus.db.models.document import Document, DocumentTag
from argus.db.models.organization import Organization
from argus.db.models.permission import Permission
from argus.db.models.user import User

STAMP = datetime(2026, 1, 1, tzinfo=UTC)


@dataclass
class Tenant:
    """Everything a test needs to address one organisation's data."""

    org: Organization
    users: dict[Role, User]
    second_employee_user: User
    department: Department
    manager_employee: Employee
    employee: Employee
    peer_employee: Employee
    public_document: Document
    confidential_document: Document
    leave_balance: LeaveBalance
    expense: Expense
    ticket: Ticket
    conversation: Conversation
    message: Message

    @property
    def admin(self) -> User:
        """The admin account."""
        return self.users[Role.ADMIN]

    @property
    def manager(self) -> User:
        """The manager account."""
        return self.users[Role.MANAGER]

    @property
    def employee_user(self) -> User:
        """The employee account linked to :attr:`employee`."""
        return self.users[Role.EMPLOYEE]

    @property
    def auditor(self) -> User:
        """The auditor account."""
        return self.users[Role.AUDITOR]


async def build_tenant(
    session: AsyncSession,
    *,
    slug: str,
    password_hash: str,
) -> Tenant:
    """Create one fully populated organisation and flush it."""
    org = Organization(name=slug.title(), slug=slug, is_active=True)
    session.add(org)
    await session.flush()

    users: dict[Role, User] = {}
    for role in (Role.ADMIN, Role.MANAGER, Role.EMPLOYEE, Role.AUDITOR):
        user = User(
            org_id=org.id,
            email=f"{role.value}@{slug}.example",
            full_name=f"{role.value.title()} of {slug}",
            password_hash=password_hash,
            role=role,
            is_active=True,
        )
        session.add(user)
        users[role] = user

    # A second employee in the same org, to prove that "employee" scoping is
    # per-person and not merely per-tenant.
    peer_user = User(
        org_id=org.id,
        email=f"peer@{slug}.example",
        full_name=f"Peer of {slug}",
        password_hash=password_hash,
        role=Role.EMPLOYEE,
        is_active=True,
    )
    session.add(peer_user)
    await session.flush()

    department = Department(
        org_id=org.id,
        name="Engineering",
        cost_center="CC-1",
        location="London",
        annual_budget_cents=100_000_00,
    )
    session.add(department)
    await session.flush()

    manager_employee = Employee(
        org_id=org.id,
        employee_number="E00001",
        first_name="Mo",
        last_name="Manager",
        work_email=f"mo@{slug}.example",
        job_title="Engineering Manager",
        department_id=department.id,
        user_id=users[Role.MANAGER].id,
        employment_type=EmploymentType.FULL_TIME,
        hire_date=date(2020, 1, 6),
        annual_salary_cents=120_000_00,
        location="London",
    )
    session.add(manager_employee)
    await session.flush()

    employee = Employee(
        org_id=org.id,
        employee_number="E00002",
        first_name="Eve",
        last_name="Employee",
        work_email=f"eve@{slug}.example",
        job_title="Software Engineer",
        department_id=department.id,
        manager_id=manager_employee.id,
        user_id=users[Role.EMPLOYEE].id,
        employment_type=EmploymentType.FULL_TIME,
        hire_date=date(2022, 3, 14),
        annual_salary_cents=85_000_00,
        location="London",
    )
    # Reports to nobody in particular: used to prove an employee cannot read a
    # colleague's rows even inside their own tenant.
    peer_employee = Employee(
        org_id=org.id,
        employee_number="E00003",
        first_name="Peer",
        last_name="Person",
        work_email=f"peer.person@{slug}.example",
        job_title="Software Engineer",
        department_id=department.id,
        user_id=peer_user.id,
        employment_type=EmploymentType.FULL_TIME,
        hire_date=date(2023, 7, 3),
        annual_salary_cents=82_000_00,
        location="London",
    )
    session.add_all([employee, peer_employee])
    await session.flush()

    department.head_employee_id = manager_employee.id

    public_document = Document(
        org_id=org.id,
        uploaded_by_user_id=users[Role.ADMIN].id,
        filename=f"{slug}-handbook.pdf",
        mime_type="application/pdf",
        size_bytes=1024,
        sha256=f"{slug}-public".ljust(64, "0"),
        status=DocumentStatus.INDEXED,
        page_count=10,
        chunk_count=25,
    )
    confidential_document = Document(
        org_id=org.id,
        uploaded_by_user_id=users[Role.ADMIN].id,
        filename=f"{slug}-salaries.pdf",
        mime_type="application/pdf",
        size_bytes=2048,
        sha256=f"{slug}-confidential".ljust(64, "0"),
        status=DocumentStatus.INDEXED,
        page_count=4,
        chunk_count=9,
    )
    session.add_all([public_document, confidential_document])
    await session.flush()

    session.add_all(
        [
            DocumentTag(org_id=org.id, document_id=public_document.id, tag="public"),
            DocumentTag(org_id=org.id, document_id=confidential_document.id, tag="confidential"),
        ]
    )

    # Grants: everyone may read "public"; only admin gets the whole org. No grant
    # covers "confidential", so nobody but the admin can reach it -- which is what
    # the document scoping tests assert.
    session.add_all(
        [
            Permission(
                org_id=org.id,
                subject_type=SubjectType.ROLE,
                subject_role=Role.ADMIN,
                resource_type=ResourceType.ORGANISATION,
                action=PermissionAction.MANAGE,
            ),
            Permission(
                org_id=org.id,
                subject_type=SubjectType.ROLE,
                subject_role=Role.AUDITOR,
                resource_type=ResourceType.ORGANISATION,
                action=PermissionAction.READ,
            ),
            Permission(
                org_id=org.id,
                subject_type=SubjectType.ROLE,
                subject_role=Role.EMPLOYEE,
                resource_type=ResourceType.TAG,
                resource_tag="public",
                action=PermissionAction.READ,
            ),
            Permission(
                org_id=org.id,
                subject_type=SubjectType.ROLE,
                subject_role=Role.MANAGER,
                resource_type=ResourceType.TAG,
                resource_tag="public",
                action=PermissionAction.READ,
            ),
        ]
    )

    leave_balance = LeaveBalance(
        org_id=org.id,
        employee_id=employee.id,
        leave_type=LeaveType.ANNUAL,
        year=2025,
        entitled_days=250,
        taken_days=120,
        carried_over_days=15,
    )
    expense = Expense(
        org_id=org.id,
        employee_id=employee.id,
        category=ExpenseCategory.TRAVEL,
        description="Train to the London office",
        amount_cents=8_450,
        currency="GBP",
        status=ExpenseStatus.SUBMITTED,
        submitted_at=STAMP,
    )
    ticket = Ticket(
        org_id=org.id,
        requester_employee_id=employee.id,
        assignee_employee_id=manager_employee.id,
        category=TicketCategory.IT,
        priority=TicketPriority.MEDIUM,
        status=TicketStatus.OPEN,
        subject="Laptop will not charge",
        body="It stopped charging this morning.",
        opened_at=STAMP,
    )
    session.add_all([leave_balance, expense, ticket])

    conversation = Conversation(
        org_id=org.id,
        user_id=users[Role.EMPLOYEE].id,
        title=f"{slug} leave question",
        architecture=ArchitectureName.STANDARD_RAG,
    )
    session.add(conversation)
    await session.flush()

    message = Message(
        org_id=org.id,
        conversation_id=conversation.id,
        role=MessageRole.USER,
        content="How much annual leave do I have left?",
    )
    session.add(message)
    await session.flush()

    return Tenant(
        org=org,
        users=users,
        second_employee_user=peer_user,
        department=department,
        manager_employee=manager_employee,
        employee=employee,
        peer_employee=peer_employee,
        public_document=public_document,
        confidential_document=confidential_document,
        leave_balance=leave_balance,
        expense=expense,
        ticket=ticket,
        conversation=conversation,
        message=message,
    )
