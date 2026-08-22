"""Deterministic demo data.

**Reproducibility is the requirement, not realism.** Phase 8 compares four
architectures on questions asked against this database. If the data differs
between two machines, or between two runs on one machine, then so do the answers,
and the experiment measures the seed script instead of the architectures.

Everything that could vary is pinned:

* ``Faker.seed`` and a dedicated ``random.Random`` instance, both from one
  constant.
* A fixed ``REFERENCE_DATE`` instead of ``today()``. Data "spanning the last two
  years" would otherwise mean something different tomorrow.
* Explicit ``created_at``/``updated_at`` on every seeded row, rather than letting
  the server defaults stamp wall-clock time.
* Truncation before insert, so autoincrement ids restart from 1.

Two things are deliberately **not** deterministic, and both are correct:

* **Password hashes.** argon2id salts randomly, by design. Pinning the salt to
  make the seed byte-identical would be a real security defect in exchange for a
  cosmetic property, so ``users.password_hash`` is excluded from the content
  hash instead.
* **The audit log.** Seeding legitimately produces audit rows, and they carry
  server-stamped timestamps. ``audit_log`` is excluded from the content hash.

``--verify`` prints the content hash of everything else. Two fresh runs must
print the same value; ``make seed-verify`` asserts exactly that.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import sys
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

from faker import Faker
from sqlalchemy import insert, text
from sqlalchemy.ext.asyncio import AsyncSession

from argus.config import Settings, get_settings
from argus.db.engine import create_engine, create_session_factory
from argus.db.enums import (
    DocumentStatus,
    EmploymentType,
    ExpenseCategory,
    ExpenseStatus,
    LeaveType,
    PermissionAction,
    ResourceType,
    Role,
    SubjectType,
    TicketCategory,
    TicketPriority,
    TicketStatus,
)
from argus.db.models.business import Department, Employee, Expense, LeaveBalance, Ticket
from argus.db.models.document import Document, DocumentTag
from argus.db.models.organization import Organization
from argus.db.models.permission import Permission
from argus.db.models.user import User
from argus.logging import configure_logging, get_logger

logger = get_logger(__name__)

SEED = 20260101
REFERENCE_DATE = date(2026, 1, 1)
EPOCH = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
# Tables written in more than one pass, because their foreign keys form a cycle
# (departments.head_employee_id <-> employees.department_id) or because ids are
# needed before links can be set.
MULTI_PASS_TABLES = ("departments", "employees")

ORG_NAME = "Northwind Analytics"
ORG_SLUG = "northwind"
EMAIL_DOMAIN = "northwind.example"
# Published in the README. A demo account with a guessable password is fine;
# a demo account whose password also unlocks something real is not.
DEMO_PASSWORD = "argus-demo-password-2026"  # noqa: S105

EMPLOYEE_COUNT = 200
EXPENSE_COUNT = 620
TICKET_COUNT = 430

DEPARTMENTS = [
    ("Engineering", "CC-1000", "London"),
    ("People Operations", "CC-2000", "London"),
    ("Finance", "CC-3000", "New York"),
    ("Customer Support", "CC-4000", "Manchester"),
    ("Sales", "CC-5000", "New York"),
    ("Legal", "CC-6000", "London"),
]

JOB_TITLES = [
    "Software Engineer",
    "Senior Software Engineer",
    "Staff Engineer",
    "Engineering Manager",
    "Product Manager",
    "People Partner",
    "Recruiter",
    "Financial Analyst",
    "Accountant",
    "Support Specialist",
    "Support Team Lead",
    "Account Executive",
    "Sales Development Representative",
    "Legal Counsel",
    "Data Analyst",
]

# Document metadata only. Actual files, parsing and chunking arrive in Phase 3;
# these rows exist so permissions and tenant isolation have something to protect.
DOCUMENTS = [
    ("employee-handbook-2026.pdf", "application/pdf", 1_842_301, 42, ["public", "hr"]),
    ("leave-and-absence-policy.pdf", "application/pdf", 486_112, 11, ["public", "hr"]),
    ("expense-policy.pdf", "application/pdf", 312_990, 8, ["public", "finance"]),
    ("information-security-policy.pdf", "application/pdf", 701_455, 19, ["public", "security"]),
    ("compensation-bands-confidential.pdf", "application/pdf", 233_871, 6, ["hr", "confidential"]),
    ("board-pack-q4-2025.pdf", "application/pdf", 3_110_204, 58, ["finance", "confidential"]),
    ("support-runbook.md", "text/markdown", 88_210, None, ["public", "support"]),
    ("product-api-reference.md", "text/markdown", 402_118, None, ["public", "product"]),
]

# Role-level document grants. Expressed as data so that "who can read what" is
# resolvable by one query rather than by reading authorization code.
ROLE_TAG_GRANTS: dict[Role, list[str]] = {
    Role.EMPLOYEE: ["public"],
    Role.MANAGER: ["public", "hr", "finance", "support", "product", "security"],
}

# Tables truncated before seeding, in an order that respects foreign keys once
# checks are re-enabled.
SEEDED_TABLES = [
    "audit_log",
    "tickets",
    "expenses",
    "leave_balances",
    "document_tags",
    "document_chunks",
    "documents",
    "permissions",
    "refresh_tokens",
    "api_keys",
    "employees",
    "departments",
    "users",
    "organizations",
]

# Excluded from the content hash. See the module docstring.
HASH_EXCLUDED_TABLES = frozenset({"audit_log"})
HASH_EXCLUDED_COLUMNS = frozenset({"password_hash"})


class Rng:
    """Deterministic randomness bundled in one place."""

    def __init__(self, seed: int) -> None:
        Faker.seed(seed)
        self.faker = Faker("en_GB")
        self.random = random.Random(seed)  # noqa: S311 - demo data, not cryptography


def _dt(days_before: int, hour: int, minute: int) -> datetime:
    """A timestamp relative to the fixed reference date."""
    day = REFERENCE_DATE - timedelta(days=days_before)
    return datetime.combine(day, time(hour, minute), tzinfo=UTC)


async def truncate(session: AsyncSession) -> None:
    """Empty every seeded table and reset autoincrement counters."""
    await session.execute(text("SET FOREIGN_KEY_CHECKS = 0"))
    for table in SEEDED_TABLES:
        # TRUNCATE rather than DELETE: it resets AUTO_INCREMENT, without which
        # ids would drift upward on every reseed and the content hash with them.
        await session.execute(text(f"TRUNCATE TABLE `{table}`"))
    await session.execute(text("SET FOREIGN_KEY_CHECKS = 1"))


async def seed(session: AsyncSession, settings: Settings) -> None:
    """Populate the database. Assumes the seeded tables are empty."""
    from argus.auth.passwords import hash_password

    rng = Rng(SEED)
    stamp = EPOCH

    org = Organization(
        name=ORG_NAME, slug=ORG_SLUG, is_active=True, created_at=stamp, updated_at=stamp
    )
    session.add(org)
    await session.flush()

    departments = [
        Department(
            org_id=org.id,
            name=name,
            cost_center=cost_center,
            location=location,
            annual_budget_cents=(index + 1) * 250_000_00,
            created_at=stamp,
            updated_at=stamp,
        )
        for index, (name, cost_center, location) in enumerate(DEPARTMENTS)
    ]
    session.add_all(departments)
    await session.flush()

    employees = await _seed_employees(session, org.id, departments, rng, stamp)

    # Department heads are the first employee assigned to each department.
    for department in departments:
        head = next((e for e in employees if e.department_id == department.id), None)
        if head is not None:
            department.head_employee_id = head.id
    await session.flush()

    users = _build_users(org.id, hash_password, settings, stamp)
    session.add_all(users)
    await session.flush()

    # Link demo logins to HR records so row-level scoping has something to scope.
    by_department: dict[int, list[Employee]] = {}
    for employee in employees:
        if employee.department_id is not None:
            by_department.setdefault(employee.department_id, []).append(employee)

    manager_employee = by_department[departments[0].id][0]
    employee_one = by_department[departments[0].id][1]
    employee_two = by_department[departments[3].id][1]

    manager_employee.user_id = users[1].id
    employee_one.user_id = users[2].id
    employee_two.user_id = users[3].id
    # The two demo employees report to the demo manager, so the manager's TEAM
    # scope is non-trivial and the permission tests have something to prove.
    employee_one.manager_id = manager_employee.id
    employee_two.manager_id = manager_employee.id
    await session.flush()

    await _seed_leave_balances(session, org.id, employees, stamp)
    await _seed_expenses(session, org.id, employees, rng, stamp)
    await _seed_tickets(session, org.id, employees, rng, stamp)
    await _seed_documents(session, org.id, users[0].id, stamp)
    await _seed_permissions(session, org.id, users[0].id, stamp)
    await _normalize_timestamps(session, stamp)


def _build_users(
    org_id: int,
    hash_password: Any,
    settings: Settings,
    stamp: datetime,
) -> list[User]:
    """Five accounts covering all four roles (two employees, to test peer isolation)."""
    specification = [
        ("admin", "Ada Admin", Role.ADMIN),
        ("manager", "Mo Manager", Role.MANAGER),
        ("employee", "Eve Employee", Role.EMPLOYEE),
        ("employee2", "Elliot Employee", Role.EMPLOYEE),
        ("auditor", "Avery Auditor", Role.AUDITOR),
    ]
    return [
        User(
            org_id=org_id,
            email=f"{local}@{EMAIL_DOMAIN}",
            full_name=full_name,
            password_hash=hash_password(DEMO_PASSWORD, settings.auth),
            role=role,
            is_active=True,
            created_at=stamp,
            updated_at=stamp,
        )
        for local, full_name, role in specification
    ]


async def _seed_employees(
    session: AsyncSession,
    org_id: int,
    departments: list[Department],
    rng: Rng,
    stamp: datetime,
) -> list[Employee]:
    """Create the workforce, with a genuine management chain."""
    employees: list[Employee] = []
    for index in range(EMPLOYEE_COUNT):
        department = departments[index % len(departments)]
        first = rng.faker.first_name()
        last = rng.faker.last_name()
        hire_offset = rng.random.randint(30, 2555)  # up to ~7 years
        hire = REFERENCE_DATE - timedelta(days=hire_offset)

        # ~7% have left. Leavers matter: "how many people left last year" is only
        # an interesting question if the answer is not zero.
        terminated = rng.random.random() < 0.07
        termination = (
            hire + timedelta(days=rng.random.randint(180, max(200, hire_offset)))
            if terminated
            else None
        )
        if termination is not None and termination > REFERENCE_DATE:
            termination = None

        employees.append(
            Employee(
                org_id=org_id,
                employee_number=f"E{index + 1:05d}",
                first_name=first,
                last_name=last,
                work_email=f"{first.lower()}.{last.lower()}{index + 1}@{EMAIL_DOMAIN}",
                job_title=rng.random.choice(JOB_TITLES),
                department_id=department.id,
                employment_type=rng.random.choice(list(EmploymentType)),
                hire_date=hire,
                termination_date=termination,
                annual_salary_cents=rng.random.randrange(38_000_00, 185_000_00, 500_00),
                location=department.location,
                created_at=stamp,
                updated_at=stamp,
            )
        )
    session.add_all(employees)
    await session.flush()

    # Everyone reports to the first employee in their department, who reports to
    # nobody. A two-level chain is enough for the TEAM scope to mean something
    # without inventing an org chart nobody asked for.
    heads: dict[int, int] = {}
    for employee in employees:
        if employee.department_id is not None and employee.department_id not in heads:
            heads[employee.department_id] = employee.id
    for employee in employees:
        head_id = heads.get(employee.department_id or -1)
        if head_id is not None and employee.id != head_id:
            employee.manager_id = head_id
    await session.flush()
    return employees


async def _seed_leave_balances(
    session: AsyncSession,
    org_id: int,
    employees: list[Employee],
    stamp: datetime,
) -> None:
    """Two years of entitlement per employee, in tenths of a day."""
    rows: list[dict[str, Any]] = []
    entitlements = {
        LeaveType.ANNUAL: 250,
        LeaveType.SICK: 100,
        LeaveType.PARENTAL: 0,
    }
    for employee in employees:
        for year in (REFERENCE_DATE.year - 2, REFERENCE_DATE.year - 1):
            for leave_type, entitled in entitlements.items():
                # Deterministic from stable inputs rather than from the RNG, so
                # adding a row type later does not shift every later draw.
                taken = (employee.id * 7 + year + len(leave_type)) % (entitled + 1)
                rows.append(
                    {
                        "org_id": org_id,
                        "employee_id": employee.id,
                        "leave_type": leave_type,
                        "year": year,
                        "entitled_days": entitled,
                        "taken_days": taken,
                        "carried_over_days": (employee.id + year) % 30,
                        "created_at": stamp,
                        "updated_at": stamp,
                    }
                )
    await session.execute(insert(LeaveBalance), rows)


async def _seed_expenses(
    session: AsyncSession,
    org_id: int,
    employees: list[Employee],
    rng: Rng,
    stamp: datetime,
) -> None:
    """Expense claims across two years, in every lifecycle state."""
    categories = list(ExpenseCategory)
    statuses = [
        ExpenseStatus.DRAFT,
        ExpenseStatus.SUBMITTED,
        ExpenseStatus.APPROVED,
        ExpenseStatus.REJECTED,
        ExpenseStatus.REIMBURSED,
    ]
    weights = [5, 20, 30, 10, 35]
    rows: list[dict[str, Any]] = []

    for index in range(EXPENSE_COUNT):
        employee = employees[rng.random.randrange(len(employees))]
        status = rng.random.choices(statuses, weights=weights, k=1)[0]
        days_ago = rng.random.randint(1, 730)
        submitted = _dt(days_ago, 9 + (index % 8), (index * 7) % 60)
        needs_approver = status in (ExpenseStatus.APPROVED, ExpenseStatus.REIMBURSED)
        approver_id = employee.manager_id or employee.id
        rows.append(
            {
                "org_id": org_id,
                "employee_id": employee.id,
                "category": rng.random.choice(categories),
                "description": rng.faker.sentence(nb_words=6),
                "amount_cents": rng.random.randrange(1_50, 4_800_00, 50),
                "currency": "GBP",
                "status": status,
                "submitted_at": submitted,
                "approved_by_employee_id": approver_id if needs_approver else None,
                "approved_at": submitted + timedelta(days=3) if needs_approver else None,
                "reimbursed_at": (
                    submitted + timedelta(days=10) if status is ExpenseStatus.REIMBURSED else None
                ),
                "receipt_reference": f"RCPT-{index + 1:06d}"
                if status != ExpenseStatus.DRAFT
                else None,
                "created_at": stamp,
                "updated_at": stamp,
            }
        )
    await session.execute(insert(Expense), rows)


async def _seed_tickets(
    session: AsyncSession,
    org_id: int,
    employees: list[Employee],
    rng: Rng,
    stamp: datetime,
) -> None:
    """Support tickets across two years, some deliberately unassigned or unresolved."""
    rows: list[dict[str, Any]] = []
    statuses = list(TicketStatus)

    for index in range(TICKET_COUNT):
        requester = employees[rng.random.randrange(len(employees))]
        status = rng.random.choice(statuses)
        days_ago = rng.random.randint(1, 730)
        opened = _dt(days_ago, 8 + (index % 9), (index * 11) % 60)
        resolved = status in (TicketStatus.RESOLVED, TicketStatus.CLOSED)
        # ~12% unassigned on purpose -- "how many tickets are unassigned" needs a
        # non-zero answer to be a useful agent question.
        assigned = rng.random.random() > 0.12
        assignee = employees[rng.random.randrange(len(employees))] if assigned else None
        responded = rng.random.random() > 0.15

        rows.append(
            {
                "org_id": org_id,
                "requester_employee_id": requester.id,
                "assignee_employee_id": assignee.id if assignee else None,
                "category": rng.random.choice(list(TicketCategory)),
                "priority": rng.random.choice(list(TicketPriority)),
                "status": status,
                "subject": rng.faker.sentence(nb_words=5).rstrip("."),
                "body": rng.faker.paragraph(nb_sentences=3),
                "opened_at": opened,
                "first_response_at": (
                    opened + timedelta(hours=rng.random.randint(1, 48)) if responded else None
                ),
                "resolved_at": (
                    opened + timedelta(days=rng.random.randint(1, 20)) if resolved else None
                ),
                "satisfaction_score": rng.random.randint(1, 5) if resolved and responded else None,
                "created_at": stamp,
                "updated_at": stamp,
            }
        )
    await session.execute(insert(Ticket), rows)


async def _seed_documents(
    session: AsyncSession,
    org_id: int,
    uploader_id: int,
    stamp: datetime,
) -> None:
    """Document metadata and tags. Files and chunks arrive in Phase 3."""
    documents = []
    for filename, mime, size, pages, _tags in DOCUMENTS:
        documents.append(
            Document(
                org_id=org_id,
                uploaded_by_user_id=uploader_id,
                filename=filename,
                mime_type=mime,
                size_bytes=size,
                # A stable synthetic digest: the real file does not exist yet, and
                # hashing the filename keeps the uniqueness constraint meaningful.
                sha256=hashlib.sha256(f"{ORG_SLUG}:{filename}".encode()).hexdigest(),
                status=DocumentStatus.QUEUED,
                page_count=pages,
                chunk_count=None,
                created_at=stamp,
                updated_at=stamp,
            )
        )
    session.add_all(documents)
    await session.flush()

    tag_rows = [
        {
            "org_id": org_id,
            "document_id": document.id,
            "tag": tag,
            "created_at": stamp,
            "updated_at": stamp,
        }
        for document, (_f, _m, _s, _p, tags) in zip(documents, DOCUMENTS, strict=True)
        for tag in tags
    ]
    await session.execute(insert(DocumentTag), tag_rows)


async def _seed_permissions(
    session: AsyncSession,
    org_id: int,
    granted_by: int,
    stamp: datetime,
) -> None:
    """Role-level document grants."""
    rows = [
        Permission(
            org_id=org_id,
            subject_type=SubjectType.ROLE,
            subject_role=Role.ADMIN,
            resource_type=ResourceType.ORGANISATION,
            action=PermissionAction.MANAGE,
            granted_by_user_id=granted_by,
            created_at=stamp,
            updated_at=stamp,
        ),
        Permission(
            org_id=org_id,
            subject_type=SubjectType.ROLE,
            subject_role=Role.AUDITOR,
            resource_type=ResourceType.ORGANISATION,
            action=PermissionAction.READ,
            granted_by_user_id=granted_by,
            created_at=stamp,
            updated_at=stamp,
        ),
    ]
    for role, tags in ROLE_TAG_GRANTS.items():
        rows.extend(
            Permission(
                org_id=org_id,
                subject_type=SubjectType.ROLE,
                subject_role=role,
                resource_type=ResourceType.TAG,
                resource_tag=tag,
                action=PermissionAction.READ,
                granted_by_user_id=granted_by,
                created_at=stamp,
                updated_at=stamp,
            )
            for tag in tags
        )
    session.add_all(rows)


async def _normalize_timestamps(session: AsyncSession, stamp: datetime) -> None:
    """Force ``updated_at`` to the fixed stamp on tables written in several passes.

    ``TimestampMixin.updated_at`` carries ``onupdate=func.now()``, and every ORM
    UPDATE that does not name the column explicitly gets wall-clock time. Trying
    to pin it by assigning the attribute does not work reliably: if the value
    assigned equals the value already loaded, SQLAlchemy registers no change,
    drops the column from the SET clause, and ``onupdate`` fires anyway. That
    failure is *intermittent* -- two runs inside the same wall-clock second look
    identical -- which is the worst possible way for a reproducibility bug to
    behave.

    One Core UPDATE at the end sidesteps the whole problem: a literal value in an
    explicit SET clause always wins, no matter how many passes preceded it.
    """
    for table in MULTI_PASS_TABLES:
        await session.execute(
            text(f"UPDATE `{table}` SET updated_at = :stamp"),  # noqa: S608 - fixed table list
            {"stamp": stamp.replace(tzinfo=None)},
        )


async def content_hash(session: AsyncSession) -> str:
    """SHA-256 over every seeded table except the documented exclusions."""
    digest = hashlib.sha256()
    for table in sorted(set(SEEDED_TABLES) - HASH_EXCLUDED_TABLES):
        columns = (
            (
                await session.execute(
                    text(
                        "SELECT COLUMN_NAME FROM information_schema.COLUMNS "
                        "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = :t "
                        "ORDER BY ORDINAL_POSITION"
                    ),
                    {"t": table},
                )
            )
            .scalars()
            .all()
        )
        selected = [c for c in columns if c not in HASH_EXCLUDED_COLUMNS]
        if not selected:
            continue
        column_list = ", ".join(f"`{c}`" for c in selected)
        # Identifiers interpolated here come from information_schema for tables
        # listed in SEEDED_TABLES, never from user input -- they cannot be
        # bound as parameters, since SQL parameters bind values, not identifiers.
        rows = (
            await session.execute(
                text(f"SELECT {column_list} FROM `{table}` ORDER BY id")  # noqa: S608
            )
        ).all()
        digest.update(f"{table}:{len(rows)}\n".encode())
        for row in rows:
            digest.update(json.dumps([str(value) for value in row], separators=(",", ":")).encode())
            digest.update(b"\n")
    return digest.hexdigest()


async def run(verify: bool) -> str:
    """Truncate, seed, and return the content hash."""
    settings = get_settings()
    if settings.is_production:
        raise SystemExit("Refusing to seed while ARGUS_ENVIRONMENT=production.")

    engine = create_engine(settings)
    factory = create_session_factory(engine)
    try:
        async with factory() as session:
            await truncate(session)
            await seed(session, settings)
            await session.commit()
        async with factory() as session:
            digest = await content_hash(session)
            counts = {}
            for table in ("employees", "expenses", "tickets", "leave_balances", "users"):
                result = await session.execute(
                    text(f"SELECT COUNT(*) FROM `{table}`")  # noqa: S608 - fixed table list
                )
                counts[table] = int(result.scalar_one())
    finally:
        await engine.dispose()

    logger.info("seed_complete", content_hash=digest, **counts)
    if verify:
        sys.stdout.write(f"{digest}\n")
    return digest


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Seed deterministic ARGUS demo data.")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Print only the content hash, for comparing two runs.",
    )
    args = parser.parse_args()
    configure_logging(level="WARNING" if args.verify else "INFO", log_format="console")
    asyncio.run(run(verify=args.verify))


if __name__ == "__main__":
    main()
