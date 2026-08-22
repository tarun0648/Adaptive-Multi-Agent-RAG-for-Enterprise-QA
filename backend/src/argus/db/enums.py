"""Enumerations shared by the ORM models and the API schemas.

All of these are stored as VARCHAR with a database CHECK constraint rather than
as native MySQL ``ENUM``. Native ENUM stores the value as an ordinal, so adding a
value in the middle -- or reordering -- silently rewrites the meaning of existing
rows, and every change requires an ALTER TABLE that locks. VARCHAR + CHECK costs
a few bytes per row and makes migrations boring.
"""

from __future__ import annotations

from enum import StrEnum


class Role(StrEnum):
    """Organisational role. Drives the static half of authorization."""

    ADMIN = "admin"
    MANAGER = "manager"
    EMPLOYEE = "employee"
    AUDITOR = "auditor"


class SubjectType(StrEnum):
    """What a permission grant is attached to."""

    USER = "user"
    ROLE = "role"


class ResourceType(StrEnum):
    """What a permission grant covers.

    ``ORGANISATION`` means "every document in the org". It exists so that blanket
    access (an auditor reading everything) is expressed as data in the
    permissions table rather than as a special case in code -- which keeps the
    Qdrant filter derivation total: every user's access resolves through the same
    function.
    """

    DOCUMENT = "document"
    TAG = "tag"
    ORGANISATION = "organisation"


class PermissionAction(StrEnum):
    """What a grant allows on its resource."""

    READ = "read"
    WRITE = "write"
    DELETE = "delete"
    MANAGE = "manage"


class DocumentStatus(StrEnum):
    """Ingestion lifecycle. Phase 3 drives the transitions."""

    QUEUED = "queued"
    PARSING = "parsing"
    EMBEDDING = "embedding"
    INDEXED = "indexed"
    FAILED = "failed"


class ArchitectureName(StrEnum):
    """The four architectures under comparison.

    Stored on conversations so every answer in the database can be attributed to
    the architecture that produced it. Phase 5 registers the implementations.
    """

    BASELINE = "baseline"
    STANDARD_RAG = "standard_rag"
    AGENTIC_RAG = "agentic_rag"
    ADAPTIVE_MULTI_AGENT = "adaptive_multi_agent"


class MessageRole(StrEnum):
    """Who produced a message."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class SpanType(StrEnum):
    """Kind of work a trace span represents."""

    LLM = "llm"
    RETRIEVAL = "retrieval"
    RERANK = "rerank"
    SQL = "sql"
    TOOL = "tool"
    AGENT = "agent"
    VERIFICATION = "verification"
    ROUTER = "router"


class SpanStatus(StrEnum):
    """Outcome of a span."""

    RUNNING = "running"
    OK = "ok"
    ERROR = "error"
    TIMEOUT = "timeout"


class ToolExecutionStatus(StrEnum):
    """Lifecycle of a tool call, including the human approval gate."""

    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class AuditAction(StrEnum):
    """What happened, for the audit log.

    Deliberately coarse. A finer taxonomy would need maintaining in step with
    every new route; the resource type and the before/after payload carry the
    detail.
    """

    CREATE = "create"
    UPDATE = "update"
    DELETE = "delete"
    READ = "read"
    LOGIN_SUCCEEDED = "login_succeeded"
    LOGIN_FAILED = "login_failed"
    LOGOUT = "logout"
    TOKEN_REFRESHED = "token_refreshed"  # noqa: S105 - an audit action, not a credential
    TOKEN_REUSE_DETECTED = "token_reuse_detected"  # noqa: S105 - likewise
    QUESTION_ASKED = "question_asked"
    PERMISSION_DENIED = "permission_denied"


class EmploymentType(StrEnum):
    """Employment arrangement, for the demo HR domain."""

    FULL_TIME = "full_time"
    PART_TIME = "part_time"
    CONTRACT = "contract"
    INTERN = "intern"


class LeaveType(StrEnum):
    """Category of leave entitlement."""

    ANNUAL = "annual"
    SICK = "sick"
    PARENTAL = "parental"
    UNPAID = "unpaid"


class ExpenseCategory(StrEnum):
    """Expense claim category."""

    TRAVEL = "travel"
    ACCOMMODATION = "accommodation"
    MEALS = "meals"
    EQUIPMENT = "equipment"
    SOFTWARE = "software"
    TRAINING = "training"
    OTHER = "other"


class ExpenseStatus(StrEnum):
    """Expense claim lifecycle."""

    DRAFT = "draft"
    SUBMITTED = "submitted"
    APPROVED = "approved"
    REJECTED = "rejected"
    REIMBURSED = "reimbursed"


class TicketPriority(StrEnum):
    """Support ticket priority."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class TicketStatus(StrEnum):
    """Support ticket lifecycle."""

    OPEN = "open"
    IN_PROGRESS = "in_progress"
    WAITING_ON_CUSTOMER = "waiting_on_customer"
    RESOLVED = "resolved"
    CLOSED = "closed"


class TicketCategory(StrEnum):
    """Support ticket subject area."""

    IT = "it"
    HR = "hr"
    FACILITIES = "facilities"
    PAYROLL = "payroll"
    ACCESS_REQUEST = "access_request"
