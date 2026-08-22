"""Declarative base, shared column types and mixins.

Two decisions here shape every table.

**Datetimes are UTC, always.** MySQL has no timezone-aware column type, so a
naive ``DATETIME`` silently inherits whatever the writer's timezone was. The
:class:`UtcDateTime` type below forces every value to be timezone-aware UTC in
Python and stores it naive-UTC in the database, which makes "what time did this
happen" answerable without knowing where the process was running. ruff's ``DTZ``
rules stop naive datetimes entering the codebase in the first place.

**Money is integer minor units.** Never float. ``0.1 + 0.2 != 0.3`` is not an
acceptable property for an expense report, and the demo database is queried by
an LLM-generated ``SUM()`` in Phase 6.
"""

from __future__ import annotations

import enum
from datetime import UTC, datetime
from typing import Any, ClassVar

from sqlalchemy import BigInteger, DateTime, Enum, MetaData, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import TypeDecorator

# Explicit constraint naming so Alembic autogenerate produces stable, reversible
# migration code. Without this, MySQL invents names and `downgrade` cannot drop
# what `upgrade` created.
NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_N_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class UtcDateTime(TypeDecorator[datetime]):
    """A DATETIME that is always timezone-aware UTC in Python.

    Rejects naive datetimes on the way in rather than guessing their timezone --
    guessing is how a leave request lands on the wrong day for half the company.
    """

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Any) -> datetime | None:
        """Normalise to naive UTC for storage."""
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError(
                "Naive datetime passed to a UtcDateTime column. "
                "Use datetime.now(UTC) or attach a timezone explicitly."
            )
        return value.astimezone(UTC).replace(tzinfo=None)

    def process_result_value(self, value: datetime | None, dialect: Any) -> datetime | None:
        """Re-attach UTC on the way out."""
        if value is None:
            return None
        return value.replace(tzinfo=UTC)


def enum_column(enum_type: type[enum.Enum], name: str, length: int = 32) -> Enum:
    """Build a VARCHAR-backed, CHECK-constrained enum column type.

    ``values_callable`` is the important argument and the reason this helper
    exists. By default SQLAlchemy persists a Python enum by its **member name**
    (``"ADMIN"``), not its value (``"admin"``). That is a quiet trap: the model
    reads back correctly because SQLAlchemy converts both ways, but every
    hand-written SQL predicate, CHECK constraint and LLM-generated query in
    Phase 6 sees the uppercase name and silently matches nothing.

    Storing values makes the database contents mean what the enum says they mean.
    """
    return Enum(
        enum_type,
        native_enum=False,
        length=length,
        create_constraint=True,
        name=name,
        values_callable=lambda members: [member.value for member in members],
    )


class Base(DeclarativeBase):
    """Declarative base for every ARGUS table."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)

    # Only datetime is mapped globally. `str` is deliberately NOT mapped: a
    # blanket str -> TEXT mapping would make every string column unindexable,
    # and a blanket str -> VARCHAR(255) would silently truncate chunk text. Every
    # string column states its own type.
    type_annotation_map: ClassVar[dict[Any, Any]] = {
        datetime: UtcDateTime,
    }


class PrimaryKeyMixin:
    """Autoincrementing BIGINT surrogate key.

    BIGINT rather than a UUID: InnoDB clusters on the primary key, and random
    UUIDs cause page splits and index bloat on the high-volume tables here
    (trace_spans and document_chunks will be the largest by an order of
    magnitude). The tradeoff -- sequential ids are guessable and leak row counts
    -- is accepted and mitigated by authorization rather than by obscurity: a
    cross-tenant id returns 404, proven by the tenant isolation suite. See
    ADR 0005.
    """

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)


class TimestampMixin:
    """Created/updated timestamps maintained by the database.

    Server-side defaults rather than Python defaults so that a row written by a
    migration, a seed script or a raw SQL statement is stamped the same way as
    one written through the ORM.
    """

    created_at: Mapped[datetime] = mapped_column(
        UtcDateTime,
        nullable=False,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime,
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


class Auditable:
    """Marker for models whose row changes are written to the audit log.

    This is how auditing stops being something a route can forget. The audit
    listeners in :mod:`argus.audit.listeners` hook SQLAlchemy's unit of work, not
    the HTTP layer, so *any* insert, update or delete of a model carrying this
    marker produces an audit row -- whether it came from a route, a background
    job, a script, or code that has not been written yet.

    Attributes:
        __audit_resource__: Resource name recorded on the audit row.
        __audit_exclude__: Columns never copied into the before/after payload.
            Password and token hashes live here; an audit log that records what
            it was protecting is a vulnerability, not a control.
    """

    __audit_resource__: ClassVar[str]
    __audit_exclude__: ClassVar[frozenset[str]] = frozenset()
