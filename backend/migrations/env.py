"""Alembic environment.

The database URL comes from :mod:`argus.config`, not from ``alembic.ini``, so
there is exactly one answer to "which database is this?" and no credential in a
tracked file.
"""

from __future__ import annotations

import asyncio
from logging.config import fileConfig
from typing import Any

from alembic import context
from sqlalchemy.engine import Connection

from argus.config import get_settings
from argus.db.base import Base

# Importing the models package populates Base.metadata. Without it, autogenerate
# would cheerfully produce a migration that drops every table.
import argus.db.models  # noqa: F401  isort:skip

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _url() -> str:
    return get_settings().database.url


def filter_reflection_artifacts(context: Any, revision: Any, directives: Any) -> None:
    """Drop diffs that MySQL reflection reports but that are not real drift.

    Two categories, both verified against the live schema before being silenced:

    * **server defaults.** The model says ``func.now()``; MySQL reports the column
      default as ``now()``. Alembic compares a SQL function object against a text
      clause and always calls it a change, so every table would show two spurious
      ``modify_default`` operations forever.
    * **CHECK constraints.** MySQL normalises the expression text it stores, so a
      reflected constraint never matches the one the model declared, and alembic
      proposes dropping all 38 of them on every run.

    Silencing these keeps ``alembic check`` meaningful for the things it detects
    reliably -- added or removed tables and columns, type changes, and foreign
    keys. It was exactly such a foreign key (departments.head_employee_id) that
    the check found missing, which is the argument for keeping the command usable
    rather than turning it off wholesale.
    """
    from alembic.operations import ops as alembic_ops
    from sqlalchemy import CheckConstraint

    def keep(operation: Any) -> bool:
        if isinstance(operation, alembic_ops.AlterColumnOp):
            changes_default = operation.modify_server_default is not False
            changes_anything_else = (
                operation.modify_type is not None
                or operation.modify_nullable is not None
                or operation.modify_comment is not False
            )
            return not (changes_default and not changes_anything_else)
        if isinstance(operation, alembic_ops.AddConstraintOp | alembic_ops.DropConstraintOp):
            constraint = getattr(operation, "constraint", None)
            if isinstance(constraint, CheckConstraint):
                return False
            if getattr(operation, "constraint_type", None) == "check":
                return False
        return True

    for directive in directives:
        for table_ops in list(directive.upgrade_ops.ops):
            if isinstance(table_ops, alembic_ops.ModifyTableOps):
                table_ops.ops = [op for op in table_ops.ops if keep(op)]
                if not table_ops.ops:
                    directive.upgrade_ops.ops.remove(table_ops)
            elif not keep(table_ops):
                directive.upgrade_ops.ops.remove(table_ops)


def run_migrations_offline() -> None:
    """Emit SQL to stdout without connecting (``alembic upgrade head --sql``)."""
    context.configure(
        url=_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    """Run migrations on an already-established synchronous connection."""
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
        compare_server_default=True,
        process_revision_directives=filter_reflection_artifacts,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Connect with the async engine and hand a sync connection to Alembic."""
    from sqlalchemy.ext.asyncio import create_async_engine

    engine = create_async_engine(_url(), poolclass=None)
    try:
        async with engine.connect() as connection:
            await connection.run_sync(do_run_migrations)
    finally:
        await engine.dispose()


def run_migrations_online() -> None:
    """Entry point for a normal ``alembic upgrade``/``downgrade``."""
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
