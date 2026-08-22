"""Migrations apply and revert cleanly against a real MySQL instance.

Reversibility is not decoration. A migration that cannot be rolled back turns
every deployment into a one-way door, and the failure only shows up when
something has already gone wrong in production and the rollback is the fix.

These tests run alembic as a subprocess against the real test database -- the
same command an operator runs -- rather than driving the migration API in
process, because in-process migration harnesses routinely pass while the CLI
fails on connection or config handling.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text

pytestmark = pytest.mark.integration


async def table_names(session) -> set[str]:
    rows = (await session.execute(text("SHOW TABLES"))).scalars().all()
    return set(rows)


async def trigger_names(session) -> set[str]:
    rows = (
        (
            await session.execute(
                text(
                    "SELECT TRIGGER_NAME FROM information_schema.TRIGGERS "
                    "WHERE TRIGGER_SCHEMA = DATABASE()"
                )
            )
        )
        .scalars()
        .all()
    )
    return set(rows)


@pytest.fixture
async def session(running_app, migrated_database):
    factory = running_app.state.session_factory
    async with factory() as s:
        yield s


class TestSchemaAtHead:
    async def test_every_model_has_a_table(self, session):
        import argus.db.models  # noqa: F401 - populates the metadata
        from argus.db.base import Base

        present = await table_names(session)
        missing = set(Base.metadata.tables) - present
        # A model that was defined but never imported is invisible to
        # autogenerate, and the resulting migration silently omits its table.
        assert missing == set(), f"tables missing from the migrated schema: {missing}"

    async def test_alembic_version_is_stamped(self, session):
        version = (
            await session.execute(text("SELECT version_num FROM alembic_version"))
        ).scalar_one()
        assert version

    async def test_append_only_triggers_exist(self, session):
        assert {"audit_log_no_update", "audit_log_no_delete"} <= await trigger_names(session)

    async def test_charset_is_utf8mb4(self, session):
        charset = (
            await session.execute(
                text(
                    "SELECT CCSA.character_set_name FROM information_schema.TABLES T "
                    "JOIN information_schema.COLLATION_CHARACTER_SET_APPLICABILITY CCSA "
                    "ON CCSA.collation_name = T.table_collation "
                    "WHERE T.table_schema = DATABASE() AND T.table_name = 'document_chunks'"
                )
            )
        ).scalar_one()
        assert charset == "utf8mb4"

    async def test_enum_check_constraints_store_values_not_member_names(self, session):
        # SQLAlchemy persists a Python enum by its *name* unless values_callable
        # is given. If that regressed, this constraint would read 'ADMIN' and
        # every hand-written or LLM-generated predicate on the column would
        # silently match nothing.
        clause = (
            await session.execute(
                text(
                    "SELECT CHECK_CLAUSE FROM information_schema.CHECK_CONSTRAINTS "
                    "WHERE CONSTRAINT_SCHEMA = DATABASE() "
                    "AND CONSTRAINT_NAME = 'ck_users_user_role'"
                )
            )
        ).scalar_one()
        assert "admin" in clause
        assert "ADMIN" not in clause


class TestReversibility:
    async def test_downgrade_to_base_then_upgrade_to_head(self, settings, session, running_app):
        from tests.conftest import run_alembic

        # Connections holding metadata locks would block the DDL.
        await session.close()
        await running_app.state.engine.dispose()

        down = run_alembic(settings, "downgrade", "base")
        assert down.returncode == 0, down.stderr

        factory = running_app.state.session_factory
        async with factory() as check:
            remaining = await table_names(check)
            # alembic_version is alembic's own bookkeeping and legitimately survives.
            assert remaining <= {"alembic_version"}, f"left behind: {remaining}"
            assert await trigger_names(check) == set()

        up = run_alembic(settings, "upgrade", "head")
        assert up.returncode == 0, up.stderr

        async with factory() as check:
            restored = await table_names(check)
            assert len(restored) >= 18
            assert {"audit_log_no_update", "audit_log_no_delete"} <= await trigger_names(check)

    async def test_offline_sql_generation_works(self, settings):
        # `alembic upgrade head --sql` is how a DBA reviews a migration before it
        # touches a production database.
        from tests.conftest import run_alembic

        result = run_alembic(settings, "upgrade", "head", "--sql")
        assert result.returncode == 0, result.stderr
        assert "CREATE TABLE" in result.stdout


class TestMigrationHygiene:
    def test_no_pending_model_changes(self, settings):
        """Models and migrations agree.

        A drifted model is the classic way a schema change reaches production
        only as an ORM error. `alembic check` fails when autogenerate would
        produce a non-empty migration.
        """
        from tests.conftest import run_alembic

        result = run_alembic(settings, "check")
        assert result.returncode == 0, (
            "Models have drifted from the migrations. Run "
            "`alembic revision --autogenerate` and review the result.\n"
            f"{result.stdout}\n{result.stderr}"
        )
