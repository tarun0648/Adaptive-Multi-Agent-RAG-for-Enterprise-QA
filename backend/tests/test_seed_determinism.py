"""The seed script produces identical data on every run.

This is a research requirement before it is an engineering one. Phase 8 compares
four architectures on questions asked against this database; if the data drifts
between runs or between machines, the comparison measures the seed script.
"""

from __future__ import annotations

import pathlib
import subprocess

import pytest
from sqlalchemy import text

pytestmark = pytest.mark.integration

BACKEND = pathlib.Path(__file__).resolve().parents[1]


def run_seed(settings, *args: str) -> subprocess.CompletedProcess[str]:
    """Run the seed script against the test database."""
    from tests.conftest import _alembic_env

    return subprocess.run(  # noqa: S603 - fixed argv, no shell
        [str(BACKEND / ".venv" / "bin" / "python"), "scripts/seed.py", *args],
        cwd=BACKEND,
        env=_alembic_env(settings),
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )


@pytest.fixture
async def seeded(settings, migrated_database, running_app):
    """Seed once and yield a session over the result."""
    result = run_seed(settings)
    assert result.returncode == 0, result.stderr
    factory = running_app.state.session_factory
    async with factory() as session:
        yield session


class TestDeterminism:
    def test_three_consecutive_runs_produce_the_same_content_hash(
        self, settings, migrated_database
    ):
        hashes = [run_seed(settings, "--verify") for _ in range(3)]
        for result in hashes:
            assert result.returncode == 0, result.stderr
        digests = [result.stdout.strip() for result in hashes]
        assert len(digests[0]) == 64
        assert len(set(digests)) == 1, f"seed is not deterministic: {digests}"

    def test_password_hashes_are_deliberately_not_deterministic(self, settings, migrated_database):
        # Excluded from the content hash on purpose. argon2id salts randomly by
        # design; pinning the salt to make the seed byte-identical would trade a
        # real security property for a cosmetic one.
        from scripts.seed import HASH_EXCLUDED_COLUMNS, HASH_EXCLUDED_TABLES

        assert "password_hash" in HASH_EXCLUDED_COLUMNS
        assert "audit_log" in HASH_EXCLUDED_TABLES


class TestSeededContent:
    async def test_row_counts(self, seeded):
        from scripts.seed import EMPLOYEE_COUNT, EXPENSE_COUNT, TICKET_COUNT

        counts = {}
        for table in (
            "organizations",
            "users",
            "departments",
            "employees",
            "expenses",
            "tickets",
            "leave_balances",
            "documents",
        ):
            counts[table] = (
                await seeded.execute(text(f"SELECT COUNT(*) FROM `{table}`"))
            ).scalar_one()
        assert counts["organizations"] == 1
        assert counts["users"] == 5
        assert counts["employees"] == EMPLOYEE_COUNT
        assert counts["expenses"] == EXPENSE_COUNT
        assert counts["tickets"] == TICKET_COUNT
        assert counts["leave_balances"] == EMPLOYEE_COUNT * 2 * 3

    async def test_all_four_roles_are_represented(self, seeded):
        roles = (
            (await seeded.execute(text("SELECT DISTINCT role FROM users ORDER BY role")))
            .scalars()
            .all()
        )
        assert set(roles) == {"admin", "auditor", "employee", "manager"}

    async def test_data_spans_two_years(self, seeded):
        span = (
            await seeded.execute(
                text("SELECT DATEDIFF(MAX(submitted_at), MIN(submitted_at)) FROM expenses")
            )
        ).scalar_one()
        assert span >= 700

    async def test_nulls_are_present_where_they_should_be(self, seeded):
        # A schema with no nulls teaches the Phase 6 agent nothing: "how many
        # tickets are unassigned" needs a non-zero answer to be a real question.
        unassigned = (
            await seeded.execute(
                text("SELECT COUNT(*) FROM tickets WHERE assignee_employee_id IS NULL")
            )
        ).scalar_one()
        leavers = (
            await seeded.execute(
                text("SELECT COUNT(*) FROM employees WHERE termination_date IS NOT NULL")
            )
        ).scalar_one()
        assert unassigned > 0
        assert leavers > 0

    async def test_management_chain_exists(self, seeded):
        with_manager = (
            await seeded.execute(
                text("SELECT COUNT(*) FROM employees WHERE manager_id IS NOT NULL")
            )
        ).scalar_one()
        assert with_manager > 150

    async def test_demo_logins_are_linked_to_employee_records(self, seeded):
        linked = (
            await seeded.execute(text("SELECT COUNT(*) FROM employees WHERE user_id IS NOT NULL"))
        ).scalar_one()
        assert linked == 3

    async def test_money_is_stored_as_integer_minor_units(self, seeded):
        column_type = (
            await seeded.execute(
                text(
                    "SELECT DATA_TYPE FROM information_schema.COLUMNS "
                    "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'expenses' "
                    "AND COLUMN_NAME = 'amount_cents'"
                )
            )
        ).scalar_one()
        assert column_type == "bigint"

    async def test_permissions_grant_public_documents_to_employees(self, seeded):
        count = (
            await seeded.execute(
                text(
                    "SELECT COUNT(*) FROM permissions "
                    "WHERE subject_role = 'employee' AND resource_tag = 'public'"
                )
            )
        ).scalar_one()
        assert count == 1

    async def test_the_seeded_admin_can_actually_log_in(self, seeded, client):
        from scripts.seed import DEMO_PASSWORD, EMAIL_DOMAIN, ORG_SLUG

        response = await client.post(
            "/auth/login",
            json={
                "organization_slug": ORG_SLUG,
                "email": f"admin@{EMAIL_DOMAIN}",
                "password": DEMO_PASSWORD,
            },
        )
        assert response.status_code == 200, response.text
