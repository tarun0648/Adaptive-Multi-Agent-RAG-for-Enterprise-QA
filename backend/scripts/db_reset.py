"""Drop every table and trigger in the configured database.

MySQL DDL is not transactional: a migration that fails halfway leaves the tables
it already created behind, and the next ``alembic upgrade`` then fails with
"table already exists" -- an error that points at the wrong problem. This script
gets back to a genuinely empty database.

Destructive by design, so it refuses to run against a database whose name does
not look like a development or test one. Losing a production schema to a
convenience script is a well-trodden path.
"""

from __future__ import annotations

import asyncio
import sys

from sqlalchemy import text

from argus.config import get_settings
from argus.db.engine import create_engine
from argus.logging import configure_logging, get_logger

logger = get_logger(__name__)

SAFE_NAME_MARKERS = ("test", "dev", "local", "argus")


async def reset() -> int:
    """Drop all triggers then all tables. Returns the number of tables dropped."""
    settings = get_settings()
    name = settings.database.name

    if settings.is_production:
        raise SystemExit("Refusing to reset a database while ARGUS_ENVIRONMENT=production.")
    if not any(marker in name.lower() for marker in SAFE_NAME_MARKERS):
        raise SystemExit(
            f"Refusing to reset database {name!r}: the name does not look like a "
            f"development or test database (expected one of {SAFE_NAME_MARKERS})."
        )

    engine = create_engine(settings)
    try:
        async with engine.begin() as connection:
            triggers = (
                (
                    await connection.execute(
                        text(
                            "SELECT TRIGGER_NAME FROM information_schema.TRIGGERS "
                            "WHERE TRIGGER_SCHEMA = :schema"
                        ),
                        {"schema": name},
                    )
                )
                .scalars()
                .all()
            )
            for trigger in triggers:
                await connection.execute(text(f"DROP TRIGGER IF EXISTS `{trigger}`"))

            # Foreign keys form cycles (departments.head_employee_id <->
            # employees.department_id), so there is no drop order that works
            # without disabling the checks.
            await connection.execute(text("SET FOREIGN_KEY_CHECKS = 0"))
            tables = (await connection.execute(text("SHOW TABLES"))).scalars().all()
            for table in tables:
                await connection.execute(text(f"DROP TABLE IF EXISTS `{table}`"))
            await connection.execute(text("SET FOREIGN_KEY_CHECKS = 1"))
    finally:
        await engine.dispose()

    logger.info("database_reset", database=name, tables=len(tables), triggers=len(triggers))
    return len(tables)


def main() -> None:
    """CLI entry point."""
    configure_logging(level="INFO", log_format="console")
    dropped = asyncio.run(reset())
    sys.stdout.write(f"Dropped {dropped} tables.\n")


if __name__ == "__main__":
    main()
