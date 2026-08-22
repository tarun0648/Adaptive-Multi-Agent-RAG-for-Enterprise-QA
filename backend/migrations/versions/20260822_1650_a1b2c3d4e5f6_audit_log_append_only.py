"""Make audit_log append-only with database triggers.

A separate migration from the schema, deliberately. The schema migration is
machine-generated and gets regenerated whenever models change; hand-written DDL
living inside it would be silently lost the next time someone runs
`alembic revision --autogenerate`.

The guarantee itself: an audit trail the application can edit is worth very
little exactly when it matters, which is when someone wants it to say something
else. These triggers make UPDATE and DELETE on audit_log fail for every client
-- this application, a future migration, and anyone holding a MySQL prompt.
Removing the guarantee requires dropping a trigger, which is a privileged and
visible act rather than a quiet one.
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "a1b2c3d4e5f6"
down_revision: str | None = "2e3f146ec8d6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Install the append-only triggers."""
    # SIGNAL SQLSTATE '45000' is the standard way to raise a user-defined error
    # from a MySQL trigger; it aborts the statement and rolls back.
    op.execute(
        """
        CREATE TRIGGER audit_log_no_update
        BEFORE UPDATE ON audit_log
        FOR EACH ROW
        SIGNAL SQLSTATE '45000'
        SET MESSAGE_TEXT = 'audit_log is append-only: UPDATE is not permitted'
        """
    )
    op.execute(
        """
        CREATE TRIGGER audit_log_no_delete
        BEFORE DELETE ON audit_log
        FOR EACH ROW
        SIGNAL SQLSTATE '45000'
        SET MESSAGE_TEXT = 'audit_log is append-only: DELETE is not permitted'
        """
    )


def downgrade() -> None:
    """Remove the append-only triggers."""
    op.execute("DROP TRIGGER IF EXISTS audit_log_no_delete")
    op.execute("DROP TRIGGER IF EXISTS audit_log_no_update")
