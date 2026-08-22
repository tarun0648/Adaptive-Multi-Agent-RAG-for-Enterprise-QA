"""Add is_parent to document_chunks.

Chunking produces two levels. Children are embedded and searched; parents are
stored but never indexed, so retrieval can find a precise passage and then widen
to its surrounding context ("small-to-big").

The flag is explicit rather than inferred. "Has no parent_chunk_id" would also
match an orphaned child, and "has no qdrant_point_id" would conflate a parent
with a child whose indexing failed -- which is exactly the distinction the
ingestion status endpoint has to report.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "6f5b76d469ef"
down_revision: str | None = "a1b2c3d4e5f6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add the column, defaulting existing rows to child chunks."""
    op.add_column(
        "document_chunks",
        sa.Column("is_parent", sa.Boolean(), server_default="0", nullable=False),
    )


def downgrade() -> None:
    """Drop the column."""
    op.drop_column("document_chunks", "is_parent")
