"""add document chunk full text search index

Revision ID: 1772815bedf6
Revises: c0f98208dd01
Create Date: 2026-12-21 16:27:40.046886
"""

from typing import Sequence, Union

from alembic import op


revision: str = "1772815bedf6"
down_revision: Union[str, None] = "c0f98208dd01"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
        CREATE INDEX ix_document_chunks_content_fts
        ON document_chunks
        USING GIN (
            to_tsvector('english', content)
        );
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DROP INDEX IF EXISTS ix_document_chunks_content_fts;
        """
    )
