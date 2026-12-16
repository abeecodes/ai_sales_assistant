"""Initial offline knowledge pipeline schema.

Revision ID: 0001_offline_knowledge
Revises:
"""
from alembic import op

from sales_assistant.infrastructure.database.base import Base
from sales_assistant.infrastructure.database import models  # noqa: F401 - register all models

revision = "0001_offline_knowledge"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # pgvector must exist before SQLAlchemy creates VECTOR(384) columns.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    Base.metadata.create_all(bind=op.get_bind())


def downgrade() -> None:
    Base.metadata.drop_all(bind=op.get_bind())
