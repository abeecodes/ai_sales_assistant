
"""add lead qualifications and history

Revision ID: 54d86fb08013
Revises: 7cadd5675193
Create Date: 2026-12-28 18:33:34.759003
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "54d86fb08013"
down_revision: Union[str, None] = "7cadd5675193"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "lead_qualifications",
        sa.Column("lead_id", sa.Uuid(), nullable=False),
        sa.Column("topic", sa.String(length=100), nullable=False),
        sa.Column(
            "value",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column("status", sa.String(length=30), nullable=False),
        sa.Column(
            "confidence_score",
            sa.Numeric(precision=5, scale=4),
            nullable=True,
        ),
        sa.Column("source", sa.String(length=50), nullable=True),
        sa.Column("is_correction", sa.Boolean(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('missing', 'provided', 'unclear', 'confirmed')",
            name=op.f("ck_lead_qualifications_valid_status"),
        ),
        sa.CheckConstraint(
            "topic IN ("
            "'budget', 'business_activity', 'license_type', "
            "'jurisdiction', 'incorporation_location', 'start_timeline'"
            ")",
            name=op.f("ck_lead_qualifications_valid_topic"),
        ),
        sa.CheckConstraint(
            "confidence_score IS NULL OR "
            "(confidence_score >= 0 AND confidence_score <= 1)",
            name=op.f(
                "ck_lead_qualifications_valid_confidence_score"
            ),
        ),
        sa.ForeignKeyConstraint(
            ["lead_id"],
            ["leads.id"],
            name=op.f("fk_lead_qualifications_lead_id_leads"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "id",
            name=op.f("pk_lead_qualifications"),
        ),
        sa.UniqueConstraint(
            "lead_id",
            "topic",
            name="uq_lead_qualifications_lead_topic",
        ),
    )

    op.create_index(
        "ix_lead_qualifications_lead_id",
        "lead_qualifications",
        ["lead_id"],
        unique=False,
    )

    op.create_table(
        "lead_qualification_history",
        sa.Column("lead_id", sa.Uuid(), nullable=False),
        sa.Column("qualification_id", sa.Uuid(), nullable=True),
        sa.Column(
            "previous_value",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column(
            "new_value",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column("previous_status", sa.String(length=30), nullable=True),
        sa.Column("new_status", sa.String(length=30), nullable=True),
        sa.Column(
            "confidence_score",
            sa.Numeric(precision=5, scale=4),
            nullable=True,
        ),
        sa.Column("is_correction", sa.Boolean(), nullable=False),
        sa.Column("source", sa.String(length=50), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.CheckConstraint(
            "confidence_score IS NULL OR "
            "(confidence_score >= 0 AND confidence_score <= 1)",
            name=op.f(
                "ck_lead_qualification_history_valid_confidence_score"
            ),
        ),
        sa.ForeignKeyConstraint(
            ["lead_id"],
            ["leads.id"],
            name=op.f(
                "fk_lead_qualification_history_lead_id_leads"
            ),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["qualification_id"],
            ["lead_qualifications.id"],
            name=op.f(
                "fk_lead_qualification_history_qualification_id_"
                "lead_qualifications"
            ),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint(
            "id",
            name=op.f("pk_lead_qualification_history"),
        ),
    )

    op.create_index(
        "ix_lead_qualification_history_lead_id",
        "lead_qualification_history",
        ["lead_id"],
        unique=False,
    )

    op.create_index(
        "ix_lead_qualification_history_qualification_id",
        "lead_qualification_history",
        ["qualification_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_lead_qualification_history_qualification_id",
        table_name="lead_qualification_history",
    )

    op.drop_index(
        "ix_lead_qualification_history_lead_id",
        table_name="lead_qualification_history",
    )

    op.drop_table("lead_qualification_history")

    op.drop_index(
        "ix_lead_qualifications_lead_id",
        table_name="lead_qualifications",
    )

    op.drop_table("lead_qualifications")
