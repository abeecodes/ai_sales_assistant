"""add customer information history

Revision ID: 6ea16eeb19a8
Revises: 54d86fb08013
Create Date: 2026-12-28 18:41:13.755061
"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = '6ea16eeb19a8'
down_revision: Union[str, None] = '54d86fb08013'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None



def upgrade() -> None:
    op.create_table(
        "customer_information_history",
        sa.Column("customer_id", sa.Uuid(), nullable=False),
        sa.Column("contact_id", sa.Uuid(), nullable=True),
        sa.Column("field_name", sa.String(length=100), nullable=False),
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
        sa.Column("source", sa.String(length=50), nullable=True),
        sa.Column("confidence_score", sa.Double(), nullable=True),
        sa.Column("is_correction", sa.Boolean(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("id", sa.Uuid(), nullable=False),

        sa.CheckConstraint(
            "field_name IN ("
            "'full_name', 'company_name', 'preferred_contact_method', "
            "'email', 'phone'"
            ")",
            name=op.f("ck_customer_information_history_valid_field_name"),
        ),

        sa.CheckConstraint(
            "confidence_score IS NULL OR "
            "(confidence_score >= 0 AND confidence_score <= 1)",
            name=op.f(
                "ck_customer_information_history_valid_confidence_score"
            ),
        ),

        sa.ForeignKeyConstraint(
            ["contact_id"],
            ["customer_contacts.id"],
            name=op.f(
                "fk_customer_information_history_contact_id_customer_contacts"
            ),
            ondelete="SET NULL",
        ),

        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.id"],
            name=op.f(
                "fk_customer_information_history_customer_id_customers"
            ),
            ondelete="CASCADE",
        ),

        sa.PrimaryKeyConstraint(
            "id",
            name=op.f("pk_customer_information_history"),
        ),
    )

    op.create_index(
        "ix_customer_information_history_contact_id",
        "customer_information_history",
        ["contact_id"],
        unique=False,
    )

    op.create_index(
        "ix_customer_information_history_customer_id",
        "customer_information_history",
        ["customer_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_customer_information_history_customer_id",
        table_name="customer_information_history",
    )

    op.drop_index(
        "ix_customer_information_history_contact_id",
        table_name="customer_information_history",
    )

    op.drop_table("customer_information_history")