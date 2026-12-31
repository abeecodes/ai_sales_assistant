"""Make crawl timestamp timezone-aware.

Revision ID: f65c06dc1dea
Revises: 0001_offline_knowledge
"""

from alembic import op
import sqlalchemy as sa


revision = "f65c06dc1dea"
down_revision = "0001_offline_knowledge"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    # ---------------------------------------------------------
    # Ensure the question-requirement unique constraint exists.
    # The original historical schema already defines it.
    # ---------------------------------------------------------

    existing_constraints = inspector.get_unique_constraints(
        "question_requirement_links"
    )

    constraint_exists = any(
        constraint.get("name") == "uq_question_requirement_links_question_id"
        or constraint.get("column_names") == ["question_id", "requirement_id"]
        for constraint in existing_constraints
    )

    if not constraint_exists:
        op.create_unique_constraint(
            "uq_question_requirement_links_question_id",
            "question_requirement_links",
            ["question_id", "requirement_id"],
        )

    # ---------------------------------------------------------
    # Make last_crawled_at timezone-aware only if necessary.
    # ---------------------------------------------------------

    columns = inspector.get_columns("website_pages")

    last_crawled_column = next(
        (
            column
            for column in columns
            if column["name"] == "last_crawled_at"
        ),
        None,
    )

    if last_crawled_column is None:
        raise RuntimeError(
            "Expected website_pages.last_crawled_at column was not found."
        )

    column_type = last_crawled_column["type"]

    if not getattr(column_type, "timezone", False):
        op.alter_column(
            "website_pages",
            "last_crawled_at",
            existing_type=column_type,
            type_=sa.DateTime(timezone=True),
            existing_nullable=True,
            postgresql_using="last_crawled_at AT TIME ZONE 'UTC'",
        )


def downgrade() -> None:
    # The original baseline already defines the unique constraint
    # and a timezone-aware timestamp. Therefore, there is no
    # baseline change to reverse here.
    #
    # Intentionally leave both intact.
    pass