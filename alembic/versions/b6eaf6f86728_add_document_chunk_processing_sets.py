
"""add document chunk processing sets

Revision ID: b6eaf6f86728
Revises: f65c06dc1dea
Create Date: 2026-12-17 13:03:30.042115
"""

from typing import Sequence, Union
from uuid import uuid4
import hashlib
import json

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "b6eaf6f86728"
down_revision: Union[str, None] = "f65c06dc1dea"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None



def upgrade() -> None:
    # 1. Create the chunk-set table.
    op.create_table(
        "document_chunk_sets",
        sa.Column("document_version_id", sa.Uuid(), nullable=False),
        sa.Column("profile_hash", sa.String(64), nullable=False),
        sa.Column(
            "processing_profile",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column("is_active", sa.Boolean(), nullable=False),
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
        sa.ForeignKeyConstraint(
            ["document_version_id"],
            ["document_versions.id"],
            name=op.f(
                "fk_document_chunk_sets_document_version_id_document_versions"
            ),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_document_chunk_sets")),
        sa.UniqueConstraint(
            "document_version_id",
            "profile_hash",
            name="uq_chunk_set_version_profile",
        ),
    )

    # 2. Add nullable chunk_set_id first.
    op.add_column(
        "document_chunks",
        sa.Column("chunk_set_id", sa.Uuid(), nullable=True),
    )

    # 3. Define a legacy processing profile.
    legacy_profile = {
        "chunker": "legacy_migration",
        "chunker_version": "0",
        "note": "Migrated from the previous document_chunks schema",
    }

    serialized_profile = json.dumps(
        legacy_profile,
        sort_keys=True,
        separators=(",", ":"),
    )

    legacy_profile_hash = hashlib.sha256(
        serialized_profile.encode("utf-8")
    ).hexdigest()

    # 4. Create a legacy chunk set for every document version
    # that has existing chunks, and assign its chunks to that set.
    op.execute(
        sa.text(
            """
            INSERT INTO document_chunk_sets (
                id,
                document_version_id,
                profile_hash,
                processing_profile,
                is_active
            )
            SELECT
                gen_random_uuid(),
                document_version_id,
                :profile_hash,
                CAST(:profile AS JSONB),
                TRUE
            FROM document_chunks
            GROUP BY document_version_id
            """
        ).bindparams(
            profile_hash=legacy_profile_hash,
            profile=serialized_profile,
        )
    )

    # 5. Backfill the new relationship.
    op.execute(
        sa.text(
            """
            UPDATE document_chunks AS chunks
            SET chunk_set_id = chunk_sets.id
            FROM document_chunk_sets AS chunk_sets
            WHERE chunks.document_version_id =
                  chunk_sets.document_version_id
              AND chunk_sets.profile_hash = :profile_hash
            """
        ).bindparams(profile_hash=legacy_profile_hash)
    )

    # 6. Make chunk_set_id mandatory after backfilling.
    op.alter_column(
        "document_chunks",
        "chunk_set_id",
        existing_type=sa.Uuid(),
        nullable=False,
    )

    # 7. Remove the old relationship.
    op.drop_constraint(
        op.f("uq_document_chunks_document_version_id"),
        "document_chunks",
        type_="unique",
    )

    op.drop_constraint(
        op.f(
            "fk_document_chunks_document_version_id_document_versions"
        ),
        "document_chunks",
        type_="foreignkey",
    )

    # 8. Add the new relationship and uniqueness constraint.
    op.create_foreign_key(
        op.f(
            "fk_document_chunks_chunk_set_id_document_chunk_sets"
        ),
        "document_chunks",
        "document_chunk_sets",
        ["chunk_set_id"],
        ["id"],
        ondelete="CASCADE",
    )

    op.create_unique_constraint(
        "uq_document_chunks_set_index",
        "document_chunks",
        ["chunk_set_id", "chunk_index"],
    )

    # 9. Drop the old document_version_id column.
    op.drop_column(
        "document_chunks",
        "document_version_id",
    )

    # 10. Only one active chunk set per document version.
    op.create_index(
        "uq_document_chunk_sets_active",
        "document_chunk_sets",
        ["document_version_id"],
        unique=True,
        postgresql_where=sa.text("is_active = true"),
    )



def downgrade() -> None:
    # 1. Restore the old document_version_id column.
    op.add_column(
        "document_chunks",
        sa.Column("document_version_id", sa.Uuid(), nullable=True),
    )

    connection = op.get_bind()

    # 2. Recover document_version_id through the chunk-set relationship.
    connection.execute(
        sa.text(
            """
            UPDATE document_chunks AS chunks
            SET document_version_id = chunk_sets.document_version_id
            FROM document_chunk_sets AS chunk_sets
            WHERE chunks.chunk_set_id = chunk_sets.id
            """
        )
    )

    # 3. Make the restored column mandatory.
    op.alter_column(
        "document_chunks",
        "document_version_id",
        existing_type=sa.Uuid(),
        nullable=False,
    )

    # 4. Remove the new chunk-set constraints.
    op.drop_constraint(
        "uq_document_chunks_set_index",
        "document_chunks",
        type_="unique",
    )

    op.drop_constraint(
        op.f(
            "fk_document_chunks_chunk_set_id_document_chunk_sets"
        ),
        "document_chunks",
        type_="foreignkey",
    )

    # 5. Restore the old document-version constraints.
    op.create_foreign_key(
        op.f(
            "fk_document_chunks_document_version_id_document_versions"
        ),
        "document_chunks",
        "document_versions",
        ["document_version_id"],
        ["id"],
        ondelete="CASCADE",
    )

    op.create_unique_constraint(
        op.f("uq_document_chunks_document_version_id"),
        "document_chunks",
        ["document_version_id", "chunk_index"],
    )

    # 6. Remove the new chunk-set relationship.
    op.drop_column(
        "document_chunks",
        "chunk_set_id",
    )

    op.drop_index(
        "uq_document_chunk_sets_active",
        table_name="document_chunk_sets",
    )

    op.drop_table("document_chunk_sets")
