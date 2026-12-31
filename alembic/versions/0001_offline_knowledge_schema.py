"""Initial offline knowledge pipeline schema.

Revision ID: 0001_offline_knowledge
Revises:
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from pgvector.sqlalchemy import Vector


revision = "0001_offline_knowledge"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    # ---------------------------------------------------------
    # Website source and crawling
    # ---------------------------------------------------------

    op.create_table(
        "website_sources",
        sa.Column("source_slot", sa.String(20), nullable=False),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("base_url", sa.Text(), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("crawl_config", postgresql.JSONB(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint(
            "source_slot = 'primary'",
            name="ck_website_sources_one_primary_source_slot",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_website_sources"),
        sa.UniqueConstraint(
            "source_slot",
            name="uq_website_sources_source_slot",
        ),
    )

    op.create_table(
        "website_pages",
        sa.Column("source_id", sa.Uuid(), nullable=False),
        sa.Column("url", sa.Text(), nullable=False),
        sa.Column("normalized_url", sa.Text(), nullable=False),
        sa.Column("page_type", sa.String(30), nullable=False),
        sa.Column("crawl_status", sa.String(30), nullable=False),
        sa.Column("http_status", sa.Integer(), nullable=True),
        sa.Column("content_hash", sa.String(64), nullable=True),
        sa.Column(
            "last_crawled_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["website_sources.id"],
            name="fk_website_pages_source_id_website_sources",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_website_pages"),
        sa.UniqueConstraint(
            "source_id",
            "normalized_url",
            name="uq_website_pages_source_id",
        ),
    )

    op.create_table(
        "documents",
        sa.Column("page_id", sa.Uuid(), nullable=False),
        sa.Column("document_type", sa.String(30), nullable=False),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("current_version_id", sa.Uuid(), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(
            ["page_id"],
            ["website_pages.id"],
            name="fk_documents_page_id_website_pages",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_documents"),
    )

    op.create_table(
        "document_versions",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("raw_content", sa.Text(), nullable=True),
        sa.Column("cleaned_content", sa.Text(), nullable=False),
        sa.Column("extraction_metadata", postgresql.JSONB(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name="fk_document_versions_document_id_documents",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_document_versions"),
        sa.UniqueConstraint(
            "document_id",
            "version_number",
            name="uq_document_versions_document_id",
        ),
    )

    op.create_foreign_key(
        "fk_documents_current_version",
        "documents",
        "document_versions",
        ["current_version_id"],
        ["id"],
    )

    op.create_table(
        "document_chunks",
        sa.Column("document_version_id", sa.Uuid(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=True),
        sa.Column("embedding", Vector(384), nullable=True),
        sa.Column("chunk_metadata", postgresql.JSONB(), nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(
            ["document_version_id"],
            ["document_versions.id"],
            name="fk_document_chunks_document_version_id_document_versions",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_document_chunks"),
        sa.UniqueConstraint(
            "document_version_id",
            "chunk_index",
            name="uq_document_chunks_document_version_id",
        ),
    )

    op.create_index(
        "ix_document_chunks_content_hash",
        "document_chunks",
        ["content_hash"],
    )

    op.create_index(
        "ix_document_chunks_embedding_hnsw",
        "document_chunks",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )

    # ---------------------------------------------------------
    # Service knowledge
    # ---------------------------------------------------------

    op.create_table(
        "services",
        sa.Column("service_code", sa.String(100), nullable=False),
        sa.Column("slug", sa.String(160), nullable=False),
        sa.Column("status", sa.String(30), nullable=False),
        sa.Column("current_version_id", sa.Uuid(), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_services"),
        sa.UniqueConstraint(
            "service_code",
            name="uq_services_service_code",
        ),
        sa.UniqueConstraint(
            "slug",
            name="uq_services_slug",
        ),
    )

    op.create_table(
        "service_versions",
        sa.Column("service_id", sa.Uuid(), nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(250), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("scope", sa.Text(), nullable=True),
        sa.Column("jurisdiction", sa.String(150), nullable=True),
        sa.Column("metadata", postgresql.JSONB(), nullable=False),
        sa.Column("status", sa.String(30), nullable=False),
        sa.Column("change_summary", sa.Text(), nullable=True),
        sa.Column("approved_at", sa.DateTime(), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(
            ["service_id"],
            ["services.id"],
            name="fk_service_versions_service_id_services",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_service_versions"),
        sa.UniqueConstraint(
            "service_id",
            "version_number",
            name="uq_service_versions_service_id",
        ),
        sa.CheckConstraint(
            "status IN ('proposed', 'in_review', 'approved', "
            "'superseded', 'rejected')",
            name="ck_service_versions_valid_status",
        ),
    )

    op.create_foreign_key(
        "fk_services_current_version",
        "services",
        "service_versions",
        ["current_version_id"],
        ["id"],
    )

    op.create_table(
        "service_requirements",
        sa.Column("service_version_id", sa.Uuid(), nullable=False),
        sa.Column("requirement_code", sa.String(120), nullable=False),
        sa.Column("name", sa.String(250), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("requirement_type", sa.String(40), nullable=False),
        sa.Column("is_mandatory", sa.Boolean(), nullable=False),
        sa.Column("applicability_conditions", postgresql.JSONB(), nullable=False),
        sa.Column("validation_rules", postgresql.JSONB(), nullable=False),
        sa.Column("confidence_score", sa.Numeric(5, 4), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(
            ["service_version_id"],
            ["service_versions.id"],
            name="fk_service_requirements_service_version_id_service_versions",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_service_requirements"),
        sa.UniqueConstraint(
            "service_version_id",
            "requirement_code",
            name="uq_service_requirements_service_version_id",
        ),
        sa.CheckConstraint(
            "requirement_type IN ('eligibility', 'document', "
            "'regulatory', 'operational', 'customer_information', 'other')",
            name="ck_service_requirements_valid_requirement_type",
        ),
    )

    op.create_table(
        "service_questions",
        sa.Column("service_version_id", sa.Uuid(), nullable=False),
        sa.Column("question_code", sa.String(120), nullable=False),
        sa.Column("question_text", sa.Text(), nullable=False),
        sa.Column("question_purpose", sa.Text(), nullable=True),
        sa.Column("answer_type", sa.String(40), nullable=False),
        sa.Column("answer_schema", postgresql.JSONB(), nullable=False),
        sa.Column("is_mandatory", sa.Boolean(), nullable=False),
        sa.Column("validation_rules", postgresql.JSONB(), nullable=False),
        sa.Column("trigger_conditions", postgresql.JSONB(), nullable=False),
        sa.Column("display_order", sa.Integer(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(
            ["service_version_id"],
            ["service_versions.id"],
            name="fk_service_questions_service_version_id_service_versions",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_service_questions"),
        sa.UniqueConstraint(
            "service_version_id",
            "question_code",
            name="uq_service_questions_service_version_id",
        ),
        sa.CheckConstraint(
            "answer_type IN ('text', 'integer', 'decimal', 'boolean', "
            "'date', 'single_choice', 'multiple_choice', 'email', "
            "'phone', 'file', 'structured')",
            name="ck_service_questions_valid_answer_type",
        ),
    )

    op.create_table(
        "question_requirement_links",
        sa.Column("question_id", sa.Uuid(), nullable=False),
        sa.Column("requirement_id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(
            ["question_id"],
            ["service_questions.id"],
            name="fk_question_requirement_links_question_id_service_questions",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["requirement_id"],
            ["service_requirements.id"],
            name="fk_qrl_requirement",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "question_id",
            "requirement_id",
            name="pk_question_requirement_links",
        ),
        sa.UniqueConstraint(
            "question_id",
            "requirement_id",
            name="uq_question_requirement_links_question_id",
        ),
    )

    # ---------------------------------------------------------
    # Discovery and knowledge review
    # ---------------------------------------------------------

    op.create_table(
        "discovery_runs",
        sa.Column("run_type", sa.String(50), nullable=False),
        sa.Column("status", sa.String(30), nullable=False),
        sa.Column("llm_provider", sa.String(80), nullable=True),
        sa.Column("llm_model", sa.String(150), nullable=True),
        sa.Column("prompt_version", sa.String(80), nullable=True),
        sa.Column("started_at", sa.DateTime(), nullable=True),
        sa.Column("completed_at", sa.DateTime(), nullable=True),
        sa.Column("error_details", postgresql.JSONB(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_discovery_runs"),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed', 'cancelled')",
            name="ck_discovery_runs_valid_status",
        ),
    )

    op.create_table(
        "discovery_candidates",
        sa.Column("discovery_run_id", sa.Uuid(), nullable=False),
        sa.Column("parent_candidate_id", sa.Uuid(), nullable=True),
        sa.Column("candidate_type", sa.String(30), nullable=False),
        sa.Column("proposed_payload", postgresql.JSONB(), nullable=False),
        sa.Column("confidence_score", sa.Numeric(5, 4), nullable=True),
        sa.Column("validation_status", sa.String(30), nullable=False),
        sa.Column("review_status", sa.String(30), nullable=False),
        sa.Column("duplicate_of_id", sa.Uuid(), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(
            ["discovery_run_id"],
            ["discovery_runs.id"],
            name="fk_discovery_candidates_discovery_run_id_discovery_runs",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["parent_candidate_id"],
            ["discovery_candidates.id"],
            name="fk_dc_parent_candidate",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["duplicate_of_id"],
            ["discovery_candidates.id"],
            name="fk_dc_duplicate_of",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_discovery_candidates"),
        sa.CheckConstraint(
            "candidate_type IN ('service', 'requirement', 'question')",
            name="ck_discovery_candidates_valid_candidate_type",
        ),
        sa.CheckConstraint(
            "review_status IN ('pending', 'approved', 'rejected', 'changes_requested')",
            name="ck_discovery_candidates_valid_review_status",
        ),
        sa.CheckConstraint(
            "validation_status IN ('pending', 'passed', 'failed', 'needs_review')",
            name="ck_discovery_candidates_valid_validation_status",
        ),
        sa.CheckConstraint(
            "confidence_score IS NULL OR "
            "(confidence_score >= 0 AND confidence_score <= 1)",
            name="ck_discovery_candidates_confidence_between_zero_and_one",
        ),
    )

    op.create_table(
        "candidate_evidence",
        sa.Column("candidate_id", sa.Uuid(), nullable=False),
        sa.Column("document_chunk_id", sa.Uuid(), nullable=False),
        sa.Column("evidence_type", sa.String(30), nullable=False),
        sa.Column("quoted_text", sa.Text(), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(
            ["candidate_id"],
            ["discovery_candidates.id"],
            name="fk_candidate_evidence_candidate_id_discovery_candidates",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["document_chunk_id"],
            ["document_chunks.id"],
            name="fk_candidate_evidence_document_chunk_id_document_chunks",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_candidate_evidence"),
        sa.CheckConstraint(
            "evidence_type IN ('supporting', 'contradicting', 'contextual')",
            name="ck_candidate_evidence_valid_evidence_type",
        ),
    )

    op.create_table(
        "knowledge_reviews",
        sa.Column("candidate_id", sa.Uuid(), nullable=False),
        sa.Column("decision", sa.String(30), nullable=False),
        sa.Column("reviewer_id", sa.String(150), nullable=False),
        sa.Column("review_notes", sa.Text(), nullable=True),
        sa.Column("reviewed_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(
            ["candidate_id"],
            ["discovery_candidates.id"],
            name="fk_knowledge_reviews_candidate_id_discovery_candidates",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_knowledge_reviews"),
        sa.CheckConstraint(
            "decision IN ('approved', 'rejected', 'changes_requested')",
            name="ck_knowledge_reviews_valid_decision",
        ),
    )


def downgrade() -> None:
    op.drop_table("knowledge_reviews")
    op.drop_table("candidate_evidence")
    op.drop_table("discovery_candidates")
    op.drop_table("discovery_runs")

    op.drop_table("question_requirement_links")
    op.drop_table("service_questions")
    op.drop_table("service_requirements")
    op.drop_constraint(
        "fk_services_current_version",
        "services",
        type_="foreignkey",
    )
    op.drop_table("service_versions")
    op.drop_table("services")

    op.drop_index(
        "ix_document_chunks_embedding_hnsw",
        table_name="document_chunks",
    )
    op.drop_index(
        "ix_document_chunks_content_hash",
        table_name="document_chunks",
    )
    op.drop_table("document_chunks")
    op.drop_constraint(
        "fk_documents_current_version",
        "documents",
        type_="foreignkey",
    )
    op.drop_table("document_versions")
    op.drop_table("documents")
    op.drop_table("website_pages")
    op.drop_table("website_sources")