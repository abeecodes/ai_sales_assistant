from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any
from uuid import UUID

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from sales_assistant.infrastructure.database.base import (
    Base,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
)

if TYPE_CHECKING:
    from sales_assistant.infrastructure.database.models.source import DocumentVersion


class Service(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "services"

    service_code: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    slug: Mapped[str] = mapped_column(String(160), unique=True, nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="active", nullable=False)
    current_version_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("service_versions.id", use_alter=True, name="fk_services_current_version")
    )

    versions: Mapped[list[ServiceVersion]] = relationship(
        back_populates="service",
        cascade="all, delete-orphan",
        foreign_keys="ServiceVersion.service_id",
    )
    current_version: Mapped[ServiceVersion | None] = relationship(
        foreign_keys=[current_version_id], post_update=True
    )


class ServiceVersion(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "service_versions"
    __table_args__ = (
        UniqueConstraint("service_id", "version_number"),
        CheckConstraint(
            "status IN ('proposed', 'in_review', 'approved', 'superseded', 'rejected')",
            name="valid_status",
        ),
    )

    service_id: Mapped[UUID] = mapped_column(
        ForeignKey("services.id", ondelete="CASCADE"), nullable=False
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    name: Mapped[str] = mapped_column(String(250), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    scope: Mapped[str | None] = mapped_column(Text)
    jurisdiction: Mapped[str | None] = mapped_column(String(150))
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, default=dict, nullable=False
    )
    status: Mapped[str] = mapped_column(String(30), default="proposed", nullable=False)
    change_summary: Mapped[str | None] = mapped_column(Text)
    approved_at: Mapped[datetime | None] = mapped_column()

    service: Mapped[Service] = relationship(back_populates="versions", foreign_keys=[service_id])
    requirements: Mapped[list[ServiceRequirement]] = relationship(
        back_populates="service_version", cascade="all, delete-orphan"
    )
    questions: Mapped[list[ServiceQuestion]] = relationship(
        back_populates="service_version", cascade="all, delete-orphan"
    )


class ServiceRequirement(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "service_requirements"
    __table_args__ = (
        UniqueConstraint("service_version_id", "requirement_code"),
        CheckConstraint(
            "requirement_type IN ("
            "'eligibility', 'document', 'regulatory', "
            "'operational', 'customer_information', 'other'"
            ")",
            name="valid_requirement_type",
        ),
    )

    service_version_id: Mapped[UUID] = mapped_column(
        ForeignKey("service_versions.id", ondelete="CASCADE"), nullable=False
    )
    requirement_code: Mapped[str] = mapped_column(String(120), nullable=False)
    name: Mapped[str] = mapped_column(String(250), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    requirement_type: Mapped[str] = mapped_column(String(40), nullable=False)
    is_mandatory: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    applicability_conditions: Mapped[dict[str, Any]] = mapped_column(
        JSONB, default=dict, nullable=False
    )
    validation_rules: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)
    confidence_score: Mapped[Decimal | None] = mapped_column(Numeric(5, 4))

    service_version: Mapped[ServiceVersion] = relationship(back_populates="requirements")
    question_links: Mapped[list[QuestionRequirementLink]] = relationship(
        back_populates="requirement", cascade="all, delete-orphan"
    )


class ServiceQuestion(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "service_questions"
    __table_args__ = (
        UniqueConstraint("service_version_id", "question_code"),
        CheckConstraint(
            "answer_type IN ("
            "'text', 'integer', 'decimal', 'boolean', 'date', "
            "'single_choice', 'multiple_choice', 'email', "
            "'phone', 'file', 'structured'"
            ")",
            name="valid_answer_type",
        ),
    )

    service_version_id: Mapped[UUID] = mapped_column(
        ForeignKey("service_versions.id", ondelete="CASCADE"), nullable=False
    )
    question_code: Mapped[str] = mapped_column(String(120), nullable=False)
    question_text: Mapped[str] = mapped_column(Text, nullable=False)
    question_purpose: Mapped[str | None] = mapped_column(Text)
    answer_type: Mapped[str] = mapped_column(String(40), nullable=False)
    answer_schema: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)
    is_mandatory: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    validation_rules: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)
    trigger_conditions: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)
    display_order: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    service_version: Mapped[ServiceVersion] = relationship(back_populates="questions")
    requirement_links: Mapped[list[QuestionRequirementLink]] = relationship(
        back_populates="question", cascade="all, delete-orphan"
    )


class QuestionRequirementLink(Base):
    __tablename__ = "question_requirement_links"
    __table_args__ = (UniqueConstraint("question_id", "requirement_id"),)

    question_id: Mapped[UUID] = mapped_column(
        ForeignKey("service_questions.id", ondelete="CASCADE"), primary_key=True
    )
    requirement_id: Mapped[UUID] = mapped_column(
        ForeignKey("service_requirements.id", ondelete="CASCADE"), primary_key=True
    )

    question: Mapped[ServiceQuestion] = relationship(back_populates="requirement_links")
    requirement: Mapped[ServiceRequirement] = relationship(back_populates="question_links")


class DocumentChunkSet(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """
    Represents one processing configuration applied to a document version.

    A new chunk set is created whenever the processing profile changes.
    Previous chunk sets are retained for traceability.
    """

    __tablename__ = "document_chunk_sets"
    __table_args__ = (
        UniqueConstraint(
            "document_version_id",
            "profile_hash",
            name="uq_chunk_set_version_profile",
        ),
        Index(
            "uq_document_chunk_sets_active",
            "document_version_id",
            unique=True,
            postgresql_where=text("is_active = true"),
        ),
    )

    document_version_id: Mapped[UUID] = mapped_column(
        ForeignKey("document_versions.id", ondelete="CASCADE"),
        nullable=False,
    )

    # SHA-256 hash of the complete processing configuration.
    profile_hash: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    # Stores the actual configuration for reproducibility.
    processing_profile: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )

    is_active: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )

    document_version: Mapped[DocumentVersion] = relationship(
        back_populates="chunk_sets",
    )

    chunks: Mapped[list[DocumentChunk]] = relationship(
        back_populates="chunk_set",
        cascade="all, delete-orphan",
        order_by="DocumentChunk.chunk_index",
    )


class DocumentChunk(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint(
            "chunk_set_id",
            "chunk_index",
            name="uq_document_chunks_set_index",
        ),
        Index(
            "ix_document_chunks_content_hash",
            "content_hash",
        ),
        Index(
            "ix_document_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    chunk_set_id: Mapped[UUID] = mapped_column(
        ForeignKey("document_chunk_sets.id", ondelete="CASCADE"),
        nullable=False,
    )

    chunk_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    content: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    token_count: Mapped[int | None] = mapped_column(Integer)

    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(384),
    )

    chunk_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )

    content_hash: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    chunk_set: Mapped[DocumentChunkSet] = relationship(
        back_populates="chunks",
    )
