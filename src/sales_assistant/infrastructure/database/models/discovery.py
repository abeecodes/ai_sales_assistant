from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from sqlalchemy import CheckConstraint, ForeignKey, Numeric, String, Text, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from sales_assistant.infrastructure.database.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class DiscoveryRun(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "discovery_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed', 'cancelled')",
            name="valid_status",
        ),
    )

    run_type: Mapped[str] = mapped_column(String(50), nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="pending", nullable=False)
    llm_provider: Mapped[str | None] = mapped_column(String(80))
    llm_model: Mapped[str | None] = mapped_column(String(150))
    prompt_version: Mapped[str | None] = mapped_column(String(80))
    started_at: Mapped[datetime | None] = mapped_column()
    completed_at: Mapped[datetime | None] = mapped_column()
    error_details: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)

    candidates: Mapped[list[DiscoveryCandidate]] = relationship(
        back_populates="discovery_run", cascade="all, delete-orphan"
    )


class DiscoveryCandidate(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "discovery_candidates"
    __table_args__ = (
        CheckConstraint(
            "candidate_type IN ('service', 'requirement', 'question')", name="valid_candidate_type"
        ),
        CheckConstraint(
            "review_status IN ('pending', 'approved', 'rejected', 'changes_requested')",
            name="valid_review_status",
        ),
        CheckConstraint(
            "validation_status IN ('pending', 'passed', 'failed', 'needs_review')",
            name="valid_validation_status",
        ),
        CheckConstraint(
            "confidence_score IS NULL OR (confidence_score >= 0 AND confidence_score <= 1)",
            name="confidence_between_zero_and_one",
        ),
    )

    discovery_run_id: Mapped[UUID] = mapped_column(
        ForeignKey("discovery_runs.id", ondelete="CASCADE"), nullable=False
    )
    parent_candidate_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("discovery_candidates.id", ondelete="SET NULL")
    )
    candidate_type: Mapped[str] = mapped_column(String(30), nullable=False)
    proposed_payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    confidence_score: Mapped[Decimal | None] = mapped_column(Numeric(5, 4))
    validation_status: Mapped[str] = mapped_column(String(30), default="pending", nullable=False)
    review_status: Mapped[str] = mapped_column(String(30), default="pending", nullable=False)
    duplicate_of_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("discovery_candidates.id", ondelete="SET NULL")
    )

    discovery_run: Mapped[DiscoveryRun] = relationship(back_populates="candidates")
    evidence: Mapped[list[CandidateEvidence]] = relationship(
        back_populates="candidate", cascade="all, delete-orphan"
    )
    reviews: Mapped[list[KnowledgeReview]] = relationship(
        back_populates="candidate", cascade="all, delete-orphan"
    )


class CandidateEvidence(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "candidate_evidence"
    __table_args__ = (
        CheckConstraint(
            "evidence_type IN ('supporting', 'contradicting', 'contextual')",
            name="valid_evidence_type",
        ),
    )

    candidate_id: Mapped[UUID] = mapped_column(
        ForeignKey("discovery_candidates.id", ondelete="CASCADE"), nullable=False
    )
    document_chunk_id: Mapped[UUID] = mapped_column(
        ForeignKey("document_chunks.id", ondelete="RESTRICT"), nullable=False
    )
    evidence_type: Mapped[str] = mapped_column(String(30), default="supporting", nullable=False)
    quoted_text: Mapped[str | None] = mapped_column(Text)

    candidate: Mapped[DiscoveryCandidate] = relationship(back_populates="evidence")


class KnowledgeReview(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "knowledge_reviews"
    __table_args__ = (
        CheckConstraint(
            "decision IN ('approved', 'rejected', 'changes_requested')", name="valid_decision"
        ),
    )

    candidate_id: Mapped[UUID] = mapped_column(
        ForeignKey("discovery_candidates.id", ondelete="RESTRICT"), nullable=False
    )
    decision: Mapped[str] = mapped_column(String(30), nullable=False)
    reviewer_id: Mapped[str] = mapped_column(String(150), nullable=False)
    review_notes: Mapped[str | None] = mapped_column(Text)
    reviewed_at: Mapped[datetime] = mapped_column(server_default=text("now()"), nullable=False)

    candidate: Mapped[DiscoveryCandidate] = relationship(back_populates="reviews")
