from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

if TYPE_CHECKING:
    from sales_assistant.infrastructure.database.models.knowledge import DocumentChunkSet
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from sales_assistant.infrastructure.database.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class WebsiteSource(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "website_sources"
    __table_args__ = (CheckConstraint("source_slot = 'primary'", name="one_primary_source_slot"),)

    # A constant unique slot makes a second source impossible at database level.
    source_slot: Mapped[str] = mapped_column(
        String(20), unique=True, default="primary", nullable=False
    )
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    base_url: Mapped[str] = mapped_column(Text, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    crawl_config: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)

    pages: Mapped[list[WebsitePage]] = relationship(
        back_populates="source", cascade="all, delete-orphan"
    )


class WebsitePage(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "website_pages"
    __table_args__ = (UniqueConstraint("source_id", "normalized_url"),)

    source_id: Mapped[UUID] = mapped_column(
        ForeignKey("website_sources.id", ondelete="CASCADE"), nullable=False
    )
    url: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_url: Mapped[str] = mapped_column(Text, nullable=False)
    page_type: Mapped[str] = mapped_column(String(30), default="html", nullable=False)
    crawl_status: Mapped[str] = mapped_column(String(30), default="pending", nullable=False)
    http_status: Mapped[int | None] = mapped_column(Integer)
    content_hash: Mapped[str | None] = mapped_column(String(64))
    last_crawled_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    error_message: Mapped[str | None] = mapped_column(Text)

    source: Mapped[WebsiteSource] = relationship(back_populates="pages")
    documents: Mapped[list[Document]] = relationship(
        back_populates="page", cascade="all, delete-orphan"
    )


class Document(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "documents"

    page_id: Mapped[UUID] = mapped_column(
        ForeignKey("website_pages.id", ondelete="CASCADE"), nullable=False
    )
    document_type: Mapped[str] = mapped_column(String(30), nullable=False)
    title: Mapped[str | None] = mapped_column(Text)
    current_version_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("document_versions.id", use_alter=True, name="fk_documents_current_version")
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    page: Mapped[WebsitePage] = relationship(back_populates="documents", foreign_keys=[page_id])
    versions: Mapped[list[DocumentVersion]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        foreign_keys="DocumentVersion.document_id",
    )
    indexed_version_id: Mapped[UUID | None] = mapped_column(
        ForeignKey(
            "document_versions.id",
            use_alter=True,
            name="fk_documents_indexed_version",
        ),
        nullable=True,
    )
    indexed_version: Mapped[DocumentVersion | None] = relationship(
        foreign_keys=[indexed_version_id],
        post_update=True,
    )
    current_version: Mapped[DocumentVersion | None] = relationship(
        foreign_keys=[current_version_id], post_update=True
    )


class DocumentVersion(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "document_versions"
    __table_args__ = (UniqueConstraint("document_id", "version_number"),)

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )

    version_number: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    content_hash: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    raw_content: Mapped[str | None] = mapped_column(Text)

    cleaned_content: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    extraction_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        server_default=text("now()"),
        nullable=False,
    )

    document: Mapped[Document] = relationship(
        back_populates="versions",
        foreign_keys=[document_id],
    )

    chunk_sets: Mapped[list[DocumentChunkSet]] = relationship(
        back_populates="document_version",
        cascade="all, delete-orphan",
    )
