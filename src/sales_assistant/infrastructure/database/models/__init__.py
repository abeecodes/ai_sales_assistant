"""SQLAlchemy ORM models for the offline knowledge pipeline."""

from sales_assistant.infrastructure.database.models.discovery import (
    CandidateEvidence,
    DiscoveryCandidate,
    DiscoveryRun,
    KnowledgeReview,
)
from sales_assistant.infrastructure.database.models.knowledge import (
    QuestionRequirementLink,
    Service,
    ServiceQuestion,
    ServiceRequirement,
    ServiceVersion,
    DocumentChunk,
    DocumentChunkSet,
)
from sales_assistant.infrastructure.database.models.source import (
    Document,
    DocumentVersion,
    WebsitePage,
    WebsiteSource,
)
from sales_assistant.infrastructure.database.models.conversation import (
    Conversation,
    ConversationMessage,
    ConversationQualification,
)

__all__ = [
    "CandidateEvidence", "DiscoveryCandidate", "DiscoveryRun", "Document", "DocumentChunk",
    "DocumentVersion", "KnowledgeReview", "QuestionRequirementLink", "Service", "ServiceQuestion",
    "ServiceRequirement", "ServiceVersion", "WebsitePage", "WebsiteSource", "Conversation", 
    "ConversationMessage","ConversationQualification",
]
