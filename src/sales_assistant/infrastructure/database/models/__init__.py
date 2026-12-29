"""SQLAlchemy ORM models for the offline knowledge pipeline."""

from sales_assistant.infrastructure.database.models.conversation import (
    Conversation,
    ConversationMessage,
    ConversationQualification,
    QualificationHistory,
)
from sales_assistant.infrastructure.database.models.customer import (
    Customer,
    CustomerContact,
)
from sales_assistant.infrastructure.database.models.customer_information_history import (
    CustomerInformationHistory,
)
from sales_assistant.infrastructure.database.models.discovery import (
    CandidateEvidence,
    DiscoveryCandidate,
    DiscoveryRun,
    KnowledgeReview,
)
from sales_assistant.infrastructure.database.models.knowledge import (
    DocumentChunk,
    DocumentChunkSet,
    QuestionRequirementLink,
    Service,
    ServiceQuestion,
    ServiceRequirement,
    ServiceVersion,
)
from sales_assistant.infrastructure.database.models.lead import Lead
from sales_assistant.infrastructure.database.models.lead_qualification import (
    LeadQualification,
    LeadQualificationHistory,
)
from sales_assistant.infrastructure.database.models.meeting import Meeting
from sales_assistant.infrastructure.database.models.source import (
    Document,
    DocumentVersion,
    WebsitePage,
    WebsiteSource,
)

__all__ = [
    "CandidateEvidence",
    "DiscoveryCandidate",
    "DiscoveryRun",
    "Document",
    "DocumentChunk",
    "DocumentVersion",
    "DocumentChunkSet",
    "QuestionRequirementLink",
    "KnowledgeReview",
    "QuestionRequirementLink",
    "Service",
    "ServiceQuestion",
    "ServiceRequirement",
    "ServiceVersion",
    "WebsitePage",
    "WebsiteSource",
    "Conversation",
    "ConversationMessage",
    "ConversationQualification",
    "QualificationHistory",
    "Customer",
    "CustomerContact",
    "Lead",
    "LeadQualification",
    "LeadQualificationHistory",
    "CustomerInformationHistory",
    "Meeting",
]
