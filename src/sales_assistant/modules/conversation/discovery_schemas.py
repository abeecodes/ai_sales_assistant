from typing import Literal

from pydantic import BaseModel, Field

from sales_assistant.modules.conversation.schemas import QualificationTopic

DiscoveryAction = Literal[
    "answer",
    "ask_qualification",
    "offer_consultation",
]


class DiscoveryDecision(BaseModel):
    action: DiscoveryAction

    topic: QualificationTopic | None = None

    question: str | None = Field(
        default=None,
        max_length=500,
    )

    reason: str | None = Field(
        default=None,
        max_length=500,
    )
