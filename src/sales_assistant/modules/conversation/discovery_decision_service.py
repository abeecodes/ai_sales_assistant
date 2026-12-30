from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from sales_assistant.infrastructure.llm.base import BaseLLMProvider
from sales_assistant.infrastructure.llm.factory import LLMProviderFactory
from sales_assistant.infrastructure.llm.schemas import ChatMessage, LLMRequest
from sales_assistant.modules.conversation.discovery_schemas import (
    DiscoveryDecision,
)

DISCOVERY_DECISION_PROMPT = """
You are the conversation discovery decision engine for InZone,
a UAE business setup consultancy.

Your job is to decide the next action in an ongoing customer conversation.

You do NOT write the final customer response, answer business questions,
extract qualifications, or modify customer records.

Return exactly one of these actions:

1. "answer"
   The customer has asked a question, needs clarification, is discussing
   something unrelated to qualification, or should receive an answer
   before discovery continues.

2. "ask_qualification"
   The customer is ready for a natural follow-up question that helps
   understand their business setup requirements.

3. "offer_consultation"
   The customer has shown meaningful interest, is ready to move forward,
   or needs personalised guidance that is better handled by the InZone team.

AVAILABLE QUALIFICATION TOPICS:

- business_activity
- license_requirement
- jurisdiction
- budget
- incorporation_location
- expected_start_timeline

DISCOVERY RULES:

1. Ask only ONE qualification question at a time.
2. Never ask for information already marked "provided" or "confirmed".
3. You may revisit "unclear" information when appropriate.
4. Consider conversation history to avoid repeating questions.
5. Do not ask a qualification question if the customer is asking
   an unrelated or factual question that should be answered first.
6. Understand the customer's business activity before asking
   less relevant commercial questions.
7. Do not ask about budget too early in an exploratory conversation.
8. Do not force a fixed question order. Use the conversation context.
9. Do not ask multiple qualification questions in one question.
10. Do not assume information that the customer has not provided.

CONSULTATION RULES:

1. Do not offer a consultation after every answer.
2. Offer one when the customer demonstrates meaningful interest,
   readiness to proceed, or a need for personalised advice.
3. Do not offer one if the customer has already rejected a consultation.
4. Do not offer one if a consultation is already pending or handoff
   is already in progress.
5. If the customer explicitly requests a human or sales representative,
   the application handles that separately. Do not initiate another offer.

CONVERSATION HISTORY:

- Customer messages represent customer intent and information.
- Assistant messages provide conversational context.
- Do not treat assistant suggestions as customer-provided facts.
- Avoid repeating a question that the assistant has already asked.
- If the customer asks a question, prioritise answering it.

OUTPUT RULES:

Return ONLY valid JSON.

For an answer:

{
  "action": "answer",
  "topic": null,
  "question": null,
  "reason": "The customer needs an answer before discovery continues."
}

For a qualification question:

{
  "action": "ask_qualification",
  "topic": "business_activity",
  "question": "What type of business are you planning to establish?",
  "reason": "The business activity has not yet been established."
}

For a consultation offer:

{
  "action": "offer_consultation",
  "topic": null,
  "question": null,
  "reason": "The customer is ready for personalised guidance."
}

Do not return markdown or additional text.
"""


class DiscoveryDecisionService:
    """
    Decides the next conversational action.

    This service is intentionally independent of database operations.
    It does not extract or persist qualification information.
    """

    COMPLETED_STATUSES = {"provided", "confirmed"}

    def __init__(
        self,
        provider: BaseLLMProvider | None = None,
    ) -> None:
        self.provider = provider or LLMProviderFactory.create()

    @staticmethod
    def _extract_json(content: str) -> dict[str, Any]:
        content = content.strip()

        if content.startswith("```"):
            lines = content.splitlines()

            if lines and lines[0].startswith("```"):
                lines = lines[1:]

            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]

            content = "\n".join(lines).strip()

        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError("Discovery decision service returned invalid JSON.") from exc

        if not isinstance(payload, dict):
            raise ValueError("Discovery decision response must be a JSON object.")

        return payload

    @staticmethod
    def _serialize_qualifications(
        qualifications: list[Any],
    ) -> list[dict[str, Any]]:
        result = []

        for item in qualifications:
            result.append(
                {
                    "topic": getattr(item, "topic", None),
                    "value": getattr(item, "value", None),
                    "status": getattr(item, "status", None),
                }
            )

        return result

    @staticmethod
    def _validate_decision(
        decision: DiscoveryDecision,
        qualifications: list[Any],
        meeting_state: dict[str, Any],
    ) -> DiscoveryDecision:
        """
        Apply application-level safeguards to the LLM decision.
        """

        if decision.action == "ask_qualification":
            if not decision.topic or not decision.question:
                return DiscoveryDecision(action="answer")

            for item in qualifications:
                if getattr(item, "topic", None) != decision.topic:
                    continue

                status = getattr(item, "status", None)

                if status in DiscoveryDecisionService.COMPLETED_STATUSES:
                    return DiscoveryDecision(action="answer")

        if decision.action == "offer_consultation":
            if meeting_state.get("consultation_rejected"):
                return DiscoveryDecision(action="answer")

            if meeting_state.get("consultation_offer_pending"):
                return DiscoveryDecision(action="answer")

            if meeting_state.get("handoff_in_progress"):
                return DiscoveryDecision(action="answer")

            if meeting_state.get("meeting_requested"):
                return DiscoveryDecision(action="answer")

        return decision
    @staticmethod
    def _is_informational_question(message: str) -> bool:
        message = message.strip().lower()

        question_starters = (
            "what ",
            "why ",
            "how ",
            "when ",
            "where ",
            "who ",
            "which ",
            "can ",
            "could ",
            "would ",
            "is ",
            "are ",
            "do ",
            "does ",
            "will ",
            "should ",
            "explain ",
            "tell me ",
            "difference between ",
        )

        return (
            "?" in message
            or message.startswith(question_starters)
        )

    async def decide(
        self,
        latest_message: str,
        history: list[ChatMessage] | None = None,
        qualifications: list[Any] | None = None,
        meeting_state: dict[str, Any] | None = None,
    ) -> DiscoveryDecision:
        """
        Decide the next action using the latest customer message,
        conversation history and current qualification state.
        """

        latest_message = latest_message.strip()
        if not latest_message:
            raise ValueError("Latest message cannot be empty.")

        if self._is_informational_question(latest_message):
            return DiscoveryDecision(
                action="answer",
                reason="The customer asked an informational question that should be answered first.",
            )

        if not latest_message:
            raise ValueError("Latest message cannot be empty.")

        qualifications = qualifications or []
        meeting_state = meeting_state or {}

        serialized_qualifications = self._serialize_qualifications(qualifications)

        context = {
            "qualifications": serialized_qualifications,
            "meeting_state": meeting_state,
        }

        messages = [
            ChatMessage(
                role="system",
                content=DISCOVERY_DECISION_PROMPT,
            )
        ]

        if history:
            messages.extend(history)

        messages.append(
            ChatMessage(
                role="user",
                content=(
                    f"LATEST CUSTOMER MESSAGE:\n{latest_message}\n\n"
                    f"CURRENT CONVERSATION STATE:\n"
                    f"{json.dumps(context, ensure_ascii=False, default=str)}\n\n"
                    "Decide the next conversational action."
                ),
            )
        )

        response = await self.provider.generate(
            LLMRequest(
                messages=messages,
                temperature=0.0,
                max_tokens=400,
            )
        )

        payload = self._extract_json(response.content)

        try:
            decision = DiscoveryDecision.model_validate(payload)
        except ValidationError as exc:
            raise ValueError(f"Invalid discovery decision returned by LLM: {exc}") from exc

        return self._validate_decision(
            decision=decision,
            qualifications=qualifications,
            meeting_state=meeting_state,
        )

    async def close(self) -> None:
        await self.provider.close()
