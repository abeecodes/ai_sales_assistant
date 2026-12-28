from __future__ import annotations

import json
from uuid import UUID

from pydantic import ValidationError

from sales_assistant.infrastructure.llm.base import BaseLLMProvider
from sales_assistant.infrastructure.llm.factory import LLMProviderFactory
from sales_assistant.infrastructure.llm.schemas import ChatMessage, LLMRequest
from sales_assistant.modules.conversation.schemas import (
    QualificationData,
)

QUALIFICATION_EXTRACTION_PROMPT = """
You are a structured information extraction component for a Dubai
business setup sales assistant.

Your responsibility is to extract qualification information from
customer messages. You do not generate responses or ask questions.

Extract ONLY these six qualification topics:

1. budget
2. business_activity
3. license_requirement
4. jurisdiction
5. incorporation_location
6. expected_start_timeline

CORE EXTRACTION RULES:

1. Extract information only when it is explicitly stated or clearly
   established by the customer.

2. Focus on information provided or confirmed in the latest customer
   message.

3. Use previous conversation messages only to understand references,
   context, corrections, and confirmations.

4. Assistant messages are NOT customer evidence. Never treat an
   assistant suggestion, assumption, recommendation, or question as
   a customer-provided fact.

5. An assistant message may provide context for interpreting a
   customer's explicit confirmation. For example, if the assistant
   asks "Is your budget AED 50,000?" and the customer replies
   "Yes", the budget can be marked as confirmed.

6. Never interpret silence, lack of objection, or an unrelated
   response as confirmation.

STATUS RULES:

- "provided": The customer has supplied a sufficiently clear value.
- "unclear": The customer has mentioned a topic, but its value or
  intended meaning cannot be determined reliably.
- "confirmed": The customer explicitly confirms a previously
  discussed value.
- Never return "missing".

CORRECTIONS AND CONTRADICTIONS:

- If the customer explicitly corrects previously supplied information,
  extract the corrected value.
- Do not preserve an older value when the customer clearly replaces it.
- If the customer provides conflicting information without making
  the intended correction clear, return the latest relevant value
  with status "unclear".
- Do not interpret a new value as a correction unless the customer's
  message establishes that it replaces the previous value.
- Set "is_correction" to true only when the customer explicitly
  replaces or corrects a previously supplied value.
- Set "is_correction" to false for new information, additional
  possibilities, or ambiguous statements.
- A different value alone does not establish a correction.

CONTEXT AND REFERENCES:

- Resolve expressions such as "that amount", "there", "next month",
  and "the same activity" using conversation history.
- If the reference cannot be resolved confidently, return status
  "unclear".
- Do not extract information from assistant-generated examples or
  recommendations unless the customer explicitly confirms or adopts
  that information.

QUALITY RULES:

- Preserve the customer's intended meaning.
- Do not invent, assume, or infer missing information.
- Do not convert an assistant's suggested answer into a customer fact.
- Do not extract unanswered questions as qualification information.
- Do not return topics that the customer has not discussed.
- Do not return duplicate entries for the same topic.
- Return only meaningful, non-empty values.
- Confidence must be between 0.0 and 1.0.
- Use a lower confidence score when the customer's meaning is
  ambiguous.
- Do not generate customer-facing responses or follow-up questions.

OUTPUT FORMAT:

Return ONLY valid JSON in this exact structure:

{
  "qualifications": [
    {
      "topic": "budget",
      "value": "AED 50000",
      "status": "provided",
      "confidence_score": 0.95,
      "is_correction": true
    }
  ]
}

If no qualification information is present in the latest customer
message, return:

{
  "qualifications": []
}

Every qualification must include the boolean field "is_correction".
"""


class QualificationExtractor:
    """
    Extracts customer qualification information from conversation
    messages using the configured LLM provider.

    This class does not access or modify the database.
    """

    def __init__(
        self,
        provider: BaseLLMProvider | None = None,
    ) -> None:
        self.provider = provider or LLMProviderFactory.create()

    @staticmethod
    def _extract_json(content: str) -> dict:
        """
        Extract JSON from the LLM response.

        Supports plain JSON and Markdown fenced JSON.
        """

        content = content.strip()

        if content.startswith("```"):
            lines = content.splitlines()

            if lines and lines[0].startswith("```"):
                lines = lines[1:]

            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]

            content = "\n".join(lines).strip()

        try:
            result = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError("Qualification extractor returned invalid JSON.") from exc

        if not isinstance(result, dict):
            raise ValueError("Qualification extractor response must be a JSON object.")

        return result

    @staticmethod
    def _validate_qualification(
        qualification: QualificationData,
    ) -> QualificationData:
        """Validate the extracted qualification before returning it."""

        if qualification.status == "missing":
            raise ValueError("Missing qualifications should not be returned by the extractor.")

        if qualification.value is None:
            raise ValueError(f"Qualification value cannot be empty: {qualification.topic}")

        if isinstance(qualification.value, str):
            qualification.value = qualification.value.strip()

            if not qualification.value:
                raise ValueError(f"Qualification value cannot be empty: {qualification.topic}")

        if isinstance(qualification.value, (list, dict)):
            if not qualification.value:
                raise ValueError(f"Qualification value cannot be empty: {qualification.topic}")

        return qualification

    async def extract(
        self,
        latest_message: str,
        history: list[ChatMessage] | None = None,
        source_message_id: UUID | None = None,
    ) -> list[QualificationData]:
        """
        Extract qualification updates from the latest customer message.

        Args:
            latest_message:
                Latest customer message.

            history:
                Previous conversation messages in chronological order.
                The latest message should not be included here.

            source_message_id:
                Database ID of the latest customer message.

        Returns:
            A list of extracted qualification updates.
        """

        latest_message = latest_message.strip()

        if not latest_message:
            raise ValueError("Latest message cannot be empty.")

        messages = [
            ChatMessage(
                role="system",
                content=QUALIFICATION_EXTRACTION_PROMPT,
            )
        ]

        if history:
            messages.extend(history)

        messages.append(
            ChatMessage(
                role="user",
                content=latest_message,
            )
        )

        response = await self.provider.generate(
            LLMRequest(
                messages=messages,
                temperature=0.0,
                max_tokens=800,
            )
        )

        payload = self._extract_json(response.content)

        raw_qualifications = payload.get("qualifications", [])

        if not isinstance(raw_qualifications, list):
            raise ValueError("'qualifications' must be a JSON array.")

        extracted: list[QualificationData] = []
        seen_topics: set[str] = set()

        for item in raw_qualifications:
            if not isinstance(item, dict):
                raise ValueError("Each qualification must be a JSON object.")

            try:
                qualification = QualificationData(
                    **item,
                    source_message_id=source_message_id,
                )
            except ValidationError as exc:
                raise ValueError(f"Invalid qualification returned by the LLM: {exc}") from exc

            if qualification.topic in seen_topics:
                raise ValueError(f"Duplicate qualification topic returned: {qualification.topic}")

            seen_topics.add(qualification.topic)

            if qualification.status == "missing":
                continue

            qualification = self._validate_qualification(qualification)
            extracted.append(qualification)

        return extracted

    async def close(self) -> None:
        """Close the underlying LLM provider."""
        await self.provider.close()
