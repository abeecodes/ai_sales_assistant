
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

Your task is to extract customer qualification information from the
conversation.

Extract ONLY these six topics:

1. budget
2. business_activity
3. license_requirement
4. jurisdiction
5. incorporation_location
6. expected_start_timeline

Rules:

- Extract only facts explicitly stated or clearly established by the
  customer in the conversation.
- Never invent, assume, or infer missing information.
- Use the conversation history to understand references such as
  "that amount", "there", or "next month".
- Return status "provided" when the information is sufficiently clear.
- Return status "unclear" when the customer mentions a topic but its
  meaning or value is ambiguous.
- Return status "confirmed" only when the customer explicitly confirms
  previously discussed information.
- Do not return topics that the customer has not discussed.
- Do not return status "missing".
- Do not generate questions or customer-facing responses.
- Preserve the customer's intended meaning.
- Confidence must be between 0.0 and 1.0.

Return ONLY valid JSON in this exact structure:

{
  "qualifications": [
    {
      "topic": "budget",
      "value": "AED 50000",
      "status": "provided",
      "confidence_score": 0.95
    }
  ]
}

If no qualification information is present, return:

{
  "qualifications": []
}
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
            raise ValueError(
                "Qualification extractor returned invalid JSON."
            ) from exc

        if not isinstance(result, dict):
            raise ValueError(
                "Qualification extractor response must be a JSON object."
            )

        return result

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
            raise ValueError(
                "'qualifications' must be a JSON array."
            )

        extracted: list[QualificationData] = []

        for item in raw_qualifications:
            if not isinstance(item, dict):
                raise ValueError(
                    "Each qualification must be a JSON object."
                )

            try:
                qualification = QualificationData(
                    **item,
                    source_message_id=source_message_id,
                )
            except ValidationError as exc:
                raise ValueError(
                    "Invalid qualification returned by the LLM: "
                    f"{exc}"
                ) from exc

            if qualification.status == "missing":
                continue

            extracted.append(qualification)

        return extracted

    async def close(self) -> None:
        """Close the underlying LLM provider."""
        await self.provider.close()
