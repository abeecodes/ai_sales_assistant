
from __future__ import annotations

import json

from pydantic import ValidationError

from sales_assistant.infrastructure.llm.base import BaseLLMProvider
from sales_assistant.infrastructure.llm.factory import LLMProviderFactory
from sales_assistant.infrastructure.llm.schemas import (
    ChatMessage,
    LLMRequest,
)
from sales_assistant.modules.conversation.meeting_intent_schemas import (
    MeetingIntentData,
)

MEETING_INTENT_EXTRACTION_PROMPT = """
You are a structured meeting-intent extraction component
for an AI business setup sales assistant representing InZone.

Your task is to identify meeting-related intent and details
from the latest customer message.

You are NOT responsible for generating customer-facing responses.
You must return structured information only.

ALLOWED INTENTS:

1. none
2. consultation_interest
3. consultation_acceptance
4. consultation_rejection
5. meeting_cancellation

INTENT DEFINITIONS:

none:
- The customer is not discussing a consultation or meeting.
- The customer is asking general business setup questions.
- The customer is discussing unrelated topics.
- The customer is only providing business qualification details.

consultation_interest:
- The customer expresses interest in speaking with the InZone team.
- The customer asks whether a consultation is possible.
- The customer asks to know more about speaking with an executive.
- The customer has not explicitly accepted a consultation invitation.

consultation_acceptance:
- The customer explicitly agrees to a consultation.
- The customer accepts an invitation to speak with the InZone team.
- The customer clearly confirms that they want a consultation.
- Examples: "Yes, let's arrange a call."
- Examples: "Sure, I would like to speak with your team."

consultation_rejection:
- The customer explicitly declines a consultation invitation.
- Examples: "No, I don't want a meeting."
- Examples: "Not interested in speaking with the team."

meeting_cancellation:
- The customer explicitly asks to cancel an existing meeting request.
- Examples: "Cancel my meeting."
- Examples: "I no longer want the scheduled consultation."

IMPORTANT ACCEPTANCE RULES:

- Do not interpret a question as acceptance.
- Do not interpret general interest as acceptance.
- Do not interpret politeness as acceptance.
- A customer must explicitly agree to a consultation.
- Use conversation history to understand short replies such as
  "yes", "sure" or "that works".
- An affirmative response is acceptance only when the preceding
  conversation clearly contains a consultation invitation.
- Assistant messages are context, not customer evidence.
- Only the latest customer message can establish a new intent.

MEETING METHOD:

Extract the preferred meeting method only when the customer
explicitly states it.

Allowed values:
- phone
- google_meet

Examples:
- "Call me" -> phone
- "I prefer a phone call" -> phone
- "Let's use Google Meet" -> google_meet
- "Google Meet would be better" -> google_meet

Do not infer a meeting method.

DATE AND TIME:

- Extract the customer's explicitly stated preferred date and time.
- Preserve the original expression when an exact date cannot
  be resolved confidently.
- If a full ISO-8601 datetime can be confidently resolved using
  the conversation context, return it with its timezone offset.
- Never invent a date or time.
- Do not assume a timezone unless the customer explicitly states
  one or the conversation clearly establishes it.
- If the customer says "tomorrow" without providing a time,
  return the date expression but do not invent a time.
- If the customer gives only a time, preserve that expression.
- Do not treat an assistant-proposed date or time as customer
  confirmation unless the customer explicitly agrees to it.

TIMEZONE:

- Extract the timezone only when explicitly stated or clearly
  established by the customer's message.
- Use IANA timezone names when known.
- Examples: Asia/Dubai, Asia/Kolkata.
- Otherwise return null.

CORRECTION RULES:

- Set is_correction=true only when the customer explicitly
  corrects a previously provided meeting detail.
- Examples: "Actually, make it 4 PM instead."
- Examples: "I meant a phone call, not Google Meet."
- A new detail is not automatically a correction.

OUTPUT RULES:

Return only valid JSON.

Use exactly this structure:

{
    "intent": "consultation_acceptance",
    "meeting_method": "google_meet",
    "preferred_datetime": "2027-01-05T15:00:00+04:00",
    "timezone_name": "Asia/Dubai",
    "confidence_score": 0.98,
    "is_correction": false
}

When no meeting information is present:

{
    "intent": "none",
    "meeting_method": null,
    "preferred_datetime": null,
    "timezone_name": null,
    "confidence_score": 0.99,
    "is_correction": false
}

Do not return Markdown.
Do not include explanations.
Do not create additional fields.
"""


class MeetingIntentExtractor:
    """Extracts meeting intent and preferences from customer messages."""

    def __init__(
        self,
        provider: BaseLLMProvider | None = None,
    ) -> None:
        self.provider = provider or LLMProviderFactory.create()

    @staticmethod
    def _extract_json(content: str) -> dict:
        """Extract and parse JSON from the provider response."""

        content = content.strip()

        if content.startswith("```"):
            lines = content.splitlines()
            lines = lines[1:]

            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]

            content = "\n".join(lines).strip()

            if content.lower().startswith("json"):
                content = content[4:].strip()

        try:
            result = json.loads(content)

        except json.JSONDecodeError as exc:
            raise ValueError(
                "Meeting intent extractor returned invalid JSON."
            ) from exc

        if not isinstance(result, dict):
            raise ValueError(
                "Meeting intent response must be a JSON object."
            )

        return result

    @staticmethod
    def _validate_information(
        information: MeetingIntentData,
    ) -> MeetingIntentData:
        """
        Validate extracted meeting information and normalise values.
        """

        if information.meeting_method is not None:
            information.meeting_method = (
                information.meeting_method.strip().lower()
            )

        if information.preferred_datetime is not None:
            information.preferred_datetime = (
                information.preferred_datetime.strip()
            )

        if information.timezone_name is not None:
            information.timezone_name = (
                information.timezone_name.strip()
            )

        return information

    async def extract(
        self,
        latest_message: str,
        history: list[ChatMessage] | None = None,
    ) -> MeetingIntentData:

        latest_message = latest_message.strip()

        if not latest_message:
            raise ValueError(
                "Latest message cannot be empty."
            )

        messages = [
            ChatMessage(
                role="system",
                content=MEETING_INTENT_EXTRACTION_PROMPT,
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
                max_tokens=400,
            )
        )

        payload = self._extract_json(response.content)

        try:
            information = MeetingIntentData.model_validate(
                payload
            )

        except ValidationError as exc:
            raise ValueError(
                "Invalid meeting intent returned by LLM: "
                f"{exc}"
            ) from exc

        return self._validate_information(information)

    async def close(self) -> None:
        await self.provider.close()
