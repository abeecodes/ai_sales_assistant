
from __future__ import annotations

import json
import re

from pydantic import ValidationError

from sales_assistant.infrastructure.llm.base import BaseLLMProvider
from sales_assistant.infrastructure.llm.factory import LLMProviderFactory
from sales_assistant.infrastructure.llm.schemas import ChatMessage, LLMRequest
from sales_assistant.modules.conversation.schemas import CustomerInformationData

CUSTOMER_INFORMATION_EXTRACTION_PROMPT = """
You are a structured customer information extraction component
for a Dubai business setup sales assistant.

Extract customer profile information from the latest customer message.

You may extract ONLY these fields:

1. full_name
2. company_name
3. preferred_contact_method
4. email
5. phone

CORE RULES:

1. Extract information only when explicitly stated by the customer.
2. Use conversation history only to resolve references and corrections.
3. Assistant messages are not customer evidence.
4. Never treat an assistant suggestion as customer information.
5. Do not infer a customer's name, company, email or phone.
6. Do not extract information from unanswered questions.
7. Do not extract information about another person as the customer's
   own information.
8. Do not return fields that were not discussed in the latest message.
9. Do not return duplicate fields.
10. Do not generate customer-facing responses.

CORRECTION RULES:

- Set is_correction=true only when the customer explicitly replaces
  previously supplied information.
- A different value alone does not establish a correction.
- Additional information is not automatically a correction.
- If the customer clearly corrects an email or phone number,
  return the new value with is_correction=true.

FIELD RULES:

- full_name: The customer's explicitly provided name.
- company_name: The customer's explicitly provided company name.
- preferred_contact_method: The customer's explicitly stated
  preferred contact method, such as email, phone or WhatsApp.
- email: The customer's email address.
- phone: The customer's phone number, preserving its country code
  if provided.

QUALITY RULES:

- Preserve the customer's original meaning.
- Do not invent missing information.
- Do not return empty values.
- Email addresses must be syntactically plausible.
- Phone numbers must contain a plausible sequence of digits.
- Use lower confidence when information is ambiguous.
- Return only information established by the latest customer message.

OUTPUT FORMAT:

Return ONLY valid JSON:

{
  "information": [
    {
      "field_name": "full_name",
      "value": "John Smith",
      "confidence_score": 0.98,
      "is_correction": false
    }
  ]
}

If no customer information is present, return:

{
  "information": []
}
"""


class CustomerInformationExtractor:
    """Extracts customer profile information from conversation messages."""

    def __init__(
        self,
        provider: BaseLLMProvider | None = None,
    ) -> None:
        self.provider = provider or LLMProviderFactory.create()

    @staticmethod
    def _extract_json(content: str) -> dict:
        content = content.strip()

        if content.startswith("```"):
            lines = content.splitlines()

            lines = lines[1:]

            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]

            content = "\n".join(lines).strip()

            # Remove optional language identifier.
            if content.lower().startswith("json"):
                content = content[4:].strip()

        try:
            result = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Customer information extractor returned invalid JSON."
            ) from exc

        if not isinstance(result, dict):
            raise ValueError(
                "Customer information response must be a JSON object."
            )

        return result

    @staticmethod
    def _validate_information(
        information: CustomerInformationData,
    ) -> CustomerInformationData:
        value = information.value.strip()

        if not value:
            raise ValueError(
                f"Customer information cannot be empty: {information.field_name}"
            )

        if information.field_name == "email":
            email_pattern = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"

            if not re.fullmatch(email_pattern, value):
                raise ValueError("Invalid email address extracted.")

            value = value.lower()

        elif information.field_name == "phone":
            digits = re.sub(r"\D", "", value)

            if len(digits) < 7 or len(digits) > 15:
                raise ValueError("Invalid phone number extracted.")

        elif information.field_name == "preferred_contact_method":
            value = value.lower().replace(" ", "_")

            allowed_methods = {
                "phone",
                "google_meet",
            }

            if value not in allowed_methods:
                raise ValueError(
                    f"Unsupported preferred contact method: {value}"
                )

        information.value = value

        return information

    async def extract(
        self,
        latest_message: str,
        history: list[ChatMessage] | None = None,
    ) -> list[CustomerInformationData]:
        latest_message = latest_message.strip()

        if not latest_message:
            raise ValueError("Latest message cannot be empty.")

        messages = [
            ChatMessage(
                role="system",
                content=CUSTOMER_INFORMATION_EXTRACTION_PROMPT,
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
                max_tokens=600,
            )
        )

        payload = self._extract_json(response.content)

        if "information" not in payload:
            raise ValueError(
                "Customer information list is missing from the response."
            )

        raw_information = payload["information"]

        if not isinstance(raw_information, list):
            raise ValueError("'information' must be a JSON array.")

        if not isinstance(raw_information, list):
            raise ValueError("'information' must be a JSON array.")

        extracted: list[CustomerInformationData] = []
        seen_fields: set[str] = set()

        for item in raw_information:
            if not isinstance(item, dict):
                raise ValueError(
                    "Each customer information item must be a JSON object."
                )

            try:
                information = CustomerInformationData(**item)
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid customer information returned by LLM: {exc}"
                ) from exc

            if information.field_name in seen_fields:
                raise ValueError(
                    f"Duplicate customer information field: "
                    f"{information.field_name}"
                )

            seen_fields.add(information.field_name)

            information = self._validate_information(information)
            extracted.append(information)

        return extracted

    async def close(self) -> None:
        await self.provider.close()
