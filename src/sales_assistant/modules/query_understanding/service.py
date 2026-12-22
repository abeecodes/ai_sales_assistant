
import json
import re

from sales_assistant.infrastructure.llm.base import BaseLLMProvider
from sales_assistant.infrastructure.llm.factory import LLMProviderFactory
from sales_assistant.infrastructure.llm.schemas import (
    ChatMessage,
    LLMRequest,
)

from sales_assistant.modules.query_understanding.prompts import (
    QUERY_UNDERSTANDING_SYSTEM_PROMPT,
    QUERY_UNDERSTANDING_USER_PROMPT,
)

from sales_assistant.modules.query_understanding.schemas import (
    QueryUnderstandingRequest,
    QueryUnderstandingResponse,
)


class QueryUnderstandingService:
    """
    Understands customer queries and prepares structured
    information for downstream retrieval components.
    """

    def __init__(
        self,
        provider: BaseLLMProvider | None = None,
    ) -> None:

        self.provider = provider or LLMProviderFactory.create()

    @staticmethod
    def _extract_json(content: str) -> str:
        """
        Extract JSON if the provider wraps it in Markdown.
        """

        content = content.strip()

        content = re.sub(
            r"^```(?:json)?\s*",
            "",
            content,
            flags=re.IGNORECASE,
        )

        content = re.sub(
            r"\s*```$",
            "",
            content,
        )

        return content.strip()
    
    @staticmethod
    def _normalize_entities(data: dict) -> dict:
        """
        Normalise jurisdiction fields returned by the LLM.

        Supports both:
        - jurisdiction: "mainland"
        - jurisdiction: ["mainland", "free_zone"]
        """

        entities = data.get("entities")

        if not isinstance(entities, dict):
            return data

        jurisdiction = entities.get("jurisdiction")

        # Handle the LLM returning multiple jurisdictions
        # inside the singular jurisdiction field.
        if isinstance(jurisdiction, list):

            entities["jurisdictions_mentioned"] = jurisdiction

            entities["jurisdiction"] = "unspecified"

        # Handle a single explicitly mentioned jurisdiction.
        elif isinstance(jurisdiction, str):

            if jurisdiction in {
                "mainland",
                "free_zone",
                "offshore",
            }:

                if not entities.get("jurisdictions_mentioned"):
                    entities["jurisdictions_mentioned"] = [
                        jurisdiction
                    ]

        return data

    INTENT_ALIASES = {
        "information_about_requirements_for_company_formation":
            "document_requirements",

        "company_documents":
            "document_requirements",

        "required_documents":
            "document_requirements",

        "documents_required":
            "document_requirements",

        "company_formation":
            "business_setup",

        "company_registration":
            "business_setup",

        "business_registration":
            "business_setup",

        "license_requirements":
            "licensing",

        "license_types":
            "licensing",

        "licence_requirements":
            "licensing",

        "licence_types":
            "licensing",

        "setup_steps":
            "setup_process",

        "company_setup_process":
            "setup_process",

        "government_approval":
            "government_approvals",

        "authority_approvals":
            "government_approvals",

        "visa_requirements":
            "visa_and_immigration",

        "visa_information":
            "visa_and_immigration",

        "pricing":
            "cost_and_fees",

        "setup_cost":
            "cost_and_fees",
    }

    async def understand(
        self,
        request: QueryUnderstandingRequest,
    ) -> QueryUnderstandingResponse:

        query = request.query.strip()

        if not query:
            raise ValueError("Customer query cannot be empty.")

        user_prompt = QUERY_UNDERSTANDING_USER_PROMPT.format(
            query=query
        )

        llm_response = await self.provider.generate(
            LLMRequest(
                messages=[
                    ChatMessage(
                        role="system",
                        content=QUERY_UNDERSTANDING_SYSTEM_PROMPT,
                    ),
                    ChatMessage(
                        role="user",
                        content=user_prompt,
                    ),
                ],
                temperature=0.1,
                max_tokens=800,
            )
        )

        raw_content = self._extract_json(
            llm_response.content
        )

        try:
            data = json.loads(raw_content)
            # Normalise intent.
            intent = str(data.get("intent", "")).strip().lower()
            data["intent"] = self.INTENT_ALIASES.get(
                intent,
                intent,
            )
            # Normalise entity structure.
            data = self._normalize_entities(data)

            result = QueryUnderstandingResponse.model_validate(data)

        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(
                "LLM returned invalid query understanding output. "
                f"Raw response: {raw_content}"
            ) from exc

        # Preserve the exact original customer query.
        result.original_query = query

        return result

    async def close(self) -> None:
        await self.provider.close()
