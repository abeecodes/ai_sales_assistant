
from sales_assistant.modules.generation.prompts import (
    RAG_PROMPT,
    SYSTEM_PROMPT,
)

from sales_assistant.modules.retrieval.schemas import AssembledContext
from sales_assistant.infrastructure.llm.schemas import ChatMessage


class PromptBuilder:
    """
    Builds the messages sent to the LLM.

    Prompt content is stored separately in the prompts package.
    This class is responsible only for assembling the messages.
    """

    def build(
        self,
        query: str,
        context: AssembledContext,
    ) -> list[ChatMessage]:

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not context or not context.context_text.strip():
            raise ValueError("Knowledge context cannot be empty.")

        system_content = f"""
{SYSTEM_PROMPT}

{RAG_PROMPT}
""".strip()

        user_content = f"""
CUSTOMER QUESTION:
{query.strip()}

INZONE KNOWLEDGE:
<context>
{context.context_text}
</context>

Write a helpful response to the customer's question.
""".strip()

        return [
            ChatMessage(
                role="system",
                content=system_content,
            ),
            ChatMessage(
                role="user",
                content=user_content,
            ),
        ]
